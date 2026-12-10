"""
train_dualbranch.py
===================
Training and evaluation loops for the ADD Dual-Branch Network.

Design principle
----------------
All branching on whether the uncertainty head is active is done via
    model.use_uncertainty
rather than inspecting the model's output tuple at runtime.  This avoids
any possibility of a None q_logits being silently passed to CompositeLoss.

Loss call signatures
--------------------
CompositeLoss          : criterion(logits, q_logits_list, labels)  -> 4-tuple
ClassificationOnlyLoss : criterion(logits, labels)                 -> 4-tuple
"""

import os
import numpy as np
import torch
from tqdm import tqdm

from utils import generate_classification_report, plot_confusion_matrix
from losses import CompositeLoss, ClassificationOnlyLoss


# ──────────────────────────────────────────────────────────────
#  Internal helpers
# ──────────────────────────────────────────────────────────────

def _unpack_batch(batch):
    """Unpack 5-tuple: (x_b1, x_dop, x_del, x_ang, labels)."""
    x_b1, x_dop, x_del, x_ang, labels = batch
    return x_b1, x_dop, x_del, x_ang, labels


def _compute_loss(criterion, model, logits, q_logits, labels):
    """
    Route to the correct loss call based on criterion type.

    Parameters
    ----------
    q_logits : list[[B,C],...] or None
        Must be non-None when criterion is CompositeLoss.
    """
    if isinstance(criterion, CompositeLoss):
        if q_logits is None:
            raise RuntimeError(
                "CompositeLoss received q_logits=None. "
                "Set use_uncertainty=True when building ADD_DualBranch."
            )
        return criterion(logits, q_logits, labels)   # -> (loss, L_cls, L_unc, L_cal)
    else:
        return criterion(logits, labels)             # -> (loss, L_cls, 0, 0)


# ──────────────────────────────────────────────────────────────
#  Training loop
# ──────────────────────────────────────────────────────────────

def train_one_epoch_dual(
    model,
    train_loader,
    device,
    criterion,
    optimizer,
    scaler,
    epoch:        int,
    warmup_steps: int = 0,
):
    """
    Train ADD_DualBranch for one epoch.

    Returns
    -------
    avg_loss : float
    avg_acc  : float  (percentage, 0-100)
    """
    model.train()
    total_loss    = 0.0
    total_correct = 0
    total_samples = 0

    pbar = tqdm(train_loader, desc=f"Train Epoch {epoch}", leave=True)
    for step, batch in enumerate(pbar):
        x_b1, x_dop, x_del, x_ang, labels = _unpack_batch(batch)
        x_b1   = x_b1.to(device)
        x_dop  = x_dop.to(device)
        x_del  = x_del.to(device)
        x_ang  = x_ang.to(device)
        labels = labels.to(device)

        # ── LR warm-up ───────────────────────────────────────
        if warmup_steps > 0 and epoch < warmup_steps:
            current_step = epoch * len(train_loader) + step
            total_warmup = warmup_steps * len(train_loader)
            lr = optimizer.defaults['lr'] * current_step / total_warmup
            for pg in optimizer.param_groups:
                pg['lr'] = lr

        optimizer.zero_grad()

        amp_ok = (scaler is not None) and (device.type == 'cuda')
        with torch.amp.autocast(device_type='cuda', enabled=amp_ok):

            # ── Forward ──────────────────────────────────────
            # Branch on model.use_uncertainty so we always know
            # exactly what the model returns.
            if model.use_uncertainty:
                logits, q_logits = model(x_b1, x_dop, x_del, x_ang)
            else:
                logits   = model(x_b1, x_dop, x_del, x_ang)
                q_logits = None

            loss, _, _, _ = _compute_loss(
                criterion, model, logits, q_logits, labels
            )

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        # ── Metrics ──────────────────────────────────────────
        bs = labels.size(0)
        total_loss    += loss.item() * bs
        _, preds       = logits.max(1)
        total_correct += preds.eq(labels).sum().item()
        total_samples += bs

        pbar.set_postfix(
            loss=f"{total_loss / total_samples:.4f}",
            acc =f"{total_correct / total_samples * 100:.2f}%",
        )

    return total_loss / total_samples, total_correct / total_samples * 100


# ──────────────────────────────────────────────────────────────
#  Evaluation loop
# ──────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_dual(
    model,
    loader,
    device,
    criterion,
    classes:            list  = None,
    save_path:          str   = None,
    return_uncertainty: bool  = False,
):
    """
    Evaluate ADD_DualBranch on a DataLoader.

    Returns
    -------
    result : dict
        avg_loss, avg_acc, all_preds, all_labels, report (str or None)
        + confidence_mean/std/min/max/flagged_ratio  when return_uncertainty=True
    """
    model.eval()
    total_loss    = 0.0
    total_correct = 0
    total_samples = 0
    all_preds  = []
    all_labels = []
    all_conf   = [] if return_uncertainty else None

    for batch in tqdm(loader, desc="Eval", leave=False):
        x_b1, x_dop, x_del, x_ang, labels = _unpack_batch(batch)
        x_b1   = x_b1.to(device)
        x_dop  = x_dop.to(device)
        x_del  = x_del.to(device)
        x_ang  = x_ang.to(device)
        labels = labels.to(device)

        # ── Forward ──────────────────────────────────────────
        # Explicit branch on model.use_uncertainty – no runtime
        # tuple-sniffing, no risk of q_logits being silently None.
        if model.use_uncertainty:
            if return_uncertainty:
                logits, q_logits, confidence = model(
                    x_b1, x_dop, x_del, x_ang, return_uncertainty=True
                )
                all_conf.extend(confidence.cpu().numpy().tolist())
            else:
                logits, q_logits = model(x_b1, x_dop, x_del, x_ang)
        else:
            logits   = model(x_b1, x_dop, x_del, x_ang)
            q_logits = None

        loss, _, _, _ = _compute_loss(
            criterion, model, logits, q_logits, labels
        )

        bs = labels.size(0)
        total_loss    += loss.item() * bs
        _, preds       = logits.max(1)
        total_correct += preds.eq(labels).sum().item()
        total_samples += bs

        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    avg_loss = total_loss    / total_samples
    avg_acc  = total_correct / total_samples * 100

    result = {
        "avg_loss":   avg_loss,
        "avg_acc":    avg_acc,
        "all_preds":  all_preds,
        "all_labels": all_labels,
        "report":     None,
    }

    # ── Optional: classification report + confusion matrix ───
    if classes is not None and save_path is not None:
        os.makedirs(save_path, exist_ok=True)
        result["report"] = generate_classification_report(
            all_labels, all_preds, classes, save_path
        )
        plot_confusion_matrix(all_labels, all_preds, classes, save_path)

    # ── Optional: uncertainty summary ────────────────────────
    if return_uncertainty and all_conf:
        ca  = np.array(all_conf)
        thr = 0.5
        result.update({
            "confidence_mean":  float(ca.mean()),
            "confidence_std":   float(ca.std()),
            "confidence_min":   float(ca.min()),
            "confidence_max":   float(ca.max()),
            "flagged_ratio":    float((ca < thr).mean()),
        })
        print(
            f"[Uncertainty]  mean={ca.mean():.4f}  std={ca.std():.4f}  "
            f"flagged(<{thr})={((ca < thr).mean())*100:.1f}%"
        )

    return result
