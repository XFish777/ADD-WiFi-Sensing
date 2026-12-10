"""
losses.py
=========
Composite training objective for the ADD Dual-Branch network.

  L = L_cls  +  λ_u · L_unc  +  λ_c · L_cal  +  λ_m · L_mono   (Eq. 25, DCN draft)

Components
----------
L_cls  : Cross-entropy (with optional label smoothing)
           L_cls = -Σ_c  y_c · log ŷ_c               (Eq. 26)

L_unc  : Pinball loss on lower/upper quantile predictions,
         encouraging well-calibrated confidence intervals
         around the true class probabilities.

L_cal  : Interval-width regulariser: high-confidence correct
         predictions should have narrow confidence intervals.

L_mono : Quantile monotonicity penalty (新增，用于修复 confidence > 1 的 bug).
         两个独立 Linear head 在训练中不保证 q_low ≤ q_high，
         导致 width = σ(q_high) - σ(q_low) 可为负，进而 conf > 1.0。
         L_mono = mean( ReLU( σ(q_low) - σ(q_high) ) )
         对所有违反单调性的位置施加软约束，从训练层面消除根本原因。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────
#  Pinball (quantile) loss
# ──────────────────────────────────────────────────────────────

def pinball_loss(
    pred:     torch.Tensor,   # [B, C] – predicted quantile logits (raw)
    target:   torch.Tensor,   # [B, C] – soft target (one-hot)
    quantile: float,
) -> torch.Tensor:
    """
    Pinball / check loss for a single quantile level q.

        L_q(f, y) = mean{ max(q·(y-f),  (q-1)·(y-f)) }

    We apply sigmoid to `pred` so the outputs live in (0,1)
    and can be compared directly with probability targets.
    """
    p      = torch.sigmoid(pred)          # [B, C] ∈ (0,1)
    errors = target - p
    loss   = torch.max(
        quantile       * errors,
        (quantile - 1) * errors,
    )
    return loss.mean()


# ──────────────────────────────────────────────────────────────
#  Quantile monotonicity penalty  (新增，修复 confidence > 1 bug)
# ──────────────────────────────────────────────────────────────

def monotonicity_penalty(q_logits_list: list) -> torch.Tensor:
    """
    对相邻分位数施加单调性软约束：q_low ≤ q_high（在 sigmoid 空间）。

        L_mono = mean( ReLU( σ(q_i) - σ(q_{i+1}) ) )

    只惩罚违反 q_low > q_high 的位置，不干涉已满足约束的样本。
    经过若干 epoch 后两个 head 会自动学会保持正确顺序，从根本上
    消除 forward() 中出现 width < 0 → conf > 1.0 的问题。
    """
    if len(q_logits_list) < 2:
        return torch.tensor(0.0, device=q_logits_list[0].device)

    penalty = torch.tensor(0.0, device=q_logits_list[0].device)
    for i in range(len(q_logits_list) - 1):
        p_low  = torch.sigmoid(q_logits_list[i])       # [B, C]
        p_high = torch.sigmoid(q_logits_list[i + 1])   # [B, C]
        penalty = penalty + F.relu(p_low - p_high).mean()
    return penalty / (len(q_logits_list) - 1)


# ──────────────────────────────────────────────────────────────
#  Composite loss
# ──────────────────────────────────────────────────────────────

class CompositeLoss(nn.Module):
    """
    L = L_cls  +  λ_u · L_unc  +  λ_c · L_cal  +  λ_m · L_mono

    Parameters
    ----------
    num_classes    : number of activity classes
    quantiles      : tuple of quantile levels (must match model's unc_head)
    lambda_u       : weight for uncertainty loss
    lambda_c       : weight for calibration regularisation
    lambda_m       : weight for monotonicity penalty (建议 0.1~0.5，默认 0.2)
    label_smoothing: ε for cross-entropy label smoothing (L_cal proxy)
    """

    def __init__(
        self,
        num_classes:     int,
        quantiles:       tuple = (0.1, 0.9),
        lambda_u:        float = 0.1,
        lambda_c:        float = 0.05,
        lambda_m:        float = 0.2,
        label_smoothing: float = 0.1,
    ):
        super().__init__()
        self.num_classes     = num_classes
        self.quantiles       = quantiles
        self.lambda_u        = lambda_u
        self.lambda_c        = lambda_c
        self.lambda_m        = lambda_m
        self.label_smoothing = label_smoothing

        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(
        self,
        logits:          torch.Tensor,         # [B, C]
        q_logits_list:   list,                 # list of [B, C], len=len(quantiles)
        labels:          torch.Tensor,         # [B]
    ) -> tuple:
        """
        Returns
        -------
        total_loss, L_cls, L_unc, L_cal   (all scalar tensors)
        """
        B = labels.size(0)
        C = self.num_classes

        # ── L_cls : cross-entropy with label smoothing ────────
        L_cls = self.ce_loss(logits, labels)   # Eq. 26

        # ── Soft targets for quantile regression ──────────────
        # Ground truth: 1 for the correct class, 0 elsewhere
        one_hot = F.one_hot(labels, C).float()  # [B, C]

        # ── L_unc : pinball loss for each quantile ────────────
        L_unc = torch.tensor(0.0, device=logits.device)
        for q_logits, q in zip(q_logits_list, self.quantiles):
            L_unc = L_unc + pinball_loss(q_logits, one_hot, q)
        L_unc = L_unc / max(len(self.quantiles), 1)

        # ── L_cal : interval-width calibration regulariser ────
        # Width = σ(q_high) - σ(q_low) per (sample, class)
        # High-confidence correct predictions → penalise wide intervals
        if len(q_logits_list) >= 2:
            low_p  = torch.sigmoid(q_logits_list[0])   # [B, C]
            high_p = torch.sigmoid(q_logits_list[-1])  # [B, C]
            width  = (high_p - low_p).clamp(min=0.0)   # [B, C]
            # Predicted confidence on the true class
            with torch.no_grad():
                true_conf = torch.sigmoid(logits).gather(
                    1, labels.unsqueeze(1)
                ).squeeze(1)                            # [B]
            # Penalise wide intervals for highly confident predictions
            L_cal = (width.mean(dim=-1) * true_conf).mean()
        else:
            L_cal = torch.tensor(0.0, device=logits.device)

        # ── L_mono : quantile monotonicity penalty (新增) ─────
        # 从训练层面保证 q_low ≤ q_high，消除 confidence > 1 的根本原因
        L_mono = monotonicity_penalty(q_logits_list)

        total = L_cls + self.lambda_u * L_unc + self.lambda_c * L_cal + self.lambda_m * L_mono
        return total, L_cls, L_unc, L_cal


# ──────────────────────────────────────────────────────────────
#  Simple CE-only loss (for ablation / Branch-1 baseline)
# ──────────────────────────────────────────────────────────────

class ClassificationOnlyLoss(nn.Module):
    """Plain cross-entropy; used when use_uncertainty=False."""

    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor):
        loss = self.ce(logits, labels)
        # Return same interface for compatibility
        zero = torch.tensor(0.0, device=logits.device)
        return loss, loss, zero, zero
