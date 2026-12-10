"""TMC revision protocols around the frozen temporal cross-attention baseline."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import lru_cache
import csv
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
import uuid

import numpy as np
import scipy
import pywt
import torch
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from dataset_dual_mimo_v4 import CSIDataset_MIMO_v3
from model_ADD_DualBranch_v4 import ADD_DualBranch
from losses import CompositeLoss, ClassificationOnlyLoss
from train_dualbranch import train_one_epoch_dual
from trustworthiness_eval import (expected_calibration_error, risk_coverage,
                                  temperature_scale_fit, apply_temperature)
from utils import set_seed

HOME = Path(__file__).resolve().parent
PROJECT = HOME.parent
METHODS = {"prototype_cosine", "prototype_euclidean", "ridge"}
PREPROCESS_KEYS = ("num_subcarriers", "use_wavelet", "wavelet_level", "wavelet_mode",
                   "use_stft", "stft_reduce", "nperseg", "noverlap", "max_time_len",
                   "min_time_len", "add_win_len", "add_hop", "doppler_nfft", "delay_tau",
                   "moric_fs")
MODEL_KEYS = ("lstm_hidden_dim", "lstm_num_layers", "bidirectional", "add_hidden_dim",
              "add_tcn_layers", "add_tcn_kernel", "dropout", "use_uncertainty", "quantiles",
              "branch2_enabled", "use_doppler", "use_delay", "use_angle", "classes")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                          encoding="utf-8")


def write_rows(path, rows, columns=None):
    rows = list(rows)
    if columns is None:
        columns = list(rows[0]) if rows else []
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def absolute(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT / path).resolve()


@lru_cache(maxsize=None)
def file_hash(path, size, modified_ns):
    result = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def content_hash(path):
    stat = Path(path).stat()
    return file_hash(str(path), stat.st_size, stat.st_mtime_ns)


def code_manifest():
    return {p.name: content_hash(p) for p in sorted(HOME.glob("*.py"))}


def verify_frozen_sources():
    manifest = json.loads((HOME / "frozen_sources.json").read_text(encoding="utf-8"))
    for name, record in manifest.items():
        if content_hash(HOME / name) != record["snapshot_sha256"]:
            raise ValueError(f"Frozen dependency changed: {name}; create a new version first")
    return manifest


@dataclass(frozen=True)
class Record:
    path: str
    class_name: str
    label: int
    domain: str
    file_user: str
    subject: str


def inventory(roots, classes, identity_map=None, max_per_group=None):
    roots = [absolute(p) for p in roots]
    if len({str(p).casefold() for p in roots}) != len(roots):
        raise ValueError("Repeated data root")
    if len({p.name for p in roots}) != len(roots):
        raise ValueError("Domain directory basenames must be unique")
    groups = defaultdict(list)
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(root)
        for label, cls in enumerate(classes):
            files = sorted((root / cls).glob("*.csv"))
            if not files:
                raise ValueError(f"Missing class {cls} in {root}")
            for path in files:
                match = re.search(r"user_(\d+)", path.name)
                if not match:
                    raise ValueError(f"Missing user identifier: {path}")
                user = match.group(1)
                if identity_map is not None:
                    try:
                        mapped = identity_map[root.name][user]
                    except KeyError as exc:
                        raise ValueError(f"Identity map missing {root.name}/user_{user}") from exc
                    if mapped is None:
                        raise ValueError(f"Identity map still contains an unconfirmed entry: {root.name}/{user}")
                    subject = str(mapped)
                else:
                    subject = user
                if not subject.strip():
                    raise ValueError("Empty subject identity")
                groups[(root.name, cls, user)].append(
                    Record(str(path.resolve()), cls, label, root.name, user, subject))
    records = []
    for key in sorted(groups):
        records.extend(groups[key][:max_per_group] if max_per_group else groups[key])
    return sorted(records, key=lambda r: (r.label, r.domain, r.file_user, r.path))


def source_split(records, val_fraction, seed):
    """Independent files; source class/user groups keep legacy split semantics."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be in (0,1)")
    groups = defaultdict(list)
    for record in records:
        groups[(record.label, record.domain, record.subject)].append(record)
    rng = random.Random(seed)
    train, val = [], []
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda r: r.path)
        if len(group) < 2:
            raise ValueError(f"Need at least two files in source class/domain/subject group {key}")
        rng.shuffle(group)
        n_train = min(len(group) - 1, max(1, int(len(group) * (1 - val_fraction))))
        train.extend(group[:n_train])
        val.extend(group[n_train:])
    return train, val


def loso_splits(records, val_fraction, seed, held_out=None):
    subjects = sorted({r.subject for r in records})
    if len(subjects) < 3:
        raise ValueError("This LOSO protocol requires at least three mapped subjects")
    if held_out is not None and held_out not in subjects:
        raise ValueError(f"Unknown held-out subject {held_out}; available: {subjects}")
    for subject in ([held_out] if held_out is not None else subjects):
        test = [r for r in records if r.subject == subject]
        train, val = source_split([r for r in records if r.subject != subject], val_fraction, seed)
        assert not ({r.subject for r in train + val} & {r.subject for r in test})
        yield subject, train, val, test


def validate_splits(train, val, test, classes, loso=False):
    sets = [{r.path.casefold() for r in group} for group in (train, val, test)]
    if any(sets[i] & sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("File overlap between train/validation/test")
    if any(len(paths) != len(group) for paths, group in zip(sets, (train, val, test))):
        raise ValueError("Duplicate file within split")
    expected = set(range(len(classes)))
    for name, group in zip(("train", "validation", "test"), (train, val, test)):
        if {r.label for r in group} != expected:
            raise ValueError(f"{name} does not cover every class")
    if loso and {r.subject for r in train + val} & {r.subject for r in test}:
        raise ValueError("Held-out subject leaked across environments")


def audit_records(directory, train, val, test):
    rows, hash_roles, warnings = [], defaultdict(set), []
    for role, group in (("train", train), ("validation", val), ("test", test)):
        for record in group:
            digest = content_hash(record.path)
            hash_roles[digest].add(role)
            with open(record.path, encoding="utf-8-sig", newline="") as stream:
                header = next(csv.reader(stream))
            ids = sorted({int(m.group(1)) for col in header if (m := re.match(r"frame(\d+)_h", col))})
            expected = [f"frame{f}_h{link}_{part}" for f in ids
                        for link in ("00", "10", "01", "11") for part in ("real", "imag")]
            if not ids or header[1:] != expected:
                raise ValueError(f"CSV header order incompatible with frozen loader: {record.path}")
            missing = ids[-1] + 1 - len(ids)
            if missing:
                warnings.append({"path": record.path, "missing_frame_ids": missing})
            rows.append({"role": role, **asdict(record), "sha256": digest,
                         "frames_present": len(ids), "missing_frame_ids": missing})
    if any(len(roles) > 1 for roles in hash_roles.values()):
        raise ValueError("Identical CSV content crosses data partitions")
    write_rows(directory / "split_manifest.csv", rows)
    write_json(directory / "data_audit.json", {
        "counts": {role: len(group) for role, group in (("train", train), ("validation", val), ("test", test))},
        "noncontinuous_frame_ids": warnings,
        "time_policy": "Frozen loader concatenates retained frames; no timestamps inferred or missing frames synthesized",
        "subject_groups": {role: sorted({r.subject for r in group}) for role, group in
                           (("train", train), ("validation", val), ("test", test))},
    })


class CachedDataset(CSIDataset_MIMO_v3):
    """Cache unaugmented outputs only; the inherited augmentation stays online."""
    def __init__(self, records, cfg, augment=False):
        self.records = records
        self.disk_cache = absolute(cfg["cache_dir"])
        self.disk_cache.mkdir(parents=True, exist_ok=True)
        self.remember = cfg["cache_dataset"]
        self.memory = {}
        signature = {key: cfg[key] for key in PREPROCESS_KEYS}
        signature["loader_sha256"] = content_hash(HOME / "dataset_dual_mimo_v4.py")
        signature["moric_sha256"] = content_hash(HOME / "moric_doppler.py")
        signature["libraries"] = {"numpy": np.__version__, "scipy": scipy.__version__, "pywt": pywt.__version__}
        self.signature = json.dumps(signature, sort_keys=True)
        self.diagnostics = {}
        super().__init__([r.path for r in records], {c: i for i, c in enumerate(cfg["classes"])},
            num_subcarriers=cfg["num_subcarriers"], b1_mode="full",
            use_wavelet=cfg["use_wavelet"], wavelet_level=cfg["wavelet_level"],
            wavelet_thresh_mode=cfg["wavelet_mode"], use_stft=cfg["use_stft"],
            stft_reduce=cfg["stft_reduce"], nperseg=cfg["nperseg"], noverlap=cfg["noverlap"],
            add_win_len=cfg["add_win_len"], add_hop=cfg["add_hop"],
            doppler_nfft=cfg["doppler_nfft"], delay_tau=cfg["delay_tau"],
            max_time_len=cfg["max_time_len"], min_time_len=cfg["min_time_len"],
            moric_fs=cfg["moric_fs"], cache=False, augment=augment)

    def _preprocess_one(self, path):
        if path in self.memory:
            return self.memory[path]
        key = hashlib.sha256((self.signature + content_hash(path)).encode()).hexdigest()
        entry = self.disk_cache / f"{key}.npz"
        if entry.exists():
            with np.load(entry, allow_pickle=False) as stored:
                arrays = tuple(stored[f"x{i}"] for i in range(4))
        else:
            print(f"Preprocess {Path(path).parent.parent.name}/{Path(path).name}", flush=True)
            arrays = super()._preprocess_one(path)
            if not all(np.isfinite(x).all() for x in arrays):
                raise ValueError(f"Non-finite feature: {path}")
            temp = entry.with_name(entry.name + "." + uuid.uuid4().hex + ".tmp")
            with temp.open("wb") as stream:
                np.savez_compressed(stream, **{f"x{i}": x for i, x in enumerate(arrays)})
            os.replace(temp, entry)
        if not all(np.isfinite(x).all() for x in arrays):
            raise ValueError(f"Invalid cached feature: {entry}")
        self.diagnostics[path] = {"shapes": [list(x.shape) for x in arrays],
                                  "all_zero": [bool(not np.any(x)) for x in arrays]}
        if self.remember:
            self.memory[path] = arrays
        return arrays


def build_model(cfg, dataset, device):
    sample = dataset[0]
    model = ADD_DualBranch(branch1_input_dim=sample[0].shape[-1],
        doppler_dim=sample[1].shape[-1], delay_dim=sample[2].shape[-1], angle_dim=sample[3].shape[-1],
        num_classes=len(cfg["classes"]), **{key: cfg[key] for key in MODEL_KEYS if key != "classes"})
    return model.to(device)


def criterion_for(cfg):
    if not cfg["use_uncertainty"]:
        return ClassificationOnlyLoss(cfg["label_smoothing"])
    return CompositeLoss(len(cfg["classes"]), tuple(cfg["quantiles"]),
        lambda_u=cfg["lambda_u"], lambda_c=cfg["lambda_c"], label_smoothing=cfg["label_smoothing"])


def loader(dataset, cfg, shuffle=False):
    return DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=shuffle,
                      num_workers=cfg["num_workers"], pin_memory=False)


@torch.no_grad()
def predict(model, batches, device, criterion=None):
    model.eval()
    features, logits, labels, quantiles, confidence = [], [], [], [], []
    total_loss, total = 0.0, 0
    hook = model.classifier.register_forward_pre_hook(lambda module, args: features.append(args[0].detach().cpu().numpy()))
    try:
        for *xs, y in batches:
            xs, y = [x.to(device) for x in xs], y.to(device)
            if model.use_uncertainty:
                lg, qs, conf = model(*xs, return_uncertainty=True)
                quantiles.append(torch.stack(qs, 1).cpu().numpy())
                confidence.append(conf.cpu().numpy())
            else:
                lg, qs = model(*xs), None
            if criterion is not None:
                loss = criterion(lg, qs, y)[0] if model.use_uncertainty else criterion(lg, y)[0]
                total_loss += float(loss) * len(y)
            logits.append(lg.cpu().numpy())
            labels.append(y.cpu().numpy())
            total += len(y)
    finally:
        hook.remove()
    result = {"logits": np.concatenate(logits), "features": np.concatenate(features),
              "labels": np.concatenate(labels), "loss": total_loss / total if criterion is not None else None}
    if quantiles:
        result.update(quantile_logits=np.concatenate(quantiles), interval_confidence=np.concatenate(confidence))
    return result


def basic_metrics(labels, predictions, classes):
    report = classification_report(labels, predictions, labels=list(range(len(classes))),
        target_names=classes, output_dict=True, zero_division=0)
    fall = classes.index("fall") if "fall" in classes else None
    support = int(np.sum(labels == fall)) if fall is not None else 0
    tp = int(np.sum((labels == fall) & (predictions == fall))) if fall is not None else 0
    return {"n": len(labels), "accuracy": float(np.mean(labels == predictions)),
            "macro_f1": float(report["macro avg"]["f1-score"]),
            "fall_support": support, "fall_tp": tp, "fall_fn": support - tp,
            "fall_recall": tp / support if support else None, "per_class": report,
            "confusion_counts": confusion_matrix(labels, predictions, labels=list(range(len(classes)))).tolist()}


def probability_metrics(labels, probs, classes, cfg, interval_confidence=None):
    pred = probs.argmax(1)
    result = basic_metrics(labels, pred, classes)
    cal = expected_calibration_error(labels, probs, cfg["ece_bins"], cfg["ece_scheme"])
    result.update({key: float(cal[key]) for key in ("ece", "mce", "brier", "nll")})
    result.update(ece_bins=cfg["ece_bins"], ece_scheme=cfg["ece_scheme"],
                  aurc_softmax=float(risk_coverage(labels, pred, probs.max(1))["aurc"]))
    if interval_confidence is not None:
        result["aurc_interval_head"] = float(risk_coverage(labels, pred, interval_confidence)["aurc"])
    return result


def zero_evaluate(directory, prediction, records, temperature, cfg):
    directory.mkdir()
    raw = apply_temperature(prediction["logits"], 1.0)
    calibrated = apply_temperature(prediction["logits"], temperature)
    labels = prediction["labels"]
    interval = prediction.get("interval_confidence")
    write_json(directory / "metrics.json", {
        "temperature": temperature, "temperature_fit_partition": "source_validation",
        "raw": probability_metrics(labels, raw, cfg["classes"], cfg, interval),
        "temperature_scaled": probability_metrics(labels, calibrated, cfg["classes"], cfg, interval),
    })
    rows = []
    for i, record in enumerate(records):
        row = {**asdict(record), "prediction": int(raw[i].argmax()),
               "confidence_softmax": float(raw[i].max()),
               "confidence_interval_head": float(interval[i]) if interval is not None else None}
        for c, name in enumerate(cfg["classes"]):
            row[f"logit_{name}"] = float(prediction["logits"][i, c])
            row[f"prob_{name}"] = float(raw[i, c])
            row[f"prob_temperature_{name}"] = float(calibrated[i, c])
        rows.append(row)
    write_rows(directory / "predictions.csv", rows)
    arrays = {key: value for key, value in prediction.items() if isinstance(value, np.ndarray)}
    np.savez_compressed(directory / "outputs.npz", **arrays)
    return basic_metrics(labels, raw.argmax(1), cfg["classes"])


def support_query(labels, num_classes, k, seed):
    rng = np.random.default_rng(seed)
    support, query = [], []
    for c in range(num_classes):
        indices = np.flatnonzero(labels == c).copy()
        if len(indices) <= k:
            raise ValueError(f"K={k} leaves no query for class {c} (n={len(indices)})")
        rng.shuffle(indices)
        support.extend(indices[:k])
        query.extend(indices[k:])
    return np.asarray(support, dtype=int), np.asarray(query, dtype=int)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def readout_scores(support_x, support_y, query_x, method, num_classes, alpha=1.0):
    """No query labels, global target statistics, or query-dependent fitting."""
    if method == "ridge":
        classifier = RidgeClassifier(alpha=alpha)
        classifier.fit(unit(support_x), support_y)
        scores = classifier.decision_function(unit(query_x))
        if num_classes == 2:
            scores = np.stack([-scores, scores], 1)
        if not np.array_equal(classifier.classes_, np.arange(num_classes)):
            raise ValueError("Support set is missing classes")
        return scores
    sx, qx = (unit(support_x), unit(query_x)) if method == "prototype_cosine" else (support_x, query_x)
    prototypes = np.stack([sx[support_y == c].mean(0) for c in range(num_classes)])
    if method == "prototype_cosine":
        return qx @ unit(prototypes).T
    if method == "prototype_euclidean":
        return -((qx[:, None, :] - prototypes[None, :, :]) ** 2).sum(-1)
    raise ValueError(method)


def fewshot_evaluate(directory, prediction, records, cfg):
    directory.mkdir()
    x, y = prediction["features"], prediction["labels"]
    rows = []
    for k in cfg["k_values"]:
        for seed in cfg["support_seeds"]:
            support, query = support_query(y, len(cfg["classes"]), k, seed)
            group = directory / f"k_{k}" / f"support_seed_{seed}"
            group.mkdir(parents=True)
            write_rows(group / "split_manifest.csv", [{"role": role, "index": int(i), **asdict(records[i])}
                for role, indices in (("support", support), ("query", query)) for i in indices])
            baseline = basic_metrics(y[query], prediction["logits"][query].argmax(1), cfg["classes"])
            for method in cfg["fewshot_methods"]:
                scores = readout_scores(x[support], y[support], x[query], method,
                                         len(cfg["classes"]), cfg["ridge_alpha"])
                pred = scores.argmax(1)
                metrics = basic_metrics(y[query], pred, cfg["classes"])
                metrics.update(k_per_class=k, support_seed=seed, method=method,
                    feature_view="fusion", backbone="frozen_source_checkpoint",
                    support_files=len(support), query_files=len(query),
                    support_fraction=len(support) / len(y), query_zero_shot=baseline,
                    score_note="Readout decision scores; not calibrated probabilities")
                write_json(group / f"{method}_metrics.json", metrics)
                write_rows(group / f"{method}_predictions.csv", [
                    {**asdict(records[i]), "prediction": int(p),
                     **{f"score_{name}": float(scores[j, c]) for c, name in enumerate(cfg["classes"])}}
                    for j, (i, p) in enumerate(zip(query, pred))])
                rows.append({key: metrics[key] for key in ("k_per_class", "support_seed", "method",
                    "accuracy", "macro_f1", "support_files", "query_files", "support_fraction")})
    write_rows(directory / "runs.csv", rows)
    summary = []
    for k in cfg["k_values"]:
        for method in cfg["fewshot_methods"]:
            group = [r for r in rows if r["k_per_class"] == k and r["method"] == method]
            item = {"k_per_class": k, "method": method, "n_support_seeds": len(group),
                    "variation_unit": "support draws for one fixed source checkpoint; not new subjects"}
            for metric in ("accuracy", "macro_f1"):
                values = [r[metric] for r in group]
                item[metric + "_mean"] = float(np.mean(values))
                item[metric + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            summary.append(item)
    write_json(directory / "summary.json", summary)


class Tee:
    def __init__(self, console, stream):
        self.console, self.stream = console, stream
    def write(self, value):
        self.console.write(value)
        self.stream.write(value)
        self.stream.flush()
    def flush(self):
        self.console.flush()
        self.stream.flush()
    def isatty(self):
        return False


@contextmanager
def run_log(path):
    old_out, old_err = sys.stdout, sys.stderr
    with path.open("w", encoding="utf-8") as stream:
        sys.stdout, sys.stderr = Tee(old_out, stream), Tee(old_err, stream)
        try:
            yield
        finally:
            sys.stdout, sys.stderr = old_out, old_err


def run_fold(directory, train, val, test, cfg, protocol):
    directory.mkdir(parents=True, exist_ok=False)
    with run_log(directory / "run.log"):
        verify_frozen_sources()
        validate_splits(train, val, test, cfg["classes"], loso=protocol == "loso")
        write_json(directory / "config.json", {**cfg, "protocol": protocol})
        write_json(directory / "code_manifest.json", code_manifest())
        print(f"{protocol}: train={len(train)}, validation={len(val)}, test={len(test)}", flush=True)
        audit_records(directory, train, val, test)
        if cfg["dry_run"]:
            write_json(directory / "status.json", {"status": "dry_run", "trained": False})
            return None
        if protocol == "cross_scene" and cfg["mode"] in ("kshot", "both"):
            for k in cfg["k_values"]:
                support_query(np.asarray([r.label for r in test]), len(cfg["classes"]), k, cfg["support_seeds"][0])
        set_seed(cfg["seed"])
        device = torch.device("cuda" if cfg["device"] == "auto" and torch.cuda.is_available()
                              else "cpu" if cfg["device"] == "auto" else cfg["device"])
        torch.set_num_threads(cfg["torch_threads"])
        write_json(directory / "runtime.json", {"python": sys.version, "executable": sys.executable,
            "torch": torch.__version__, "numpy": np.__version__, "device": str(device),
            "scipy": scipy.__version__, "pywt": pywt.__version__,
            "cuda_available": torch.cuda.is_available()})
        train_ds, val_ds, test_ds = (CachedDataset(group, cfg, augment=augment)
                                    for group, augment in ((train, True), (val, False), (test, False)))
        model = build_model(cfg, train_ds, device)
        criterion = criterion_for(cfg)
        signature = {key: cfg[key] for key in PREPROCESS_KEYS + MODEL_KEYS}
        split_signature = {"train": [asdict(r) for r in train], "validation": [asdict(r) for r in val]}
        data_hashes = {r.path: content_hash(r.path) for r in train + val}
        checkpoint_meta = {"signature": signature, "source_split": split_signature,
            "source_hashes": data_hashes, "seed": cfg["seed"], "protocol": protocol,
            "execution_sha256": content_hash(HOME / "experiment.py"),
            "training_signature": {key: cfg[key] for key in (
                "lambda_u", "lambda_c", "label_smoothing", "epochs", "lr", "weight_decay",
                "batch_size", "warmup_epochs", "use_amp", "scheduler", "step_size", "step_gamma", "val_fraction")},
            "frozen_sources": json.loads((HOME / "frozen_sources.json").read_text(encoding="utf-8"))}
        if cfg["checkpoint"]:
            checkpoint = torch.load(absolute(cfg["checkpoint"]), map_location=device, weights_only=False)
            for key, value in checkpoint_meta.items():
                if checkpoint.get(key) != value:
                    raise ValueError(f"Checkpoint provenance mismatch: {key}")
            model.load_state_dict(checkpoint["model_state"], strict=True)
            torch.save(checkpoint, directory / "best_model.pt")
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
            if cfg["scheduler"] == "cosine":
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["epochs"], eta_min=1e-6)
            elif cfg["scheduler"] == "step":
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, cfg["step_size"], cfg["step_gamma"])
            elif cfg["scheduler"] == "none":
                scheduler = None
            else:
                raise ValueError(f"Unknown scheduler: {cfg['scheduler']}")
            scaler = torch.cuda.amp.GradScaler() if cfg["use_amp"] and device.type == "cuda" else None
            best, history = math.inf, []
            for epoch in range(1, cfg["epochs"] + 1):
                started = time.perf_counter()
                tr_loss, tr_acc = train_one_epoch_dual(model, loader(train_ds, cfg, True), device,
                    criterion, optimizer, scaler, epoch, warmup_steps=cfg["warmup_epochs"])
                result = predict(model, loader(val_ds, cfg), device, criterion)
                val_loss = result["loss"]
                if not math.isfinite(tr_loss) or not math.isfinite(val_loss):
                    raise ValueError("Non-finite training/validation loss")
                history.append({"epoch": epoch, "train_loss": tr_loss, "train_accuracy_percent": tr_acc,
                    "val_loss": val_loss, "val_accuracy": float(np.mean(result["logits"].argmax(1) == result["labels"])),
                    "lr": optimizer.param_groups[0]["lr"], "seconds": time.perf_counter() - started})
                if val_loss < best:
                    best = val_loss
                    torch.save({**checkpoint_meta, "model_state": model.state_dict(),
                        "best_epoch": epoch, "best_val_loss": best}, directory / "best_model.pt")
                if scheduler is not None:
                    scheduler.step()
                write_json(directory / "history.json", history)
                print(f"Epoch {epoch}: train_loss={tr_loss:.5f}, source_val_loss={val_loss:.5f}", flush=True)
            checkpoint = torch.load(directory / "best_model.pt", map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state"], strict=True)
        val_prediction = predict(model, loader(val_ds, cfg), device, criterion)
        np.savez_compressed(directory / "source_validation_outputs.npz", **{
            key: value for key, value in val_prediction.items() if isinstance(value, np.ndarray)})
        temperature = float(temperature_scale_fit(val_prediction["logits"], val_prediction["labels"]))
        target = predict(model, loader(test_ds, cfg), device)
        # Save embeddings even for K-shot-only mode, to make later re-evaluation traceable.
        np.savez_compressed(directory / "test_outputs.npz", **{
            key: value for key, value in target.items() if isinstance(value, np.ndarray)})
        metrics = None
        if protocol == "loso" or cfg["mode"] in ("zero", "both"):
            metrics = zero_evaluate(directory / "zero_shot", target, test, temperature, cfg)
        if protocol == "cross_scene" and cfg["mode"] in ("kshot", "both"):
            fewshot_evaluate(directory / "kshot", target, test, cfg)
        write_json(directory / "feature_diagnostics.json", {role: ds.diagnostics for role, ds in
            (("train", train_ds), ("validation", val_ds), ("test", test_ds))})
        write_json(directory / "status.json", {"status": "complete", "trained": not bool(cfg["checkpoint"]),
            "source_checkpoint": str(directory / "best_model.pt"), "formal_result": not bool(cfg["max_per_group"])})
        return metrics


def parse_arguments(protocol, argv=None):
    parser = argparse.ArgumentParser(description=f"TMC temporal cross-attention: {protocol}")
    parser.add_argument("--config")
    parser.add_argument("--data-root", "--data_root", dest="data_root", nargs="+")
    parser.add_argument("--test-data-root", "--test_data_root", dest="test_data_root", nargs="+")
    parser.add_argument("--save-dir", "--save_dir", dest="save_dir")
    parser.add_argument("--train-seeds", "--seed", dest="train_seeds", nargs="+", type=int)
    parser.add_argument("--support-seeds", nargs="+", type=int)
    parser.add_argument("--k-values", nargs="+", type=int)
    parser.add_argument("--fewshot-methods", nargs="+", choices=sorted(METHODS))
    parser.add_argument("--mode", choices=("zero", "kshot", "both"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--val-fraction", type=float)
    parser.add_argument("--device")
    parser.add_argument("--checkpoint")
    parser.add_argument("--identity-map")
    parser.add_argument("--held-out")
    parser.add_argument("--max-per-group", type=int, help="SMOKE ONLY: truncate every class/domain/file-user group")
    parser.add_argument("--dry-run", action="store_true", default=None)
    args = vars(parser.parse_args(argv))
    cfg = json.loads((HOME / "baseline_defaults.json").read_text(encoding="utf-8"))
    if args["config"]:
        override = json.loads(Path(args["config"]).read_text(encoding="utf-8"))
        for key in ("protocol", "identity_map_resolved"):
            override.pop(key, None)
        unknown = set(override) - set(cfg)
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        cfg.update(override)
    cfg.update({key: value for key, value in args.items() if key != "config" and value is not None})
    for key in ("data_root", "test_data_root"):
        if isinstance(cfg[key], str):
            cfg[key] = [cfg[key]]
        cfg[key] = [str(absolute(p)) for p in cfg[key]]
    if float(cfg["moric_fs"]) != 100.0:
        raise ValueError("This revision baseline is fixed at the user's requested 100 Hz processing")
    for key in ("train_seeds", "support_seeds", "k_values", "fewshot_methods"):
        if not cfg[key] or len(cfg[key]) != len(set(cfg[key])):
            raise ValueError(f"Empty or duplicated {key}")
    if set(cfg["fewshot_methods"]) - METHODS or any(k < 1 for k in cfg["k_values"]):
        raise ValueError("Invalid K-shot settings")
    if cfg["epochs"] < 1 or cfg["batch_size"] < 1 or cfg["num_workers"] < 0:
        raise ValueError("Invalid training settings")
    if cfg["file_ext"] != ".csv" or cfg["angle_dim"] != 4 or cfg["torch_threads"] < 1:
        raise ValueError("Frozen baseline requires CSV, four spatial descriptors, and positive thread count")
    if not 1 <= (cfg["max_time_len"] + cfg["min_time_len"]) // 2 <= 500:
        raise ValueError("Temporal length exceeds frozen Branch-1 positional encoding capacity")
    if cfg["max_per_group"] is not None and cfg["max_per_group"] < 2:
        raise ValueError("max_per_group must be at least two")
    if cfg["checkpoint"] and len(cfg["train_seeds"]) != 1:
        raise ValueError("Checkpoint evaluation requires one matching training seed")
    merged_directory = any(Path(p).name == "data_raw_11" for p in cfg["data_root"])
    if protocol == "loso" and (len(cfg["data_root"]) > 1 or merged_directory) and not cfg["identity_map"]:
        raise ValueError("Multi-environment or merged-directory LOSO requires an explicit physical identity map")
    cfg["save_dir"] = str(absolute(cfg["save_dir"]))
    return cfg


def main(protocol, argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = parse_arguments(protocol, argv)
    verify_frozen_sources()
    identities = json.loads(absolute(cfg["identity_map"]).read_text(encoding="utf-8")) if cfg["identity_map"] else None
    records = inventory(cfg["data_root"], cfg["classes"], identities, cfg["max_per_group"])
    target = inventory(cfg["test_data_root"], cfg["classes"], identities, cfg["max_per_group"]) if protocol == "cross_scene" else None
    output = Path(cfg["save_dir"])
    summaries = []
    for seed in cfg["train_seeds"]:
        run_cfg = {**cfg, "seed": seed, "identity_map_resolved": identities}
        if protocol == "cross_scene":
            tag = "+".join(Path(p).name for p in cfg["data_root"]) + "_to_" + "+".join(Path(p).name for p in cfg["test_data_root"])
            train, val = source_split(records, cfg["val_fraction"], seed)
            metrics = run_fold(output / "cross_scene" / tag / f"seed_{seed}", train, val, target, run_cfg, protocol)
            if metrics:
                summaries.append({"seed": seed, "direction": tag, **metrics})
        else:
            tag = "+".join(Path(p).name for p in cfg["data_root"])
            for held, train, val, test in loso_splits(records, cfg["val_fraction"], seed, cfg["held_out"]):
                if not re.fullmatch(r"[A-Za-z0-9_-]+", held):
                    raise ValueError("Subject IDs in identity map must use letters, numbers, hyphen or underscore")
                metrics = run_fold(output / "loso" / tag / f"seed_{seed}" / f"held_out_{held}",
                                   train, val, test, run_cfg, protocol)
                if metrics:
                    summaries.append({"seed": seed, "held_out": held, **metrics})
    # Cross-scene directions and LOSO cohorts have separate summaries.
    if summaries:
        summary_file = output / protocol / tag / "summary.json"
        previous = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.exists() else {"runs": []}
        runs = previous["runs"] + summaries
        summary = {"runs": runs, "note": "LOSO folds measure subject variation; source seeds and support seeds are different units"}
        summary["accuracy_mean"] = float(np.mean([r["accuracy"] for r in runs]))
        if protocol == "loso":
            by_seed = []
            for train_seed in sorted({r["seed"] for r in runs}):
                folds = [r for r in runs if r["seed"] == train_seed]
                values = [r["accuracy"] for r in folds]
                by_seed.append({"seed": train_seed, "n_held_out_subjects": len(folds),
                    "fold_mean_accuracy": float(np.mean(values)),
                    "between_subject_std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                    "fold_mean_macro_f1": float(np.mean([r["macro_f1"] for r in folds]))})
            summary["by_training_seed"] = by_seed
            summary["std_of_fold_means_across_training_seeds"] = float(np.std(
                [r["fold_mean_accuracy"] for r in by_seed], ddof=1)) if len(by_seed) > 1 else None
        else:
            summary["accuracy_std_across_training_seeds"] = float(np.std(
                [r["accuracy"] for r in runs], ddof=1)) if len(runs) > 1 else None
        write_json(summary_file, summary)
    print("Finished", protocol, cfg["save_dir"], flush=True)
