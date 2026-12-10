"""Portable D9 in-domain entry point for the frozen v4 temporal-attention model."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import experiment as exp


def load_split(manifest, data_root, classes):
    """Map the published recording manifest to the user's D9 data directory."""
    with Path(manifest).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if Counter(row["role"] for row in rows) != {"train": 363, "validation": 105, "test": 65}:
        raise ValueError("The D9 protocol requires the complete 363/105/65 split")
    groups = {role: [] for role in ("train", "validation", "test")}
    seen = set()
    for row in rows:
        label = int(row["label"])
        if row["domain"] != "data_raw_9" or classes[label] != row["class_name"]:
            raise ValueError("Unexpected D9 domain or class mapping")
        path = (Path(data_root) / row["class_name"] / Path(row["path"]).name).resolve()
        if not path.is_relative_to(Path(data_root).resolve()) or path in seen:
            raise ValueError("Invalid or repeated recording path")
        if exp.content_hash(path) != row["sha256"]:
            raise ValueError(f"Recording does not match the published split: {path}")
        seen.add(path)
        groups[row["role"]].append(exp.Record(str(path), row["class_name"], label,
            row["domain"], row["subject"], row["subject"]))
    exp.validate_splits(groups["train"], groups["validation"], groups["test"], classes)
    return groups


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=exp.PROJECT / "configs/indomain_d9.json")
    parser.add_argument("--manifest", type=Path, default=exp.PROJECT / "splits/indomain_d9_paper_seed789.csv")
    parser.add_argument("--data-root")
    parser.add_argument("--save-dir")
    parser.add_argument("--cache-dir")
    parser.add_argument("--train-seeds", nargs="+", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    cfg = json.loads((exp.HOME / "baseline_defaults.json").read_text(encoding="utf-8"))
    override = json.loads(args.config.read_text(encoding="utf-8"))
    if set(override) - set(cfg):
        raise ValueError("Unknown configuration keys")
    cfg.update(override)
    for name in ("data_root", "save_dir", "cache_dir", "train_seeds", "epochs", "batch_size", "device"):
        value = getattr(args, name)
        if value is not None:
            cfg[name] = value
    if (float(cfg["moric_fs"]) != 100 or cfg["epochs"] < 1 or cfg["batch_size"] < 1
            or not cfg["train_seeds"] or len(set(cfg["train_seeds"])) != len(cfg["train_seeds"])):
        raise ValueError("Require 100 Hz processing, positive training settings and unique seeds")
    cfg.update(mode="zero", dry_run=args.dry_run, checkpoint=None, max_per_group=None,
        test_data_root=None, split_source="published_fixed_recording_manifest",
        shared_manifest_sha256=exp.content_hash(args.manifest))
    data_root = exp.absolute(cfg["data_root"])
    cfg["data_root"] = [str(data_root)]
    exp.verify_frozen_sources()
    groups = load_split(args.manifest, data_root, cfg["classes"])
    destination = exp.absolute(cfg["save_dir"])
    destination.mkdir(parents=True, exist_ok=True)
    print(f"D9 in-domain: train=363, validation=105, test=65; fixed split; seeds={cfg['train_seeds']}", flush=True)
    scores = []
    for seed in cfg["train_seeds"]:
        run_cfg = {**cfg, "seed": seed}
        directory = destination / f"seed_{seed}"
        result = exp.run_fold(directory, groups["train"], groups["validation"], groups["test"], run_cfg, "indomain")
        if not args.dry_run:
            (directory / "zero_shot").rename(directory / "test")
            row = {"seed": seed, **result}
            exp.write_json(directory / "summary.json", {**row, "protocol": "indomain", "dataset": "D9"})
            scores.append(row)
    if scores:
        exp.write_rows(destination / "test_results.csv", scores)


if __name__ == "__main__":
    main()
