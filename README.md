# WiFi CSI Dual Branch Network v4

Implementation of **Toward Interpretable and Trustworthy WiFi CSI Sensing: A Physics-Guided Dual-Branch Network with Interpretable Angle–Delay–Doppler Features**.

This release contains the amplitude Transformer, the angle–delay–Doppler (ADD) encoder, temporal cross-attention fusion, the classifier, and quantile-based uncertainty heads. It includes the CSI preprocessing, losses, training utilities, calibration and selective prediction utilities, configurations, and a recording-level D9 split manifest.

## Version and architecture

The model is `src/model_ADD_DualBranch_v4.py`. The historical training entry point is v5 (`src/legacy_run_dualbranch_v5.py`); the two version numbers describe different files.

- The amplitude and ADD branches retain sequences before pooling.
- Amplitude provides Q; ADD provides K and V. Attention has shape `[batch, amplitude_time, ADD_time]`.
- The attended context is pooled, scaled and concatenated with the amplitude feature, then passed through the fusion MLP and prediction heads.
- Doppler, delay and spatial descriptors are encoded separately, concatenated and processed by the ADD TCN.

The numerical model and dependencies are frozen. `src/frozen_sources.json` records their source hashes; `release_manifest.json` records the files in this release. The loader retains its historical class name, `CSIDataset_MIMO_v3`, inside the v4 filename.

## Installation

Use Python 3.10 or later. Install a PyTorch build suitable for your machine, then install the remaining dependencies:

```bash
python -m pip install torch
python -m pip install -r requirements.txt
```

CUDA is recommended for training. The original CSI preprocessing uses NumPy/SciPy on the CPU and is cached on disk; this release does not claim GPU preprocessing. CPU execution is supported for checks and small runs.

Run commands from the repository root. All relative data, cache and output paths resolve from this root.

## Data and sample unit

Each CSV is one complete action recording and one classification sample. Windows inside a recording are feature-extraction windows, not independent classification examples. Raw data and trained checkpoints are not included in this code release.

Expected D9 layout:

```text
data/data_csi/data_raw_9/
  walk/user_6_sample_17_walk_A.csv
  run/...
  sitdown/...
  standup/...
  fall/...
  lie_down/...
  bend/...
```

Each MIMO CSV has a header row and an index column, followed by 57 subcarrier rows and groups of eight data columns per frame: real and imaginary parts for four links. The loader skips the header and index column, then removes the four pilot subcarriers and the zero subcarrier, leaving 52 subcarriers. See `src/dataset_dual_mimo_v4.py` for the exact column ordering and processing. The supplied configurations process all recordings at 100 Hz without resampling.

The published in-domain manifest uses D9, with 363 training, 105 validation and 65 test recordings. Splitting is within activity–participant groups; train and validation counts are rounded down from nominal 70/20/10 ratios, with the remainder assigned to test. This is an in-domain protocol, not LOSO. The file manifest is fixed across training seeds.

## In-domain evaluation

Audit the split and raw recording hashes without training:

```bash
python src/run_indomain.py --data-root data/data_csi/data_raw_9 --save-dir output/indomain_audit --train-seeds 789 --dry-run
```

Train five seeds using the same split:

```bash
python src/run_indomain.py --data-root data/data_csi/data_raw_9 --save-dir output/indomain_v4 --train-seeds 42 123 456 789 2024 --epochs 80 --batch-size 8 --device cuda
```

An absolute data path may be supplied. The in-domain entry point maps the fixed manifest to that directory and verifies every recording hash. Outputs are isolated by seed and include configuration, split inventory, source hashes, runtime information, training history, checkpoint, validation outputs and test predictions. Checkpoint selection and temperature fitting use validation data. Existing seed output directories are not overwritten.

Changing a training seed does not generate a different in-domain file split. Five training seeds measure initialization/training variability; they do not create additional participants or test recordings. The commands produce fresh results; no pretrained scores are bundled.

## Supplementary cross-environment and LOSO protocols

These are separate evaluation settings and must not be substituted for in-domain results.

```bash
# D10 to D9, zero-shot
python src/run_crossdomain.py --config configs/d10_to_d9.json --mode zero --train-seeds 789 --save-dir output/d10_to_d9 --device cuda

# D10 to D9, zero-shot and frozen-feature K-shot readouts
python src/run_crossdomain.py --config configs/d10_to_d9.json --mode both --k-values 1 3 5 --train-seeds 789 --save-dir output/d10_to_d9_kshot --device cuda

# D9 LOSO: each participant is held out entirely in turn
python src/run_loso.py --config configs/loso_d9.json --train-seeds 789 --save-dir output/loso_d9 --device cuda
```

Use `--dry-run` to audit these protocols before training. Source/target directories and direction must be explicit. K-shot refers to prototype or ridge readouts on frozen embeddings, not end-to-end network fine-tuning. Support and query recordings are disjoint; target labels do not select the source checkpoint. Support-draw seeds and training seeds describe different sources of variability. Cross-environment training seeds in the historical runner also seed its source split; use saved manifests when comparisons require an identical source split.

For LOSO, one complete participant is the test set and all remaining participants supply training/validation data. Merged or multiple environments require a confirmed physical identity map; the provided template must be filled before use.

## Checks and implementation notes

```bash
python src/test_protocols.py
python scripts/verify_release.py
```

The historical v5 entry point is retained for source provenance. Prefer the documented entry points: the historical CLI has legacy path defaults and a fixed trustworthiness output location. The public in-domain wrapper changes execution and output handling only; the model, loss and feature computations are unchanged. NumPy, SciPy, PyWavelets and PyTorch versions are written into each run. Cached features are invalidated when the relevant loader or preprocessing libraries change.

The Doppler module includes an independent implementation of the MORIC delay–Doppler processing approach and linear phase correction; the scientific references are retained in its module documentation. No third-party pretrained weights, baseline implementations, private datasets, or paper/reviewer files are included here.

## 中文说明

本仓库发布修订稿采用的v4时序cross-attention模型。历史运行脚本为v5，模型为v4，加载器文件为v4但类名仍为`CSIDataset_MIMO_v3`。同域主入口是`src/run_indomain.py`，D9固定为363/105/65个完整CSV，默认按100 Hz处理。原始数据及训练权重不随本次代码发布上传；拿到对应数据后，先运行`--dry-run`核对文件，再正式训练。跨环境和LOSO作为独立的补充协议提供。
