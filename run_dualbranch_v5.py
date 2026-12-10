"""
run_dualbranch_v3.py

这个版本是针对v2进行了优化，以提升模型能力，新的CSI数据格式如下：
新格式 MIMO CSV（57×8T）已经包含了推导 Branch-1 所需的全部幅度信息。
一次读取 → 两路分别提取。
| 模式         | 维度         | 说明                        |
| ---------- | ---------- | ------------------------- |
| `'mean'`   | 57         | 四路天线对幅度取均值，与旧 52 最接近，便于对比 |
| `'full'`   | 228 = 57×4 | 保留所有天线对的独立幅度，信息最完整，推荐     |
| `'per_tx'` | 114 = 57×2 | 在 rx 维度取均值，保留发射天线间差异      |

推荐用 'full'（228维），因为 LSTM 处理 [T, 228] 的时序完全没有问题，而且四路天线对的幅度差异本身就是运动感知的有效特征。
=================
Main experiment entry-point for the ADD Dual-Branch network.

Usage
-----
  python -m <your_package>.run_dualbranch  [--config path/to/config.yaml]

Or import and call `main(cfg)` directly with a config dict.

Directory layout expected
-------------------------
DATA_ROOT/
  <class_name>/
    <sample>_user_<id>_<...>.csv   (or .npy)

增加了池化代码，修正了v4版本的错误

"""
import time
import os
import argparse
import json
import random
from pprint import pprint

import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# ── Internal imports (adjust package name as needed) ──────────
from utils      import set_seed, collect_files, split_dataset
from dataset_dual_mimo_v4  import CSIDataset_MIMO_v3                          # 基于v2修改
from model_ADD_DualBranch_v4 import ADD_DualBranch
from losses     import CompositeLoss, ClassificationOnlyLoss
from train_dualbranch import train_one_epoch_dual, evaluate_dual
from trustworthiness_eval import (collect_predictions, evaluate_trustworthiness, UncertaintySource)

# ──────────────────────────────────────────────────────────────
#  Default configuration
# ──────────────────────────────────────────────────────────────

DEFAULT_CFG = dict(

    # ── Data ──────────────────────────────────────────────────
    data_root   = "../data/data_raw_1/",
    test_data_root = None,         # 跨域模式：测试集来自这个根目录；None 表示常规切分
    classes     = ["walk", "run", "sitdown", "standup",
                   "fall", "lie_down", "bend"],
    file_ext    = ".csv",
    # subcarriers = 52,
     # ── 新增 ──────────────────────────────────────────────────
    num_subcarriers = 57-5 ,           # 新格式中去掉了4个导频子载波和1个0子载波，剩57-5=52个有效子载波

    # ── Data split ────────────────────────────────────────────
    train_ratio = 0.70,
    val_ratio   = 0.20,
    test_ratio  = 0.10,
    seed        = 42,

    # ── Branch-1 pre-processing ───────────────────────────────
    use_wavelet     = True,
    wavelet_level   = 4,
    wavelet_mode    = "soft",
    use_stft        = True,
    stft_reduce     = True,
    nperseg         = 2,
    noverlap        = 1,
    max_time_len    = 500,
    min_time_len    = 200,

    # ── Branch-2 ADD feature hyper-params ─────────────────────
    add_win_len    = 6,          #旧值为6
    add_hop        = 2,
    doppler_nfft   = 64,   # → F_doppler = 17
    delay_tau      = 26,   # τ_max delay taps
    # ── 必须改动 ──────────────────────────────────────────────
    # angle_top_k    = 8,    # top-k eigenvalues  → F_angle = 9
    angle_dim  = 4,                 # 旧: angle_top_k + 1 = 9 新: 固定 4（λ₁_n, λ₂_n, eff_rank, log_cond）

    # ── Model architecture ────────────────────────────────────
    lstm_hidden_dim   = 128,   #初始值是128                                        新的数据集中，128维度的LSTM将能力验证不足
    lstm_num_layers   = 2,       #初始值是2
    bidirectional     = True,
    add_hidden_dim    = 64,    #初始值是32
    add_tcn_layers    = 8,       #初始值是3  ， 8也是不错的选择
    add_tcn_kernel    = 3,
    dropout           = 0.3,           #初始值是0.3
    use_uncertainty   = True,
    quantiles         = [0.1, 0.9],

    # ── Loss ──────────────────────────────────────────────────
    lambda_u        = 0.10,
    lambda_c        = 0.05,
    label_smoothing = 0.10,

    # ── Training ──────────────────────────────────────────────
    epochs         = 80,
    batch_size     = 32,
    lr             = 1e-3,
    weight_decay   = 1e-4,
    warmup_epochs  = 3,
    use_amp        = True,       # automatic mixed precision (CUDA only)
    num_workers    = 4,
    cache_dataset  = True,

    # ── Scheduler ─────────────────────────────────────────────
    scheduler      = "cosine",   # "cosine" | "step" | "none"
    step_size      = 20,
    step_gamma     = 0.5,

    # ── Output ────────────────────────────────────────────────
    save_dir       = "../results_dualbranch/",
    eval_uncertainty_on_test = True,
    branch2_enabled=True,   #是否开启ADD分支
    use_doppler=True,
    use_angle=True,
    use_delay=True,
)


# ──────────────────────────────────────────────────────────────
#  Helper: print table header
# ──────────────────────────────────────────────────────────────

def _print_header():
    print(
        f"{'Epoch':>6}  {'Train Loss':>10}  {'Train Acc':>10}  "
        f"{'Val Loss':>10}  {'Val Acc':>10}  {'LR':>10}"
    )
    print("-" * 68)

# ──────────────────────────────────────────────────────────────
#  数据收集 helpers — 池化 / 跨域支持
# ──────────────────────────────────────────────────────────────

def _normalize_roots(roots):
    """
    把多种格式（None / str / list）统一成 list[str]。
      - "a/b/"             → ["a/b/"]
      - "a/b/, c/d/"       → ["a/b/", "c/d/"]   （逗号分隔的多根，CLI 输入会走这条）
      - ["a/b/", "c/d/"]   → ["a/b/", "c/d/"]
      - None                → None
    """
    if roots is None:
        return None
    if isinstance(roots, (list, tuple)):
        return [str(r).strip() for r in roots if str(r).strip()]
    if isinstance(roots, str):
        if "," in roots:
            return [p.strip() for p in roots.split(",") if p.strip()]
        return [roots.strip()]
    raise TypeError(f"data_root 类型不支持: {type(roots)}")


def _collect_from_roots(roots, classes, file_ext):
    """
    从一个或多个根目录收集文件，按类别 → 用户 → 文件列表 嵌套合并。
    路径全部保留为完整路径，保证 dataset 的 cache key 不冲突。

    池化场景下的用户合并语义：
      - 数据集 9 的 user_6 与数据集 10 的 user_6 视为同一个 user_6
      - 该用户的所有文件（跨根目录）合并后再交给 split_dataset 按 70:20:10 切分
      - 每个切分集合都会自然包含来自不同根目录的数据，符合池化训练直觉

    Returns
    -------
    merged       : {class_name: {user_id: sorted list of full paths}}
                   嵌套格式，与 utils.collect_files 的返回格式完全一致，
                   可以直接喂给 split_dataset。
    per_root_cnt : {root: {class_name: file_count}}
                   每个根目录每类的文件数，便于打印诊断。
    """
    roots = _normalize_roots(roots)
    if not roots:
        raise ValueError("数据根目录为空")

    merged = {c: {} for c in classes}
    per_root_cnt = {}

    for root in roots:
        if not os.path.isdir(root):
            print(f"[WARN] 根目录不存在: {root}（已跳过）")
            per_root_cnt[root] = {c: 0 for c in classes}
            continue
        grouped_one = collect_files(root, classes, file_ext)
        # collect_files 返回 {class: {user_id: [paths]}}
        per_root_cnt[root] = {
            c: sum(len(v) for v in grouped_one.get(c, {}).values())
            for c in classes
        }
        for c in classes:
            for user_id, files in grouped_one.get(c, {}).items():
                if user_id not in merged[c]:
                    merged[c][user_id] = []
                merged[c][user_id].extend(files)

    # 排序保证多 seed 跨次运行的文件顺序一致（公平对比的前提）
    for c in classes:
        for user_id in merged[c]:
            merged[c][user_id] = sorted(merged[c][user_id])

    return merged, per_root_cnt


def _split_train_val_only(grouped, train_ratio_relative, seed):
    """
    跨域模式：把训练域按用户均衡切成 train + val（不切 test）。
    保持与 utils.split_dataset 一致的"按用户分别打乱"语义。

    train_ratio_relative ∈ (0, 1) 是 train 占 train+val 的比例。
    """
    set_seed(seed)            # 与 split_dataset 用同一个 set_seed，保证打乱行为一致
    train_files, val_files = [], []
    for cls, users in grouped.items():
        for user_id, files in users.items():
            shuffled = list(files)
            random.shuffle(shuffled)
            n = len(shuffled)
            n_train = int(n * train_ratio_relative)
            train_files.extend(shuffled[:n_train])
            val_files.extend(shuffled[n_train:])
    return train_files, val_files


def _print_root_summary(per_root_cnt, classes, label="数据"):
    """打印每个根目录每类的文件数，便于核对。"""
    print(f"\n[{label} 文件分布]")
    header = f"{'根目录':<50s}  " + "  ".join(f"{c:>9s}" for c in classes) + f"  {'total':>7s}"
    print(header)
    print("-" * len(header))
    grand_total = 0
    for root, cnt in per_root_cnt.items():
        line_total = sum(cnt[c] for c in classes)
        grand_total += line_total
        line = f"{root:<50s}  " + "  ".join(f"{cnt[c]:>9d}" for c in classes) + f"  {line_total:>7d}"
        print(line)
    print(f"{'':<50s}  " + "  ".join(f"{'':>9s}" for _ in classes) + f"  {grand_total:>7d}")
    print()


# ──────────────────────────────────────────────────────────────
#  画出训练过程中的损失曲线和准确率曲线
# ──────────────────────────────────────────────────────────────

def plot_curves(history, save_dir):
    """把训练曲线保存到 save_dir/curves.png（不再依赖全局 cfg）。"""
    train_losses = [item.get('tr_loss', None) for item in history]
    val_losses = [item.get('val_loss', None) for item in history]
    train_accs = [item.get('tr_acc', None) for item in history]
    val_accs = [item.get('val_acc', None) for item in history]
    fig = plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label="Train Acc.")
    plt.plot(val_accs, label="Val Acc.")
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(save_dir, "curves.png"))
    plt.close(fig)              # 多 seed 跑要关掉，否则会持续累积内存
    return


# ──────────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────────

def main(cfg: dict):
    pprint(cfg)
    set_seed(cfg["seed"])
    os.makedirs(cfg["save_dir"], exist_ok=True)

    # ── Save config ───────────────────────────────────────────
    with open(os.path.join(cfg["save_dir"], "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    # ── Device ────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # ── Collect & split files ─────────────────────────────────
    classes      = cfg["classes"]
    class_to_idx = {c: i for i, c in enumerate(classes)}

    test_root = cfg.get("test_data_root")
    file_ext  = cfg["file_ext"]

    if test_root is None:
        # ────────────────────────────────────────────────────
        # 模式 A：常规 / 池化训练
        #   data_root 单值 → 与原行为完全一致
        #   data_root 多值 → 池化训练（合并多个根目录）
        #   按 train/val/test 比例统一切分
        # ────────────────────────────────────────────────────
        grouped, per_root_cnt = _collect_from_roots(
            cfg["data_root"], classes, file_ext
        )
        n_roots = len(per_root_cnt)
        mode_label = "常规切分" if n_roots == 1 else f"池化训练（{n_roots} 个根目录）"
        print(f"\n[INFO] 数据模式: {mode_label}")
        _print_root_summary(per_root_cnt, classes, label="训练/验证/测试")

        train_files, val_files, test_files = split_dataset(
            grouped,
            cfg["train_ratio"], cfg["val_ratio"], cfg["test_ratio"],
            seed=cfg["seed"],
        )

    else:
        # ────────────────────────────────────────────────────
        # 模式 B：跨域评估
        #   data_root      → 训练域，按 train_ratio:val_ratio 切成 train + val
        #   test_data_root → 测试域，整个集合作为 test
        # 注意：train_ratio + val_ratio 在跨域模式下会自动归一化为 1.0
        # ────────────────────────────────────────────────────
        print(f"\n[INFO] 数据模式: 跨域评估")
        train_grouped, train_root_cnt = _collect_from_roots(
            cfg["data_root"], classes, file_ext
        )
        test_grouped, test_root_cnt = _collect_from_roots(
            test_root, classes, file_ext
        )
        _print_root_summary(train_root_cnt, classes, label="训练域 (train+val)")
        _print_root_summary(test_root_cnt, classes, label="测试域 (test 全集)")

        # 训练域里只切 train+val
        denom = cfg["train_ratio"] + cfg["val_ratio"]
        train_ratio_relative = cfg["train_ratio"] / denom
        train_files, val_files = _split_train_val_only(
            train_grouped, train_ratio_relative, seed=cfg["seed"]
        )

        # 测试域全部用作 test（嵌套结构 → 扁平列表）
        test_files = []
        for c in classes:
            for user_id, files in test_grouped.get(c, {}).items():
                test_files.extend(files)

    print(
        f"[INFO] Files → train:{len(train_files)}  "
        f"val:{len(val_files)}  test:{len(test_files)}"
    )

    # ── Shared dataset kwargs ─────────────────────────────────
    ds_kw = dict(
        class_to_idx   = class_to_idx,
        use_wavelet    = cfg["use_wavelet"],
        max_time_len   = cfg["max_time_len"],
        min_time_len   = cfg["min_time_len"],
        subcarriers    = cfg["num_subcarriers"],
        use_stft       = cfg["use_stft"],
        stft_reduce    = cfg["stft_reduce"],
        nperseg        = cfg["nperseg"],
        noverlap       = cfg["noverlap"],
        wavelet_level  = cfg["wavelet_level"],
        wavelet_threshold_mode = cfg["wavelet_mode"],
        add_win_len    = cfg["add_win_len"],
        add_hop        = cfg["add_hop"],
        doppler_nfft   = cfg["doppler_nfft"],
        delay_tau      = cfg["delay_tau"],
        angle_dim    = cfg["angle_dim"],                                 ##这个需要修改，适配新的数据格式
        cache          = cfg["cache_dataset"],
    )

    print("[INFO] Building datasets (this may take a while if cache=True)…")
    # train_ds = CSIDataset_ADD(train_files, augment=True,  **ds_kw)
    # val_ds   = CSIDataset_ADD(val_files,   augment=False, **ds_kw)
    # test_ds  = CSIDataset_ADD(test_files,  augment=False, **ds_kw)
    train_ds = CSIDataset_MIMO_v3(
        train_files, class_to_idx,   num_subcarriers=cfg["num_subcarriers"],
        b1_mode='full',  # 228 维，推荐；改 'mean' 得 57 维与旧版对比
        add_win_len=cfg['add_win_len'],
        add_hop=cfg['add_hop'],
        doppler_nfft=cfg['doppler_nfft'],
        delay_tau=cfg['delay_tau'],
        augment=True,  cache=True,
        nperseg=cfg["nperseg"],
        noverlap=cfg["noverlap"],
    )

    val_ds = CSIDataset_MIMO_v3(
        val_files, class_to_idx, num_subcarriers=cfg["num_subcarriers"],
        b1_mode='full',  # 228 维，推荐；改 'mean' 得 57 维与旧版对比
        add_win_len=cfg['add_win_len'],
        add_hop=cfg['add_hop'],
        doppler_nfft=cfg['doppler_nfft'],
        delay_tau=cfg['delay_tau'],
        augment=False, cache=True,
        nperseg=cfg["nperseg"],
        noverlap=cfg["noverlap"],
    )

    test_ds = CSIDataset_MIMO_v3(
        test_files, class_to_idx, num_subcarriers=cfg["num_subcarriers"],
        b1_mode='full',
        add_win_len=cfg['add_win_len'],
        add_hop=cfg['add_hop'],
        doppler_nfft=cfg['doppler_nfft'],
        delay_tau=cfg['delay_tau'],
        augment=False, cache=True,
        nperseg=cfg["nperseg"],
        noverlap=cfg["noverlap"],
    )




    # ── Infer Branch-1 feature dimension ──────────────────────
    if train_ds.feature_dim_b1 is None:
        # Force load one sample to determine dim
        _ = train_ds[0]
    branch1_input_dim = train_ds.feature_dim_b1
    print(f"[INFO] Branch-1 feature dim : {branch1_input_dim}")
    print(f"[INFO] Branch-2 dims  →  "
          f"Doppler:{train_ds.feature_dim_doppler}  "
          f"Delay:{train_ds.feature_dim_delay}  "
          f"Angle:{train_ds.feature_dim_angle}")

    # ── Data loaders ──────────────────────────────────────────
    loader_kw = dict(
        batch_size  = cfg["batch_size"],
        num_workers = cfg["num_workers"],
        pin_memory  = (device.type == "cuda"),
    )
    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kw)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kw)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kw)

    # ── Model ─────────────────────────────────────────────────
    quantiles = tuple(cfg["quantiles"])
    model = ADD_DualBranch(
        branch1_input_dim = train_ds.feature_dim_b1,   # 动态获取
        lstm_hidden_dim   = cfg["lstm_hidden_dim"],
        lstm_num_layers   = cfg["lstm_num_layers"],
        bidirectional     = cfg["bidirectional"],
        doppler_dim       = train_ds.feature_dim_doppler,
        delay_dim         = train_ds.feature_dim_delay,
        angle_dim         = train_ds.feature_dim_angle,   # = 4
        add_hidden_dim    = cfg["add_hidden_dim"],
        add_tcn_layers    = cfg["add_tcn_layers"],
        add_tcn_kernel    = cfg["add_tcn_kernel"],
        num_classes       = len(classes),
        dropout           = cfg["dropout"],
        use_uncertainty   = cfg["use_uncertainty"],
        quantiles         = quantiles,
        branch2_enabled=cfg["branch2_enabled"],  # Branch-2 ablation toggle
        use_doppler=cfg["use_doppler"],  # Doppler ablation toggle
        use_delay=cfg["use_delay"],  # Delay ablation toggle
        use_angle=cfg["use_angle"],  # Angle ablation toggle
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Model parameters: {n_params:,}")

    # ── Loss ──────────────────────────────────────────────────
    if cfg["use_uncertainty"]:
        criterion = CompositeLoss(
            num_classes     = len(classes),
            quantiles       = quantiles,
            lambda_u        = cfg["lambda_u"],
            lambda_c        = cfg["lambda_c"],
            label_smoothing = cfg["label_smoothing"],
        )
    else:
        criterion = ClassificationOnlyLoss(
            label_smoothing = cfg["label_smoothing"]
        )

    # ── Optimiser ─────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr           = cfg["lr"],
        weight_decay = cfg["weight_decay"],
    )

    # python
    # 放在 optimizer = torch.optim.AdamW(...) 之后
    # def _check_params_in_optimizer(model, optimizer):
    #     opt_params = {id(p) for g in optimizer.param_groups for p in g['params']}
    #     for name, p in model.named_parameters():
    #         in_opt = id(p) in opt_params
    #         print(f"{name:60s}  requires_grad={p.requires_grad}  in_optimizer={in_opt}  shape={tuple(p.shape)}")
    #     print("Total params:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    # _check_params_in_optimizer(model, optimizer)

    # ── Scheduler ─────────────────────────────────────────────
    sched_name = cfg["scheduler"].lower()
    if sched_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg["epochs"], eta_min=1e-6
        )
    elif sched_name == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=cfg["step_size"], gamma=cfg["step_gamma"]
        )
    else:
        scheduler = None

    # ── AMP scaler ────────────────────────────────────────────
    use_amp = cfg["use_amp"] and (device.type == "cuda")
    scaler  = torch.cuda.amp.GradScaler() if use_amp else None

    # ── Training loop ─────────────────────────────────────────
    best_val_acc  = 0.0
    best_val_loss = float('inf')                # 修复：原写死 1.5，会让某些配置一次都不保存 ckpt
    best_ckpt     = os.path.join(cfg["save_dir"], "best_model.pt")
    history       = []

    # _print_header()
    for epoch in range(1, cfg["epochs"] + 1):
        tr_loss, tr_acc = train_one_epoch_dual(
            model, train_loader, device, criterion, optimizer,
            scaler, epoch, warmup_steps=cfg["warmup_epochs"],
        )

        val_res = evaluate_dual(
            model, val_loader, device, criterion,
            classes=None, save_path=None, return_uncertainty=False,
        )
        val_loss = val_res["avg_loss"]
        val_acc  = val_res["avg_acc"]

        current_lr = optimizer.param_groups[0]["lr"]
        # print(
        #     f"{epoch:>6}  {tr_loss:>10.4f}  {tr_acc:>9.2f}%  "
        #     f"{val_loss:>10.4f}  {val_acc:>9.2f}%  {current_lr:>10.2e}"
        # )

        history.append(
            dict(epoch=epoch, tr_loss=tr_loss, tr_acc=tr_acc,
            val_loss=val_loss, val_acc=val_acc, lr=current_lr,
        ))

        # ── Save best model ───────────────────────────────────
        # if val_acc > best_val_acc:
        #     best_val_acc = val_acc
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_ckpt)
            print(f"  ✓ Best model saved  (val_acc={val_acc:.2f}%)")

        if scheduler is not None:
            scheduler.step()

     # ── Plot curves ────────────────────────────────────────────
    plot_curves(history, cfg["save_dir"])


    # ── Save training history ─────────────────────────────────
    with open(os.path.join(cfg["save_dir"], "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # ── Final test evaluation ─────────────────────────────────
    print("\n[INFO] Loading best model for test evaluation…")
    model.load_state_dict(torch.load(best_ckpt, map_location=device))

    test_save = os.path.join(cfg["save_dir"], "test_results")
    test_res  = evaluate_dual(
        model, test_loader, device, criterion,
        classes   = classes,
        save_path = test_save,
        return_uncertainty = cfg["eval_uncertainty_on_test"],
    )

    print("\n" + "=" * 50)
    print(f"  Test Accuracy : {test_res['avg_acc']:.2f}%")
    print(f"  Test Loss     : {test_res['avg_loss']:.4f}")
    if "confidence_mean" in test_res:
        print(f"  Confidence (mean ± std) : "
              f"{test_res['confidence_mean']:.4f} ± {test_res['confidence_std']:.4f}")
        print(f"  Flagged (low-conf)      : {test_res['flagged_ratio']*100:.1f}%")
    print("=" * 50)

    # Save test summary
    test_summary = {k: v for k, v in test_res.items()
                    if k not in ("all_preds", "all_labels", "report")}
    with open(os.path.join(cfg["save_dir"], "test_summary.json"), "w") as f:
        json.dump(test_summary, f, indent=2)

    # 1) 收集测试集预测（对模型输出做了容错，tuple/dict/单 tensor 都能解）
    print("Collecting test predictions...")
    pr = collect_predictions(model, test_loader, device="cuda",
                             unc=UncertaintySource(mode="softmax"))

    # 2. 收集验证集预测（你已经做了）
    print("Collecting validation predictions for temperature scaling...")
    pr_val = collect_predictions(
        model, val_loader, device="cuda",
        unc=UncertaintySource(mode='softmax')
    )

    # 3) 一键产出 4 图 + 指标 + LaTeX 行
    evaluate_trustworthiness(
        y_true=pr["y_true"], logits=pr["logits"],
        out_dir="./results/trust/dataset9",
        class_names=["walk", "run", "sitdown", "standup", "fall", "lie_down", "bend"],
        fall_class="fall", tag="dataset9",
        logits_val=pr_val['logits'], y_val=pr_val['y_true'],  # 选填：做温度缩放对照
    )

    print("[INFO] Trustworthiness evaluation completed.")

    return test_res


# ──────────────────────────────────────────────────────────────
#  Multi-seed runner — 评估训练方差
# ──────────────────────────────────────────────────────────────

def run_multi_seed(cfg: dict, seeds: list):
    """
    用同一份 cfg 跑多个 seed，每个 seed 训练独立保存到 save_dir/seed_<N>/，
    最后聚合并打印 mean ± std。

    seed 同时影响数据划分（split_dataset）和模型初始化，
    给出"端到端实验方差"——也就是消融对比里最该关注的那个数。
    """
    base_save_dir = cfg["save_dir"]
    os.makedirs(base_save_dir, exist_ok=True)

    print(f"\n{'#'*70}")
    print(f"#  Multi-seed run: {len(seeds)} seeds = {seeds}")
    print(f"#  Base save_dir : {base_save_dir}")
    print(f"#  Branch-2 cfg  : enabled={cfg.get('branch2_enabled')}, "
          f"doppler={cfg.get('use_doppler')}, "
          f"angle={cfg.get('use_angle')}, "
          f"delay={cfg.get('use_delay')}")
    print(f"{'#'*70}\n")

    per_seed_results = []

    for i, seed in enumerate(seeds, 1):
        print(f"\n{'='*70}")
        print(f"  Seed {seed}   ({i}/{len(seeds)})")
        print(f"{'='*70}")

        cfg_run = dict(cfg)                                 # shallow copy
        cfg_run["seed"]     = seed
        cfg_run["save_dir"] = os.path.join(base_save_dir, f"seed_{seed}")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()                        # 释放上一轮显存

        try:
            test_res = main(cfg_run)
            per_seed_results.append(dict(
                seed      = seed,
                test_acc  = float(test_res["avg_acc"]),
                test_loss = float(test_res["avg_loss"]),
                save_dir  = cfg_run["save_dir"],
                error     = None,
            ))
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[ERROR] seed={seed} failed: {e}")
            per_seed_results.append(dict(
                seed=seed, test_acc=None, test_loss=None,
                save_dir=cfg_run["save_dir"], error=str(e),
            ))

    # ── Aggregate ─────────────────────────────────────────────
    valid = [r for r in per_seed_results if r["error"] is None]
    if not valid:
        print("\n[FATAL] All seeds failed.")
        return None

    accs   = np.array([r["test_acc"]  for r in valid])
    losses = np.array([r["test_loss"] for r in valid])

    n = len(accs)
    # ddof=1：样本标准差（n-1 分母），评估方差更保守
    acc_mean,  acc_std  = float(accs.mean()),  float(accs.std(ddof=1)  if n > 1 else 0.0)
    loss_mean, loss_std = float(losses.mean()), float(losses.std(ddof=1) if n > 1 else 0.0)

    summary = dict(
        n_seeds_requested = len(seeds),
        n_seeds_succeeded = n,
        seeds             = seeds,
        per_seed          = per_seed_results,
        config_summary    = dict(
            branch2_enabled = cfg.get("branch2_enabled"),
            use_doppler     = cfg.get("use_doppler"),
            use_angle       = cfg.get("use_angle"),
            use_delay       = cfg.get("use_delay"),
            add_fusion_mode = cfg.get("add_fusion_mode", "sum"),
            epochs          = cfg.get("epochs"),
            lr              = cfg.get("lr"),
            add_hidden_dim  = cfg.get("add_hidden_dim"),
            add_tcn_layers  = cfg.get("add_tcn_layers"),
            data_root       = cfg.get("data_root"),
            test_data_root  = cfg.get("test_data_root"),
        ),
        aggregate = dict(
            test_acc_mean   = acc_mean,
            test_acc_std    = acc_std,
            test_acc_min    = float(accs.min()),
            test_acc_max    = float(accs.max()),
            test_loss_mean  = loss_mean,
            test_loss_std   = loss_std,
        ),
    )

    # ── Print final summary ───────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  MULTI-SEED SUMMARY  ({n}/{len(seeds)} successful)")
    print(f"{'='*70}")
    print(f"\n  Configuration:")
    for k, v in summary["config_summary"].items():
        print(f"    {k:<18s} = {v}")
    print(f"\n  Per-seed results:")
    for r in per_seed_results:
        if r["error"] is None:
            print(f"    seed={r['seed']:>5d}  →  Acc {r['test_acc']:6.2f}%   "
                  f"Loss {r['test_loss']:.4f}")
        else:
            print(f"    seed={r['seed']:>5d}  →  FAILED ({r['error']})")
    print(f"\n  Aggregated (sample std, n-1 denominator):")
    print(f"    Test Acc  : {acc_mean:.2f}% ± {acc_std:.2f}%   "
          f"[{accs.min():.2f}%, {accs.max():.2f}%]")
    print(f"    Test Loss : {loss_mean:.4f} ± {loss_std:.4f}")
    print(f"{'='*70}\n")

    # ── Save summary JSON ─────────────────────────────────────
    with open(os.path.join(base_save_dir, "multiseed_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[INFO] Summary saved: {os.path.join(base_save_dir, 'multiseed_summary.json')}")

    return summary


# ──────────────────────────────────────────────────────────────
#  CLI entry-point
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":

    now_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
    print('\033[1;36;10m你好， 陈军！ 现在是 : {} \033[0m'.format(now_time))

    parser = argparse.ArgumentParser( description="ADD Dual-Branch WiFi CSI HAR experiment"  )
    parser.add_argument("--config", type=str, default=None,
                        help="Path to a JSON config file (overrides defaults)")
    parser.add_argument("--data_root", type=str, default='../data/data_csi/data_raw_10/',
                        help="数据根目录。可为单个路径，或逗号分隔的多个路径用于池化训练。"
                             "例：'../data/data_raw_9/,../data/data_raw_10/'")
    parser.add_argument("--test_data_root", type=str, default='../data/data_csi/data_raw_9/',
                        help="可选：跨域测试集的根目录。设置后启用跨域评估模式："
                             "data_root 仅切 train+val，test 全部来自 test_data_root。")
    parser.add_argument("--save_dir",  type=str, default='../results_dualbranch/')
    parser.add_argument("--epochs",    type=int, default=None)
    parser.add_argument("--batch_size",type=int, default=None)
    parser.add_argument("--lr",        type=float, default=None)
    parser.add_argument("--no_uncertainty", action="store_true",
                        help="Disable uncertainty head (CE loss only)")

    # ── 多 seed 控制 ─────────────────────────────────────────
    parser.add_argument("--seeds", type=str, default= '789',                          #手动指定当个seed，使用多个seed时报错，可能跟内存或者pytorch的版本有关，后续待解决
                        help="逗号分隔的 seed 列表，如 '42,123,456,789,2024'。"
                             "若提供，将依次跑这些 seed 并自动聚合 mean/std。")
    parser.add_argument("--num_seeds", type=int, default=None,
                        help="若 --seeds 未提供，使用前 N 个默认 seed "
                             "[42, 123, 456, 789, 2024]。N 可以是 1~5。")

    args = parser.parse_args()

    cfg = DEFAULT_CFG.copy()

    if args.config:
        with open(args.config) as f:
            cfg.update(json.load(f))

    # CLI overrides
    if args.data_root:        cfg["data_root"]      = args.data_root
    if args.test_data_root:   cfg["test_data_root"] = args.test_data_root
    if args.save_dir:         cfg["save_dir"]       = args.save_dir
    if args.epochs:           cfg["epochs"]         = args.epochs
    if args.batch_size:       cfg["batch_size"]     = args.batch_size
    if args.lr:               cfg["lr"]             = args.lr
    if args.no_uncertainty:
        cfg["use_uncertainty"] = False

    # ── Seed 解析 ────────────────────────────────────────────
    DEFAULT_SEEDS = [42, 123, 456, 789, 2024]
    seeds = None
    if args.seeds:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    elif args.num_seeds:
        n = max(1, min(args.num_seeds, len(DEFAULT_SEEDS)))
        seeds = DEFAULT_SEEDS[:n]

    if seeds and len(seeds) > 1:
        # 多 seed 模式：循环调用 main() 并聚合
        run_multi_seed(cfg, seeds)
    else:
        # 单 seed 模式：保持原行为；若指定单 seed 也尊重
        if seeds:
            cfg["seed"] = seeds[0]
        main(cfg)
