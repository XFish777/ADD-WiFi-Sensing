"""
dataset_dual_mimo_v3.py
=======================
单文件双路 CSI 数据集（v3，集成 MORIC delay-Doppler 分解）。

v2 → v3 变更
------------
  ★ Doppler 模块：从"|H| 上做 FFT"（v2）改为 MORIC（v3）：
      1. CSI 相位补偿（Decimeter Ranging 论文 Eq 7-9）
         逐帧逐 link 做沿子载波线性回归，去掉 STO/SFO 引入的线性相位漂移
      2. 沿子载波 IDFT 多径分解（MORIC Eq 26）
         把 CSI 分解到 N 个 resolvable delay bin，每个 bin 是独立的运动观察视角
      3. 全序列 SNR 估计（MORIC Eq 45）
         对每个 (link, delay_bin) 估计 Doppler velocity 时间序列，计算 SNR
         筛选出真正携带运动信息的 (link, delay) 组合作为后续 PSD 聚合的有效 bin
      4. 滑窗内 PSD 聚合
         每个时间窗内对有效 bin 做 PSD 估计，按 SNR 加权聚合为单一 PSD 向量
  ★ 其他模块（Delay / Angle / Branch-1 幅度）完全保持 v2 行为不变

  预实验依据：在 dataset9 上 MORIC + 相位补偿后，doppler 类内相关性从
  0.002 (v2, 无补偿) → 0.768 (v3, MORIC)。

核心设计原则
------------
只读一个 CSV 文件（新格式 57 × 8T），从同一份数据分别推导：
  Branch-1 : 幅度时序特征（LSTM 友好）
  Branch-2 : 完整复数 MIMO 特征（Doppler / Delay / Angle）

Branch-1 幅度维度（b1_mode 参数）
---------------------------------
  'full'    : [T, 228]  所有天线对独立幅度（57×4），信息最完整，推荐
  'mean'    : [T, 57]   四路天线对幅度均值，与旧 52 维最接近，便于论文对比
  'per_tx'  : [T, 114]  在 RX 维度均值，保留 TX 间差异（57×2）

外部查询接口
-----------
  dataset.feature_dim_b1       : Branch-1 特征维度（STFT 后）
  dataset.feature_dim_doppler  : 与 v2 一致 = doppler_nfft（双边谱，未变）
  dataset.feature_dim_delay    : delay_tau
  dataset.feature_dim_angle    : 4（固定）

模型侧无需任何修改
-----------------
  feature_dim_doppler 保持 = doppler_nfft，与 v2 接口完全一致。
  模型从 dataset.feature_dim_doppler 动态读取，无需改 run_dualbranch_v3.py
  的 model 构造参数。

References
----------
  [1] N. Hasanzadeh, S. Valaee, "MORIC: CSI Delay-Doppler Decomposition for
      Robust Wi-Fi-based Human Activity Recognition", arXiv:2506.12997, 2025.
  [2] N. Tadayon et al., "Decimeter Ranging with Channel State Information",
      arXiv:1902.09652, 2019.
"""

from __future__ import annotations

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy import signal
from scipy.signal import stft
from scipy.ndimage import zoom
import pywt

# MORIC delay-Doppler 分解模块（v3 新增）
# 需要 moric_doppler.py 与本文件位于同一目录
from moric_doppler import (
    csi_phase_compensation,
    delay_decomposition,
    estimate_doppler_psd_per_bin,
    compute_doppler_velocity_series,
    hampel_filter,
    compute_snr_db,
)


# ══════════════════════════════════════════════════════════════
#  一、CSV 读取
# ══════════════════════════════════════════════════════════════

def load_csi_mimo(fpath: str, num_subcarriers: int = 57) -> np.ndarray:
    """
    读取新格式 MIMO CSV（57 × 8T），返回复数信道矩阵。

    CSV 列顺序（每帧 8 列，循环 T 次）：
      H_00_re, H_00_im, H_10_re, H_10_im,
      H_01_re, H_01_im, H_11_re, H_11_im

    Returns
    -------
    H : np.ndarray, complex128, shape [T, K, 2, 2]
        H[t, k, tx, rx]
    """
    raw = np.loadtxt(fpath, delimiter=',', skiprows=1)  # [K, 8*T]    # 跳过第一行（列名），直接读数值

    if raw.ndim == 1:
        raise ValueError(f"CSV 文件行数不足: {fpath}")

    if raw.shape[1] > 1:
        raw = raw[:, 1:]  # 去掉第一列（序号列），只保留 CSI 数据列

    K, cols = raw.shape
    if K != num_subcarriers:
        raise ValueError(
            f"期望 {num_subcarriers} 个子载波，实际 {K}: {fpath}"
        )
    if cols % 8 != 0:
        raise ValueError(
            f"列数 {cols} 不是 8 的倍数，CSV 格式不匹配: {fpath}"
        )
    T   = cols // 8
    raw = raw.reshape(K, T, 8)                              # [K, T, 8]
    H   = np.zeros((T, K, 2, 2), dtype=np.complex128)
    H[:, :, 0, 0] = (raw[:, :, 0] + 1j * raw[:, :, 1]).T  # H_{00}
    H[:, :, 1, 0] = (raw[:, :, 2] + 1j * raw[:, :, 3]).T  # H_{10}
    H[:, :, 0, 1] = (raw[:, :, 4] + 1j * raw[:, :, 5]).T  # H_{01}
    H[:, :, 1, 1] = (raw[:, :, 6] + 1j * raw[:, :, 7]).T  # H_{11}
    return H   # [T, K, 2, 2]


# ══════════════════════════════════════════════════════════════
#  二、Branch-1 幅度特征提取
# ══════════════════════════════════════════════════════════════

def extract_amplitude(H: np.ndarray, mode: str = 'full') -> np.ndarray:
    """
    从复数信道矩阵提取幅度时序，用于 Branch-1 LSTM 输入。

    Parameters
    ----------
    H    : [T, K, 2, 2] complex
    mode : 'full' | 'mean' | 'per_tx'

    Returns
    -------
    amp : [T, D] float32
        'full'   → D = K×4 = 228  所有天线对独立幅度
        'mean'   → D = K   = 57   四路均值
        'per_tx' → D = K×2 = 114  在 RX 维度均值
    """
    mag = np.abs(H).astype(np.float32)   # [T, K, 2, 2]
    if mode == 'full':
        return mag.reshape(mag.shape[0], -1)          # [T, K*4]
    elif mode == 'mean':
        return mag.mean(axis=(2, 3))                  # [T, K]
    elif mode == 'per_tx':
        return mag.mean(axis=3).reshape(
            mag.shape[0], -1
        )                                             # [T, K*2]
    elif mode =='one_tx':  # 只保留 TX0 与RX0的幅度
        return mag[:, :, 0, 0]
        # return mag[:, :, 0, :].reshape(mag.shape[0], -1)  # [T, K*2] 只保留 TX0  待确认
    else:
        raise ValueError(f"未知 b1_mode：{mode}，可选 'full'/'mean'/'per_tx'")


def _wavelet_denoise_col(x: np.ndarray,
                         level: int = 4, mode: str = 'soft') -> np.ndarray:
    """对单时间序列做小波软阈值去噪。"""
    coeffs = pywt.wavedec(x, 'db4', level=level)
    sigma  = np.median(np.abs(coeffs[-1])) / 0.6745 + 1e-8
    thr    = sigma * np.sqrt(2 * np.log(max(len(x), 2)))
    coeffs = [pywt.threshold(c, thr, mode=mode) for c in coeffs]
    return pywt.waverec(coeffs, 'db4')[:len(x)]


def wavelet_denoise(amp: np.ndarray,
                    level: int = 3, mode: str = 'soft') -> np.ndarray:
    """对 [T, D] 幅度矩阵逐列（每个子载波-天线对）做小波去噪。"""
    out = amp.copy()
    for col in range(amp.shape[1]):
        out[:, col] = _wavelet_denoise_col(amp[:, col], level, mode)
    return out


def apply_stft(amp: np.ndarray,
               nperseg: int = 2, noverlap: int = 1,
               reduce: bool = True) -> np.ndarray:
    """
    对 [T, D] 幅度矩阵沿时间轴做 STFT。

    Returns
    -------
    out : [T', F_stft] float32
        reduce=True  → F_stft = nperseg//2 + 1（在特征维取均值）
        reduce=False → F_stft = D × (nperseg//2 + 1)
    """
    _, _, Zxx = signal.stft(amp.T, window='hamming', nperseg=nperseg, noverlap=noverlap, axis=-1)
    mag = np.abs(Zxx)   # [D, freq_bins, T']
    if reduce:
        # return mag.mean(axis=0).T.astype(np.float32)         # [T', freq_bins]
        # 明确按频率维度裁剪（注：在 return_onesided=True 情况下要谨慎）
        mag= mag[:, : (mag.shape[1] // 2), :]
    return mag.transpose(2, 0, 1).reshape(
        mag.shape[2], -1
    ).astype(np.float32)                                      # [T', D*freq_bins]


#老版本的STFT，新版本的有点问题，对比测试一下
def _apply_stft(csi: np.ndarray, nperseg: int, noverlap: int,
                reduce: bool = True) -> np.ndarray:
    T, F = csi.shape
    frames = []
    for f in range(F):
        _, _, Zxx = stft(csi[:, f], nperseg=nperseg, noverlap=noverlap)
        Zxx = np.abs(Zxx)
        if reduce:
            Zxx = Zxx[:Zxx.shape[0] // 2, :]
        frames.append(Zxx)
    stft_res   = np.stack(frames, axis=-1)           # [freq, time, K]
    time_steps = stft_res.shape[1]
    stft_res   = stft_res.transpose(1, 0, 2).reshape(time_steps, -1)
    return stft_res.astype(np.float32)


# ══════════════════════════════════════════════════════════════
#  三、Branch-2 ADD 特征提取（完整复数 MIMO）
# ══════════════════════════════════════════════════════════════

# ──────────────────────────────────────────────────────────────
#  3.1  Doppler 模块（v3：MORIC 实现 + v2 legacy 保留）
# ──────────────────────────────────────────────────────────────

def compute_doppler_legacy(H: np.ndarray,
                           win_len: int, hop: int, nfft: int) -> np.ndarray:
    """
    [v2 旧实现，保留作为 ablation baseline] Doppler 功率谱：|H| → rfft 平均。

    问题：在 |H|（去相位）上做 FFT，丢掉了相位演化信息，
    在预实验中类内相关性 ≈ 0.002（与噪声不可分）。

    Returns : [T_add, nfft//2+1] float32
    """
    T, K = H.shape[:2]
    F    = nfft // 2 + 1
    amp  = np.abs(H)
    frames = []
    for s in range(0, T - win_len + 1, hop):
        seg  = amp[s:s + win_len]
        spec = np.abs(np.fft.rfft(seg, n=nfft, axis=0))
        frames.append(spec.mean(axis=(1, 2, 3)).astype(np.float32))
    if not frames:
        frames.append(np.zeros(F, dtype=np.float32))
    return np.stack(frames)


def _csi_to_LS(H: np.ndarray) -> np.ndarray:
    """
    把 [T, K, 2, 2] (复数) 展平成 [T, L, S] 的 (link, subcarrier) 视图，
    L = 2×2 = 4 (h00, h10, h01, h11)，S = K。

    与 dataset_spectral_checks_moric.py 的 [T, L, S] 输入接口对齐，
    让 MORIC 算法能直接复用。
    """
    T, K = H.shape[:2]
    # 顺序与 load_csi_mimo 里写入顺序一致：(tx=0,rx=0), (tx=1,rx=0), (tx=0,rx=1), (tx=1,rx=1)
    L = []
    for tx in range(2):
        for rx in range(2):
            L.append(H[:, :, tx, rx])               # [T, K]
    return np.stack(L, axis=1)                       # [T, 4, K]


def _moric_global_preprocess(H: np.ndarray,
                             fs: float,
                             fc: float,
                             velocity_win: int,
                             velocity_hop: int,
                             snr_threshold_db: float,
                             apply_phase_compensation: bool):
    """
    MORIC 的"全序列只算一次"预处理步骤。返回滑窗 PSD 阶段所需的全部中间量。

    为什么放在滑窗外：
      - phase_compensation 是逐帧逐 link 独立的，
        对全序列做一次 == 每窗内做 (T_add 次)
      - SNR 估计需要"运动 vs 静态"的对比，
        必须在长序列（5 秒整段）上做，短窗内不成立
    这样做能把 MORIC 流水线的开销降到 ~1/T_add。

    Returns
    -------
    h_tau_ls    : [T, L, S] complex     多径分解后的复数信号
    valid_mask  : [L, S]    bool        哪些 (link, delay bin) 携带运动信息
    weights     : [L, S]    float       聚合时的权重（SNR 加权）
    snr_matrix  : [L, S]    float       SNR (dB)，用于诊断
    """
    # [T, K, 2, 2] → [T, L=4, S=K]
    csi_ls = _csi_to_LS(H)

    # Step 1: STO/SFO 相位补偿
    if apply_phase_compensation:
        csi_clean = csi_phase_compensation(csi_ls)
    else:
        csi_clean = csi_ls

    # Step 2: 沿子载波 IDFT → 多径分解
    h_tau_ls = delay_decomposition(csi_clean)        # [T, L, S]

    # Step 3: 全序列 SNR 估计（每个 (l, i) 一个值）
    T, L, S = h_tau_ls.shape
    snrs = np.full((L, S), -np.inf, dtype=np.float32)
    # 自适应窗（避免长度不够时报错）
    v_win = max(8, min(velocity_win, max(8, T // 2)))
    v_hop = max(1, min(velocity_hop, v_win // 2))

    for l in range(L):
        for i in range(S):
            h_time = h_tau_ls[:, l, i]
            v_series = compute_doppler_velocity_series(
                h_time, fs=fs, win=v_win, hop=v_hop, fc=fc
            )
            v_series = hampel_filter(v_series, window_size=5, n_sigmas=3.0)
            snrs[l, i] = compute_snr_db(v_series, static_frac=0.1)

    # 构造 valid_mask + 权重
    valid_mask = snrs > snr_threshold_db
    if not valid_mask.any():
        # 退化：保留 SNR 最高的 10% bin，避免空输出
        flat = snrs.flatten()
        topk = max(1, int(0.1 * L * S))
        idx = np.argpartition(flat, -topk)[-topk:]
        valid_mask = np.zeros_like(snrs, dtype=bool)
        for j in idx:
            valid_mask[j // S, j % S] = True
        # 退化时用均匀权
        weights = valid_mask.astype(np.float32)
    else:
        # 线性 SNR 权重（扣阈值后取正）
        weights = np.where(valid_mask, np.maximum(snrs - snr_threshold_db, 0.0), 0.0).astype(np.float32)
        if weights.sum() < 1e-12:
            weights = valid_mask.astype(np.float32)

    return h_tau_ls, valid_mask, weights, snrs


def compute_doppler(H: np.ndarray,
                    win_len: int, hop: int, nfft: int,
                    fs: float = 100.0, fc: float = 2.4e9,
                    snr_threshold_db: float = 2.0,
                    velocity_win: int = 64, velocity_hop: int = 8,
                    apply_phase_compensation: bool = True,
                    _preproc: tuple | None = None) -> np.ndarray:
    """
    MORIC Doppler 功率谱（v3 默认实现）。

    流程：
      ┌──────────────────────────────────────────────────────────┐
      │ [全序列一次] _moric_global_preprocess                     │
      │   1. CSI 相位补偿（Decimeter Ranging Eq 7-9）             │
      │   2. 沿子载波 IDFT → h(s; τ_i)                            │
      │   3. 全序列 SNR 估计 → valid_mask + weights              │
      └──────────────────────────────────────────────────────────┘
      ┌──────────────────────────────────────────────────────────┐
      │ [滑窗] 对每个窗做：                                       │
      │   4. 对每个 valid bin 的 h_tau 短段估 PSD（双边谱 nfft）  │
      │   5. SNR 加权聚合                                         │
      │   6. 双边谱折叠为单边谱（与 v2 接口一致：nfft//2+1）      │
      └──────────────────────────────────────────────────────────┘

    Parameters
    ----------
    H : np.ndarray, complex, shape [T, K, 2, 2]
        与 v2 完全相同的输入接口
    win_len, hop : int
        与 v2 完全相同的滑窗参数（建议 win_len=32, hop=8 @ fs=100Hz）
    nfft : int
        v2 的 doppler_nfft，输出单边谱维度 = nfft//2+1（与 v2 一致）
    fs : float, default 100 Hz
        CSI 采样率
    fc : float, default 2.4e9 (Wi-Fi 2.4 GHz)
        载波频率，仅用于 velocity 估计中的 SNR 计算（不影响最终 PSD shape）
    snr_threshold_db : float, default 2.0
        SNR 门限：低于此值的 (link, delay bin) 不参与 PSD 聚合
    velocity_win, velocity_hop : int
        用于全序列 SNR 估计的短时窗
    apply_phase_compensation : bool, default True
        是否做 STO/SFO 相位补偿。预实验显示关闭后类内相关性退化 30 倍。
        Ablation 用：传 False 即可对照评估补偿的实际增益。
    _preproc : tuple, optional
        ( h_tau_ls, valid_mask, weights, snr_matrix )
        若已外部预算（_preprocess_one 里调用一次），传入避免重复计算

    Returns
    -------
    doppler : [T_add, nfft//2+1] float32
        与 v2 形状完全一致（feature_dim_doppler 不变）
    """
    T = H.shape[0]
    F_one_sided = nfft // 2 + 1
    # MORIC 内部用 nfft 长度的双边谱，最后折叠为单边谱
    nfft_two = max(nfft, 2 * (F_one_sided - 1))

    # ── 全序列预处理（一次）───────────────────────────────
    if _preproc is None:
        h_tau_ls, valid_mask, weights, _snr = _moric_global_preprocess(
            H, fs=fs, fc=fc,
            velocity_win=velocity_win, velocity_hop=velocity_hop,
            snr_threshold_db=snr_threshold_db,
            apply_phase_compensation=apply_phase_compensation,
        )
    else:
        h_tau_ls, valid_mask, weights, _snr = _preproc

    w_sum = float(weights.sum()) + 1e-12

    # 预先收集 valid bin 索引，避免内层 if
    valid_idx = np.argwhere(valid_mask)                  # [N_valid, 2]
    valid_w = np.array([weights[l, i] for l, i in valid_idx], dtype=np.float32)

    # ── 滑窗内 PSD 聚合 ────────────────────────────────────
    frames = []
    for s in range(0, T - win_len + 1, hop):
        psd_agg = np.zeros(nfft_two, dtype=np.float32)
        for k, (l, i) in enumerate(valid_idx):
            h_seg = h_tau_ls[s:s + win_len, l, i]
            # 返回双边谱 [nfft_two]（已 fftshift，0 居中）
            _, psd = estimate_doppler_psd_per_bin(h_seg, fs=fs, n_fft=nfft_two)
            psd_agg += valid_w[k] * psd.astype(np.float32)
        psd_agg /= w_sum

        # 双边谱 → 单边功率：把正负 Doppler 频率（同 |f|）相加
        # fftshift 后 index 0 = 最负频率，index nfft_two//2 = 0 Hz
        # 单边索引 j ↔ 双边索引 nfft_two//2 ± j
        center = nfft_two // 2
        psd_one = np.zeros(F_one_sided, dtype=np.float32)
        psd_one[0] = psd_agg[center]                                # DC
        for j in range(1, F_one_sided):
            pos = psd_agg[center + j] if center + j < nfft_two else 0.0
            neg = psd_agg[center - j] if center - j >= 0 else 0.0
            psd_one[j] = pos + neg

        # 峰值归一化（与 v2 输出尺度对齐）
        peak = psd_one.max()
        if peak > 1e-12:
            psd_one = psd_one / peak
        frames.append(psd_one)

    if not frames:
        frames.append(np.zeros(F_one_sided, dtype=np.float32))
    return np.stack(frames)                              # [T_add, nfft//2+1]


def compute_delay(H: np.ndarray,
                  win_len: int, hop: int, tau_max: int) -> np.ndarray:
    """
    功率时延谱（Power Delay Profile）。

    每个滑动窗口：对完整复数 H 的子载波轴做 IFFT，取前 tau_max tap 的功率。
    保留相位信息，时延估计物理准确。

    Returns : [T_add, tau_max] float32
    """
    T      = H.shape[0]
    frames = []
    for s in range(0, T - win_len + 1, hop):
        seg   = H[s:s + win_len]                            # [w, K, 2, 2]
        h_tau = np.fft.ifft(seg, axis=1)                    # [w, K, 2, 2]
        pdp   = (np.abs(h_tau[:, :tau_max]) ** 2
                 ).mean(axis=(0, 2, 3)).astype(np.float32)
        frames.append(pdp)
    if not frames:
        frames.append(np.zeros(tau_max, dtype=np.float32))
    return np.stack(frames)   # [T_add, tau_max]


def compute_angle(H: np.ndarray,
                  win_len: int, hop: int) -> np.ndarray:
    """
    真实 2×2 空间协方差矩阵特征（固定 4 维）。

    每个滑动窗口：
      R = (1/wK) Σ_{t,k}  H[t,k]^H · H[t,k]   （2×2 Hermitian）
    特征：[λ₁_norm, λ₂_norm, effective_rank, log_condition]

    物理含义：
      λ₁_norm, λ₂_norm  → 空间能量分布（是否集中在主路径）
      effective_rank     → 散射丰富度（bend≈2，lie_down≈1）
      log_condition      → 空间相关性强弱

    Returns : [T_add, 4] float32
    """
    T, K = H.shape[:2]
    frames = []
    for s in range(0, T - win_len + 1, hop):
        seg = H[s:s + win_len]                              # [w, K, 2, 2]
        # 向量化：R_{ij} = Σ_{t,k} H[t,k,i,:]^* · H[t,k,j,:]
        R   = np.einsum('tkai,tkaj->ij',
                        seg.conj(), seg) / (seg.shape[0] * K + 1e-12)
        eigvals = np.linalg.eigvalsh(R)
        eigvals = np.maximum(np.sort(eigvals)[::-1], 1e-12)
        total   = eigvals.sum() + 1e-12
        p       = eigvals / total
        eff_r   = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
        log_c   = float(np.log1p(eigvals[0] / (eigvals[-1] + 1e-12)))
        frames.append(np.array([p[0], p[1], eff_r, log_c], dtype=np.float32))
    if not frames:
        frames.append(np.zeros(4, dtype=np.float32))
    return np.stack(frames)   # [T_add, 4]


# ══════════════════════════════════════════════════════════════
#  四、时间对齐
# ══════════════════════════════════════════════════════════════

def interpolate_to(x: np.ndarray, target_len: int) -> np.ndarray:
    """将 [T, F] 插值到 [target_len, F]（双线性，order=1）。"""
    if x.shape[0] == target_len:
        return x.astype(np.float32)
    return zoom(x, (target_len / x.shape[0], 1), order=1).astype(np.float32)


# ══════════════════════════════════════════════════════════════
#  五、Dataset 类
# ══════════════════════════════════════════════════════════════

class CSIDataset_MIMO_v3(Dataset):
    """
    单文件双路 MIMO CSI 数据集（v3：Doppler 模块升级为 MORIC）。

    只读一个新格式 CSV（57 × 8T），从同一份数据推导：
      x_b1      : Branch-1 幅度时序特征（LSTM 友好）
      x_doppler : MORIC Doppler 功率谱（含相位补偿 + delay 分解 + SNR 筛选）
      x_delay   : 功率时延谱
      x_angle   : 空间协方差特征（4 维固定）

    v2 → v3 兼容性
    --------------
    所有外部接口（构造参数、feature_dim_*、__getitem__ 返回）与 v2 完全一致；
    新增 4 个 MORIC 配置参数都有合理默认值。
    run_dualbranch_v3.py 只需把 `CSIDataset_MIMO_v2` 改名 `CSIDataset_MIMO_v3` 即可。

    Parameters
    ----------
    files          : CSV 文件列表（由 collect_files + split_dataset 生成）
    class_to_idx   : 类别名 → 整数标签映射
    num_subcarriers: 子载波数（默认 57）
    b1_mode        : Branch-1 幅度提取模式 'full' | 'mean' | 'per_tx' | 'one_tx'

    MORIC 配置（v3 新增，有默认值）
    -------------------------------
    moric_apply_phase_compensation : bool, default True
        是否做 STO/SFO 相位补偿。**最关键的开关** — 预实验在 dataset9 上验证：
        关闭 → doppler 类内相关性 0.002（不可用）
        开启 → doppler 类内相关性 0.768
    moric_fs : float, default 100.0
        CSI 采样率（Hz）。AX210 + PicoScenes 默认 100Hz
    moric_fc : float, default 2.4e9
        载波频率，仅用于 velocity 估计中的 SNR 计算
    moric_snr_threshold_db : float, default 2.0
        SNR 门限：低于此值的 (link, delay bin) 不参与 PSD 聚合

    公开属性（构建模型时使用，与 v2 完全一致）
    ----------------------------------------
    feature_dim_b1       : Branch-1 STFT 后的特征维度
    feature_dim_doppler  : doppler_nfft // 2 + 1（与 v2 一致：单边谱）
    feature_dim_delay    : delay_tau
    feature_dim_angle    : 4（固定）
    """

    ANGLE_DIM = 4

    def __init__(
        self,
        files:           list,
        class_to_idx:    dict,
        num_subcarriers: int   = 57,
        b1_mode:         str   = 'full',      # 'full' | 'mean' | 'per_tx'
        # Branch-1 预处理
        use_wavelet:     bool  = True,
        wavelet_level:   int   = 4,
        wavelet_thresh_mode: str = 'soft',
        use_stft:        bool  = True,
        stft_reduce:     bool  = True,
        nperseg:         int   = 2,
        noverlap:        int   = 1,
        # Branch-2 ADD
        add_win_len:     int   = 8,
        add_hop:         int   = 2,
        doppler_nfft:    int   = 32,
        delay_tau:       int   = 26,
        # 时间对齐
        max_time_len:    int   = 500,
        min_time_len:    int   = 200,
        # 其它
        augment:         bool  = False,
        cache:           bool  = True,
        # ── MORIC 配置（v3 新增） ──────────────────────────
        moric_apply_phase_compensation: bool  = True,
        moric_fs:                       float = 100.0,
        moric_fc:                       float = 2.4e9,
        moric_snr_threshold_db:         float = 2.0,
        moric_velocity_win:             int   = 32,
        moric_velocity_hop:             int   = 8,
    ):
        self.files           = files
        self.class_to_idx    = class_to_idx
        self.num_subcarriers = num_subcarriers
        self.b1_mode         = b1_mode
        self.target_T        = (max_time_len + min_time_len) // 2
        self.augment         = augment
        self.cache           = cache

        # Branch-1
        self.use_wavelet         = use_wavelet
        self.wavelet_level       = wavelet_level
        self.wavelet_thresh_mode = wavelet_thresh_mode
        self.use_stft            = use_stft
        self.stft_reduce         = stft_reduce
        self.nperseg             = nperseg
        self.noverlap            = noverlap

        # Branch-2
        self.add_win_len  = add_win_len
        self.add_hop      = add_hop
        self.doppler_nfft = doppler_nfft
        self.delay_tau    = delay_tau

        # MORIC（v3 新增）
        self.moric_apply_phase_compensation = moric_apply_phase_compensation
        self.moric_fs                       = moric_fs
        self.moric_fc                       = moric_fc
        self.moric_snr_threshold_db         = moric_snr_threshold_db
        self.moric_velocity_win             = moric_velocity_win
        self.moric_velocity_hop             = moric_velocity_hop

        # 公开特征维度（与 v2 完全一致）
        self.feature_dim_b1      = None          # 预处理后填充
        self.feature_dim_doppler = doppler_nfft // 2 + 1
        self.feature_dim_delay   = delay_tau
        self.feature_dim_angle   = self.ANGLE_DIM

        # MORIC 诊断统计（跨样本聚合，预处理后填充，供论文表格引用）
        self._moric_snr_stats:  list = []
        self._moric_valid_stats: list = []

        self._cache: dict = {}
        if self.cache:
            self._preprocess_all()

    # ----------------------------------------------------------
    def _preprocess_one(self, fpath: str):
        """
        单文件完整双路预处理流水线。

        一次读取 → H [T, K, 2, 2]
        ├── Branch-1: |H| → 幅度模式提取 → 小波去噪 → 归一化 → STFT → 插值
        └── Branch-2: H   → Doppler / Delay / Angle → 插值
        """
        # ── 读取复数信道矩阵（一次，两路共用）────────────────
        # fpath='../data/data_csi/data_raw_3/walk/user_5_sample_42_walk_A.csv'  # 调试用，正式使用时注释掉
        H = load_csi_mimo(fpath, self.num_subcarriers)   # [T, K, 2, 2]

        # ── Branch-1：幅度时序 ───────────────────────────────
        amp = extract_amplitude(H, self.b1_mode)          # [T, D]
        if self.use_wavelet:
            amp = wavelet_denoise(amp, self.wavelet_level,
                                  self.wavelet_thresh_mode)
        amp = (amp - amp.mean()) / (amp.std() + 1e-8)    # 逐样本归一化

        b1 = apply_stft(amp, self.nperseg, self.noverlap,    # 老版本的STFT, 旧版本对比测试
                        self.stft_reduce) if self.use_stft else amp.astype(np.float32)
        b1 = interpolate_to(b1, self.target_T)            # [T, F_stft]

        # ── Branch-2：完整复数 MIMO ──────────────────────────
        # 对信道矩阵做整体归一化（保留各天线对相对幅度关系）
        H_norm = H / (np.abs(H).mean() + 1e-8)

        # MORIC 全序列预处理（一次性算 phase compensation + delay decomposition + SNR）
        # 把结果传给 compute_doppler 的 _preproc 参数，避免它内部再算一遍
        _moric_preproc = _moric_global_preprocess(
            H_norm,
            fs=self.moric_fs,
            fc=self.moric_fc,
            velocity_win=self.moric_velocity_win,
            velocity_hop=self.moric_velocity_hop,
            snr_threshold_db=self.moric_snr_threshold_db,
            apply_phase_compensation=self.moric_apply_phase_compensation,
        )
        # 收集诊断统计
        _, _, _, snr_mat = _moric_preproc
        finite_snrs = snr_mat[np.isfinite(snr_mat)]
        if finite_snrs.size:
            self._moric_snr_stats.append(float(finite_snrs.mean()))
        valid_mask = _moric_preproc[1]
        self._moric_valid_stats.append(float(valid_mask.sum()) / valid_mask.size)

        doppler = interpolate_to(
            compute_doppler(
                H_norm, self.add_win_len, self.add_hop, self.doppler_nfft,
                fs=self.moric_fs, fc=self.moric_fc,
                snr_threshold_db=self.moric_snr_threshold_db,
                velocity_win=self.moric_velocity_win,
                velocity_hop=self.moric_velocity_hop,
                apply_phase_compensation=self.moric_apply_phase_compensation,
                _preproc=_moric_preproc,
            ),
            self.target_T
        )
        delay = interpolate_to(
            compute_delay(H_norm, self.add_win_len,
                          self.add_hop, self.delay_tau),
            self.target_T
        )
        angle = interpolate_to(
            compute_angle(H_norm, self.add_win_len, self.add_hop),
            self.target_T
        )

        return b1, doppler, delay, angle

    def _preprocess_all(self):
        """预处理全部文件并缓存至内存。"""
        b1_mode_desc = {
            'full': '228（57×4，全天线对）',
            'mean': '57（四路均值）',
            'per_tx': '114（57×2，TX分离）',
            'one_tx': '52（只保留 TX0 与RX0的幅度）',
        }.get(self.b1_mode, self.b1_mode)
        print(
            f"[INFO] 预处理 {len(self.files)} 个文件 "
            f"（Branch-1 模式: {self.b1_mode} → {b1_mode_desc}）…"
        )
        skipped = 0
        for f in self.files:
            try:
                self._cache[f] = self._preprocess_one(f)
            except Exception as e:
                print(f"[WARN] 跳过 {os.path.basename(f)}: {e}")
                skipped += 1
        if self._cache:
            self.feature_dim_b1 = next(iter(self._cache.values()))[0].shape[-1]
        print(
            f"[INFO] 缓存完成（跳过 {skipped} 个）。\n"
            f"       B1={self.feature_dim_b1}  "
            f"Doppler={self.feature_dim_doppler}  "
            f"Delay={self.feature_dim_delay}  "
            f"Angle={self.feature_dim_angle}"
        )
        # MORIC 诊断（论文表格可直接引用）
        if self._moric_snr_stats and self._moric_valid_stats:
            snr_arr   = np.asarray(self._moric_snr_stats)
            valid_arr = np.asarray(self._moric_valid_stats)
            comp_str = "ON" if self.moric_apply_phase_compensation else "OFF"
            print(
                f"[MORIC] 相位补偿={comp_str}, "
                f"SNR 门限={self.moric_snr_threshold_db} dB | "
                f"mean SNR (跨样本) = {snr_arr.mean():.2f} ± {snr_arr.std():.2f} dB | "
                f"valid bin 比例 (跨样本) = {valid_arr.mean()*100:.1f}% ± "
                f"{valid_arr.std()*100:.1f}%"
            )

    # ----------------------------------------------------------
    def _get_label(self, path: str) -> int:
        parts = os.path.normpath(path).split(os.sep)
        for p in reversed(parts):
            if p in self.class_to_idx:
                return self.class_to_idx[p]
        raise ValueError(f"无法从路径确定标签: {path}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx: int):
        fpath = self.files[idx]
        label = self._get_label(fpath)

        if self.cache and fpath in self._cache:
            b1, doppler, delay, angle = self._cache[fpath]
        else:
            b1, doppler, delay, angle = self._preprocess_one(fpath)
            if self.feature_dim_b1 is None:
                self.feature_dim_b1 = b1.shape[-1]

        if self.augment:
            b1 = b1 + np.random.randn(*b1.shape).astype(np.float32) * 0.01

        return (
            torch.from_numpy(b1).float(),
            torch.from_numpy(doppler).float(),
            torch.from_numpy(delay).float(),
            torch.from_numpy(angle).float(),
            torch.tensor(label, dtype=torch.long),
        )
