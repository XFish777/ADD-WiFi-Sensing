"""
moric_doppler.py
================
MORIC (Multipath Order and Repetition Invariant Classification) 的 Doppler
特征提取核心模块（仅算法部分，不含分类模型）。

主要功能：
  1. csi_phase_compensation        — 基于 Decimeter Ranging 的 STO/SFO 线性相位补偿
  2. delay_decomposition           — 沿子载波 IDFT，分解为多径 delay bin
  3. estimate_doppler_psd_per_bin  — 单 delay bin 的 Doppler 功率谱估计
  4. compute_doppler_velocity_series — 单 delay bin 的 Doppler velocity 时间序列估计
  5. hampel_filter                 — Hampel 滤波抑制 outlier spikes
  6. compute_snr_db                — MORIC Eq 45 的 SNR 估计
  7. doppler_psd_moric             — 端到端 MORIC Doppler 谱（顶层接口）

设计目标：
  - 算法封装独立，可被预实验脚本和主训练 dataset 共享
  - 顶层接口 doppler_psd_moric 输出 (freqs, psd_db) 与原 autocorr 方法兼容，
    便于直接对比 inter/intra class 距离

References
----------
  [1] N. Hasanzadeh, S. Valaee, "MORIC: CSI Delay-Doppler Decomposition for
      Robust Wi-Fi-based Human Activity Recognition", arXiv:2506.12997, 2025.
  [2] N. Tadayon, M. T. Rahman, S. Han, S. Valaee, W. Yu, "Decimeter Ranging
      with Channel State Information", arXiv:1902.09652, 2019.
"""

import numpy as np


# ══════════════════════════════════════════════════════════════
#  Step 1 — CSI 相位补偿（Decimeter Ranging Eq 7-9）
# ══════════════════════════════════════════════════════════════

def csi_phase_compensation(csi: np.ndarray) -> np.ndarray:
    """
    沿子载波维度做线性回归，去除 STO 和 SFO 引入的线性相位漂移。

    数学模型（per time-step s, per link l）：
        r_s(k) = ε(s) · k + τ(s),      k = 0..K-1
        θ'(k) = θ(k) - ε(s) · k - τ(s)

    其中 ε(s), τ(s) 由最小二乘估计：
        ε = Σ (θ - θ_bar)(k - k_bar) / Σ (k - k_bar)^2
        τ = θ_bar - ε · k_bar

    Parameters
    ----------
    csi : np.ndarray, complex, shape [T, L, S]
        原始 CSI: T 帧 × L 个 MIMO link × S 个子载波

    Returns
    -------
    csi_clean : np.ndarray, complex, shape [T, L, S]
        相位 sanitize 后的 CSI（幅度保留，相位去线性趋势）

    Notes
    -----
    本函数针对**每个时刻每个 link 独立**做拟合（不跨时间），因为 STO/SFO
    在每个包采样上是随机的。跨时间统计请用更深层算法（如 PCA-on-phase）。
    """
    if not np.iscomplexobj(csi):
        raise ValueError("csi 必须是复数 ndarray")
    if csi.ndim != 3:
        raise ValueError(f"期望 csi shape [T, L, S]，实际 {csi.shape}")

    T, L, S = csi.shape
    if S < 2:
        return csi.copy()

    out = np.zeros_like(csi)
    k_idx = np.arange(S, dtype=float)
    k_mean = k_idx.mean()
    k_var = np.sum((k_idx - k_mean) ** 2)  # = (S^3 - S)/12
    if k_var < 1e-12:
        return csi.copy()

    for t in range(T):
        for l in range(L):
            mag = np.abs(csi[t, l, :])
            phase = np.unwrap(np.angle(csi[t, l, :]))
            phase_mean = phase.mean()

            slope = np.sum((phase - phase_mean) * (k_idx - k_mean)) / k_var
            intercept = phase_mean - slope * k_mean

            phase_compensated = phase - slope * k_idx - intercept
            out[t, l, :] = mag * np.exp(1j * phase_compensated)

    return out


# ══════════════════════════════════════════════════════════════
#  Step 2 — 多径延迟分解（MORIC Eq 26）
# ══════════════════════════════════════════════════════════════

def delay_decomposition(csi_clean: np.ndarray) -> np.ndarray:
    """
    沿子载波维度做 IDFT，分解为 N 个 resolvable delay bin：
        h(s; τ_i) = (1/N) Σ_n H_n(s) · exp(j 2π n Δf τ_i),  i = 0..N-1

    每个 delay bin 对应一个虚拟的"传播路径群"，是 MORIC 的核心创新：
    不是把所有路径 squash 成一个 Doppler 估计，而是分离出 N 个独立视角。

    Parameters
    ----------
    csi_clean : np.ndarray, complex, shape [T, L, S]
        已做相位补偿的 CSI（建议先过 csi_phase_compensation）

    Returns
    -------
    h_tau : np.ndarray, complex, shape [T, L, S]
        每个 (t, l, i) 是 link l 上 delay bin i 在时刻 t 的复数信号；
        delay 分辨率 Δτ = 1 / (S · Δf) = 1 / BW
    """
    return np.fft.ifft(csi_clean, axis=-1)


# ══════════════════════════════════════════════════════════════
#  Step 3 — 单 delay bin 的 Doppler 功率谱（MORIC Eq 40）
# ══════════════════════════════════════════════════════════════

def estimate_doppler_psd_per_bin(
    h_time: np.ndarray,
    fs: float = 100.0,
    n_fft: int = 256,
    use_hann: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    估计单个 (link, delay_bin) 的 Doppler 功率谱：
        S(f; τ_i) = |F{ R_h(t; τ_i) }|  (Wiener–Khinchin)

    实现等价形式（更稳定）：直接对去 DC、归一化的复数信号做 FFT，
    取 |H|^2 即 PSD。Hann 窗减少频谱泄漏。

    Parameters
    ----------
    h_time : np.ndarray, complex, shape [T]
        单 (link, delay_bin) 的时间序列
    fs : float
        采样率（Hz），默认 100 Hz（与你 PicoScenes 采集设置一致）
    n_fft : int
        FFT 长度（零填充长度）
    use_hann : bool
        是否加 Hann 窗

    Returns
    -------
    freqs : np.ndarray, shape [n_fft]
        Doppler 频率轴（Hz，已 fftshift，0 居中）
    psd : np.ndarray, shape [n_fft]
        线性 PSD（未归一化）
    """
    T = len(h_time)
    freqs = np.fft.fftshift(np.fft.fftfreq(n_fft, d=1.0 / fs))
    if T < 2:
        return freqs, np.zeros(n_fft, dtype=float)

    h = h_time - h_time.mean()                          # 去 DC（消除静态分量）
    sigma = np.std(np.abs(h)) + 1e-8
    h = h / sigma                                       # 归一化方差（避免主导）

    if use_hann and T >= 4:
        win = np.hanning(T)
        h = h * win

    H = np.fft.fftshift(np.fft.fft(h, n=n_fft))
    psd = np.abs(H) ** 2
    return freqs, psd


# ══════════════════════════════════════════════════════════════
#  Step 4 — Doppler velocity 时间序列估计（MORIC Eq 42）
# ══════════════════════════════════════════════════════════════

def compute_doppler_velocity_series(
    h_time: np.ndarray,
    fs: float = 100.0,
    win: int = 64,
    hop: int = 8,
    fc: float = 2.4e9,
) -> np.ndarray:
    """
    短时窗口跟踪 Doppler velocity：
        v_r(s; τ_i) ≈ λ · arg max_f S(f; τ_i)

    用于 SNR 计算与可视化（MORIC Fig 6 风格）。

    Parameters
    ----------
    h_time : [T] complex
    fs : float, 采样率（Hz）
    win : int, 短时窗长度
    hop : int, 步长
    fc : float, 载波频率（Hz）— 默认 2.4 GHz（与你 AX210 设置一致）

    Returns
    -------
    v_series : [N_windows] float, Doppler velocity（m/s）
    """
    c_light = 2.998e8
    lam = c_light / fc

    T = len(h_time)
    if T < win:
        # 退化为整段做一次估计
        win = max(4, T)
        hop = max(1, win)

    v_series = []
    for start in range(0, T - win + 1, hop):
        seg = h_time[start:start + win]
        seg = seg - seg.mean()
        denom = np.std(np.abs(seg)) + 1e-8
        seg = seg / denom
        seg = seg * np.hanning(len(seg))
        H = np.fft.fftshift(np.fft.fft(seg, n=win))
        psd = np.abs(H) ** 2
        freqs = np.fft.fftshift(np.fft.fftfreq(win, d=1.0 / fs))
        peak_idx = int(np.argmax(psd))
        v_series.append(lam * freqs[peak_idx])

    if not v_series:
        return np.zeros(1, dtype=float)
    return np.asarray(v_series, dtype=float)


# ══════════════════════════════════════════════════════════════
#  Step 5 — Hampel 滤波（去 outlier spike）
# ══════════════════════════════════════════════════════════════

def hampel_filter(x: np.ndarray, window_size: int = 5, n_sigmas: float = 3.0) -> np.ndarray:
    """
    Hampel 滤波器：在每个滑动窗口内计算 median 和 MAD，
    若样本偏离 median > n_sigmas × 1.4826 × MAD 则替换为 median。

    用于抑制 Doppler velocity 时间序列里的 spikes（由相位跳变引起）。

    Parameters
    ----------
    x : [N] float
    window_size : int (建议奇数)
    n_sigmas : float

    Returns
    -------
    out : [N] float
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return x

    out = x.copy()
    k = window_size // 2
    scale = 1.4826  # Gaussian consistency constant
    for i in range(n):
        lo, hi = max(0, i - k), min(n, i + k + 1)
        seg = x[lo:hi]
        med = float(np.median(seg))
        mad = float(np.median(np.abs(seg - med)))
        if mad > 0 and abs(x[i] - med) > n_sigmas * scale * mad:
            out[i] = med
    return out


# ══════════════════════════════════════════════════════════════
#  Step 6 — SNR 估计（MORIC Eq 45）
# ══════════════════════════════════════════════════════════════

def compute_snr_db(v_series: np.ndarray, static_frac: float = 0.1) -> float:
    """
    MORIC Eq 45：
        SNR_dB = 10 · log10 ( Var(v_r, motion) / Var(v_r, static) )

    假定动作发生在序列中段，起末各 static_frac 比例为静态片段。

    Parameters
    ----------
    v_series : [N] float, 某 delay bin 的 Doppler velocity 序列
    static_frac : float, 起末静态段比例（默认 10%）

    Returns
    -------
    snr_db : float （单位 dB）
    """
    n = len(v_series)
    if n < 10:
        return -np.inf

    n_static = max(1, int(static_frac * n))
    static = np.concatenate([v_series[:n_static], v_series[-n_static:]])
    motion = v_series[n_static:n - n_static]
    if motion.size == 0:
        return -np.inf

    var_motion = float(np.var(motion))
    var_static = float(np.var(static)) + 1e-12
    return 10.0 * np.log10(var_motion / var_static + 1e-12)


# ══════════════════════════════════════════════════════════════
#  顶层接口 — 端到端 MORIC Doppler 谱
# ══════════════════════════════════════════════════════════════

def doppler_psd_moric(
    csi: np.ndarray,
    fs: float = 100.0,
    n_fft: int = 256,
    fc: float = 2.4e9,
    snr_threshold_db: float = 2.0,
    velocity_win: int = 64,
    velocity_hop: int = 8,
    aggregation: str = "snr_weighted",
    apply_phase_compensation: bool = True,
    return_per_bin: bool = False,
):
    """
    MORIC 端到端 Doppler 功率谱。

    流程：
      1. （可选）CSI 相位补偿
      2. 沿子载波 IDFT → 多径分解 h(s; τ_i)
      3. 对每个 (link, delay_bin):
           - 估计 Doppler velocity 时间序列（Hampel 滤波）
           - 计算 SNR
           - 估计 Doppler PSD
      4. 筛选 SNR 高于阈值的 bin
      5. 加权聚合为单一 PSD（与原 autocorr 方法接口兼容）

    Parameters
    ----------
    csi : np.ndarray, complex, shape [T, L, S]
        与 load_csi_csv 输出一致
    fs : float, 采样率（Hz）
    n_fft : int, FFT 长度
    fc : float, 载波频率（Hz）；2.4 GHz Wi-Fi 默认
    snr_threshold_db : float, 低于此 SNR 的 bin 被丢弃
    velocity_win, velocity_hop : int, 短时 velocity 估计窗口参数
    aggregation : str, 聚合方式：
        'snr_weighted' → 用 max(SNR - threshold, 0) 作权重（推荐）
        'mean'         → 所有有效 bin 等权重平均
        'max'          → 选 SNR 最高的单个 bin 的 PSD
    apply_phase_compensation : bool, 是否做 STO/SFO 补偿
    return_per_bin : bool, 若 True，同时返回每 bin 的 PSD / velocity 序列

    Returns
    -------
    freqs : [n_fft] float, Doppler 频率轴（Hz）
    psd_db : [n_fft] float, 归一化到峰值 1 的 PSD（dB）
    diagnostics : dict, 包含 SNR 矩阵、有效 bin 数等
    [per_bin_data] : dict, 仅当 return_per_bin=True 返回，含完整中间结果
    """
    if not np.iscomplexobj(csi):
        raise ValueError("csi 必须是复数 ndarray")
    if csi.ndim != 3:
        raise ValueError(f"期望 csi shape [T, L, S]，实际 {csi.shape}")

    T, L, S = csi.shape
    freqs = np.fft.fftshift(np.fft.fftfreq(n_fft, d=1.0 / fs))

    if T < 4:
        return freqs, 10.0 * np.log10(np.full(n_fft, 1e-12)), {
            "snr_matrix_db": np.full((L, S), -np.inf),
            "n_valid_bins": 0,
            "n_total_bins": L * S,
            "valid_ratio": 0.0,
            "mean_snr_db": -np.inf,
            "max_snr_db": -np.inf,
            "aggregation": aggregation,
            "skipped_reason": "T<4",
        }

    # ── Step 1: 相位补偿 ─────────────────────────────────────
    csi_proc = csi_phase_compensation(csi) if apply_phase_compensation else csi.copy()

    # ── Step 2: 多径分解 ─────────────────────────────────────
    h_tau = delay_decomposition(csi_proc)  # [T, L, S]

    # ── Step 3: 逐 bin 估计 PSD 与 SNR ───────────────────────
    snrs = np.full((L, S), -np.inf, dtype=float)
    psd_per_bin = np.zeros((L, S, n_fft), dtype=float)

    # 自适应窗长（避免短信号下窗大于信号长度）
    win = max(8, min(velocity_win, T // 2))
    hop = max(1, min(velocity_hop, win // 2))

    v_series_per_bin = {} if return_per_bin else None

    for l in range(L):
        for i in range(S):
            h_time = h_tau[:, l, i]

            # PSD（整段）
            _, psd = estimate_doppler_psd_per_bin(h_time, fs=fs, n_fft=n_fft)
            psd_per_bin[l, i] = psd

            # Velocity series（用于 SNR）
            v_series = compute_doppler_velocity_series(
                h_time, fs=fs, win=win, hop=hop, fc=fc
            )
            v_series = hampel_filter(v_series, window_size=5, n_sigmas=3.0)
            snrs[l, i] = compute_snr_db(v_series, static_frac=0.1)

            if return_per_bin:
                v_series_per_bin[(l, i)] = v_series

    # ── Step 4: 筛选高 SNR bin ──────────────────────────────
    valid_mask = snrs > snr_threshold_db
    n_valid = int(valid_mask.sum())
    n_total = L * S

    fallback_used = False
    if n_valid == 0:
        # 所有 bin 都不达标 → 退化为选 SNR 最高的 max(1, 10%) 个，避免空输出
        fallback_used = True
        flat = snrs.flatten()
        topk = max(1, int(0.1 * n_total))
        idx = np.argpartition(flat, -topk)[-topk:]
        valid_mask = np.zeros_like(snrs, dtype=bool)
        for j in idx:
            valid_mask[j // S, j % S] = True
        n_valid = int(valid_mask.sum())

    # ── Step 5: 聚合 PSD ────────────────────────────────────
    if aggregation == "snr_weighted":
        # 线性 SNR 权重（先扣阈值），防负权重
        if fallback_used:
            weights = valid_mask.astype(float)
        else:
            w = np.where(valid_mask, np.maximum(snrs - snr_threshold_db, 0.0), 0.0)
            if w.sum() < 1e-12:
                w = valid_mask.astype(float)
            weights = w
        psd_agg = np.tensordot(weights, psd_per_bin, axes=([0, 1], [0, 1]))
        psd_agg /= (weights.sum() + 1e-12)

    elif aggregation == "mean":
        weights = valid_mask.astype(float)
        psd_agg = np.tensordot(weights, psd_per_bin, axes=([0, 1], [0, 1]))
        psd_agg /= (weights.sum() + 1e-12)

    elif aggregation == "max":
        # 选 SNR 最高的单 bin
        masked = np.where(valid_mask, snrs, -np.inf)
        if np.all(masked == -np.inf):
            psd_agg = psd_per_bin.mean(axis=(0, 1))
        else:
            l_best, i_best = np.unravel_index(np.argmax(masked), masked.shape)
            psd_agg = psd_per_bin[l_best, i_best]

    else:
        raise ValueError(f"未知 aggregation: {aggregation}")

    # 归一化 + 转 dB
    psd_norm = psd_agg / (np.max(psd_agg) + 1e-12)
    psd_db = 10.0 * np.log10(psd_norm + 1e-12)

    finite_snrs = snrs[np.isfinite(snrs)]
    diagnostics = {
        "snr_matrix_db": snrs,
        "n_valid_bins": n_valid,
        "n_total_bins": n_total,
        "valid_ratio": float(n_valid) / max(1, n_total),
        "mean_snr_db": float(finite_snrs.mean()) if finite_snrs.size else -np.inf,
        "max_snr_db": float(finite_snrs.max()) if finite_snrs.size else -np.inf,
        "snr_threshold_db": snr_threshold_db,
        "aggregation": aggregation,
        "fallback_used": fallback_used,
        "phase_compensated": apply_phase_compensation,
    }

    if return_per_bin:
        per_bin = {
            "h_tau": h_tau,
            "psd_per_bin": psd_per_bin,
            "v_series_per_bin": v_series_per_bin,
            "valid_mask": valid_mask,
        }
        return freqs, psd_db, diagnostics, per_bin

    return freqs, psd_db, diagnostics
