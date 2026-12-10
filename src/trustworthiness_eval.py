# -*- coding: utf-8 -*-
"""
trustworthiness_eval.py
=======================
论文 Section 3 "Trustworthy" 实验证据生成模块。

本模块为论文补齐第三个 contribution（trustworthy output）的实验支撑，产出 4 张
期刊级图 + 一组可直接写进 LaTeX 表的标量指标：

  (1) Reliability diagram + ECE        -> 证明 calibration loss 真的让置信度可信
  (2) Risk–Coverage 曲线 + AURC/E-AURC -> selective prediction 标准证据
  (3) Rejection / Accuracy–Coverage 曲线-> "拒识低置信样本后精度提升" 的证据
  (4) 跌倒类安全分析                    -> 高风险类(fall)的 missed-fall / 召回 / 升级率

设计要点
--------
* 纯 numpy / matplotlib / scipy，torch 仅在 collect_predictions() 内按需导入，
  因此本文件在没有 torch 的环境也能 import 和测试。
* 所有"置信度"统一约定为标量 conf，**越大越自信**。本模块支持三种来源，
  对应你模型不同的接线方式（见 UncertaintySource）：
      - 'softmax'  : conf = max softmax 概率（ECE/reliability 标准做法）
      - 'entropy'  : conf = -预测熵
      - 'interval' : conf = -不确定性头输出的区间宽度（quantile head, [0.1,0.9]）
  Reliability/ECE 固定用 softmax 置信度（标准定义），拒识/风险/跌倒分析可换任意一种。
* 图全部输出矢量 PDF（投稿用）+ PNG（预览用），字号/线宽按 Elsevier 单栏排版调好。

与论文的对应关系
----------------
* 图(1) -> 新增 Fig，配 Section 3.x "Prediction Reliability / Calibration"
* 图(2)(3) -> 同一小节，论证 trustworthy 的 selective behavior
* 图(4) -> 直接服务 abstract/intro 反复强调的 fall-detection 高风险场景
* evaluate_trustworthiness() 末尾会打印一段 LaTeX 表 + 写 results.json

作者备注：跨域(dataset9->其它)由你自行补；本模块对"单组预测"评估，
跨域时对每个目标域各调用一次 evaluate_trustworthiness() 即可横向对比。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict, field
from typing import Optional, Sequence, Callable, Dict, Any, Tuple, List

import numpy as np

import matplotlib
matplotlib.use("Agg")          # 无显示环境安全
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# 论文配色 / 字体（与正文风格一致，避免默认 matplotlib 观感）
# ----------------------------------------------------------------------
_C = {
    "accent":  "#1f4e79",      # 主色：深蓝（曲线/柱）
    "accent2": "#c0504d",      # 对照：砖红（gap / oracle）
    "accent3": "#4f8a8b",      # 辅助：青
    "grid":    "#d9d9d9",
    "ref":     "#7f7f7f",      # 参考对角线
}
plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.8,
    "figure.dpi": 130,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,        # 期刊要求可编辑字体（非位图字）
    "ps.fonttype": 42,
})


# ======================================================================
#  1. 基础校准指标：ECE / MCE / Brier / NLL / 温度缩放
# ======================================================================
def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
    scheme: str = "uniform",
) -> Dict[str, Any]:
    """
    计算 ECE / MCE 及画 reliability diagram 所需的逐 bin 统计。

    Args:
        y_true : [N] int 标签
        probs  : [N, C] softmax 概率
        n_bins : 分箱数（15 是 trustworthy ML 文献常用值）
        scheme : 'uniform'（等宽，最常报）或 'adaptive'（等频，附录补充用）

    Returns: dict，含 ece / mce / brier / nll / acc / 以及逐 bin 数组
    """
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=np.float64)
    N = len(y_true)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)

    if scheme == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif scheme == "adaptive":
        # 等频分箱：每箱样本数尽量相等
        order = np.argsort(conf)
        edges = np.interp(
            np.linspace(0, N, n_bins + 1),
            np.arange(N + 1),
            np.concatenate([conf[order], conf[order][-1:]]),
        )
        edges[0], edges[-1] = 0.0, 1.0 + 1e-9
    else:
        raise ValueError(f"unknown scheme: {scheme}")

    bin_acc, bin_conf, bin_cnt, bin_ctr = [], [], [], []
    ece, mce = 0.0, 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(m.sum())
        bin_cnt.append(cnt)
        bin_ctr.append(0.5 * (lo + hi))
        if cnt == 0:
            bin_acc.append(np.nan)
            bin_conf.append(np.nan)
            continue
        a = correct[m].mean()
        c = conf[m].mean()
        bin_acc.append(a)
        bin_conf.append(c)
        gap = abs(a - c)
        ece += (cnt / N) * gap
        mce = max(mce, gap)

    eps = 1e-12
    nll = float(-np.log(probs[np.arange(N), y_true] + eps).mean())
    onehot = np.zeros_like(probs)
    onehot[np.arange(N), y_true] = 1.0
    brier = float(((probs - onehot) ** 2).sum(axis=1).mean())

    return {
        "ece": float(ece),
        "mce": float(mce),
        "nll": nll,
        "brier": brier,
        "accuracy": float(correct.mean()),
        "n_bins": n_bins,
        "scheme": scheme,
        "bin_acc": np.array(bin_acc),
        "bin_conf": np.array(bin_conf),
        "bin_cnt": np.array(bin_cnt),
        "bin_ctr": np.array(bin_ctr),
        "edges": edges,
    }


def temperature_scale_fit(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    """
    在验证集上拟合最优温度 T（最小化 NLL）。论文里报"post-hoc 温度缩放"
    作为校准对照：若你的 calibration loss 已经让模型 well-calibrated，
    则 T 应接近 1 且 ECE 改善很小——这本身就是 trustworthy 的强证据。

    用 scipy 一维有界最小化，纯标量，鲁棒。
    """
    from scipy.optimize import minimize_scalar

    logits_val = np.asarray(logits_val, dtype=np.float64)
    y_val = np.asarray(y_val).astype(int)
    N = len(y_val)
    idx = (np.arange(N), y_val)

    def nll(T: float) -> float:
        T = max(T, 1e-3)
        p = _softmax(logits_val / T)
        return float(-np.log(p[idx] + 1e-12).mean())

    res = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
    return float(res.x)


def apply_temperature(logits: np.ndarray, T: float) -> np.ndarray:
    return _softmax(np.asarray(logits, dtype=np.float64) / max(T, 1e-3))


def plot_reliability_diagram(
    cal: Dict[str, Any],
    out_path: str,
    title: str = "Reliability Diagram",
    cal_after: Optional[Dict[str, Any]] = None,
    label_before: str = "Proposed",
    label_after: str = "After temp. scaling",
) -> str:
    """
    画 reliability diagram（gap 柱 + 对角参考线 + ECE/Acc 注释）。
    若给 cal_after，则叠加温度缩放后的曲线做对照。
    """
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ax.plot([0, 1], [0, 1], "--", color=_C["ref"], lw=1.0, label="Perfect calibration")

    ctr = cal["bin_ctr"]
    acc = cal["bin_acc"]
    valid = ~np.isnan(acc)
    w = (cal["edges"][1] - cal["edges"][0]) * 0.92

    # gap 柱：理想是 acc==conf，柱高显示偏差
    ax.bar(ctr[valid], acc[valid], width=w, color=_C["accent"],
           edgecolor="white", linewidth=0.4, alpha=0.85, label=label_before, zorder=3)
    # 用红色透明柱标出 conf>acc 的过自信区域
    conf = cal["bin_conf"]
    over = valid & (conf > acc)
    ax.bar(ctr[over], (conf - acc)[over], width=w, bottom=acc[over],
           color=_C["accent2"], alpha=0.30, edgecolor=_C["accent2"],
           linewidth=0.4, hatch="//", label="Overconfidence gap", zorder=2)

    if cal_after is not None:
        ax.plot(cal_after["bin_ctr"], cal_after["bin_acc"], "-o",
                color=_C["accent3"], ms=3, lw=1.2, label=label_after, zorder=4)

    txt = (f"ECE  = {cal['ece']*100:.2f}%\n"
           f"MCE  = {cal['mce']*100:.2f}%\n"
           f"NLL  = {cal['nll']:.3f}\n"
           f"Acc  = {cal['accuracy']*100:.2f}%")
    if cal_after is not None:
        txt += f"\nECE* = {cal_after['ece']*100:.2f}%"
    ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left",
            fontsize=7.5, family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", fc="white",
                      ec=_C["grid"], alpha=0.9))

    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.grid(True, color=_C["grid"], lw=0.5, alpha=0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
              ncol=2, framealpha=0.9, fontsize=7.2,
              columnspacing=1.0, handletextpad=0.5)
    return _save(fig, out_path)


# ======================================================================
#  2. Risk–Coverage / Rejection（selective prediction 标准证据）
# ======================================================================
def risk_coverage(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    conf: np.ndarray,
) -> Dict[str, Any]:
    """
    按置信度从高到低保留样本，计算 selective risk vs coverage。

    返回 AURC（越低越好）与 E-AURC（= AURC - oracle 排序下界，越低越好），
    这两个是 selective prediction 文献（Geifman & El-Yaniv）的标准报值。
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    conf = np.asarray(conf, dtype=np.float64)
    N = len(y_true)

    err = (y_pred != y_true).astype(np.float64)
    order = np.argsort(-conf, kind="mergesort")        # 自信→不自信，稳定排序
    err_sorted = err[order]

    cum_err = np.cumsum(err_sorted)
    k = np.arange(1, N + 1)
    coverage = k / N
    sel_risk = cum_err / k                              # 保留前 k 个的错误率
    aurc = float(sel_risk.mean())

    # oracle：把所有正确样本排前面（最优可达 risk-coverage 下界）
    err_oracle = np.sort(err)                            # 0...0,1...1
    sel_risk_opt = np.cumsum(err_oracle) / k
    aurc_opt = float(sel_risk_opt.mean())
    eaurc = aurc - aurc_opt

    sel_acc = 1.0 - sel_risk
    return {
        "coverage": coverage,
        "selective_risk": sel_risk,
        "selective_acc": sel_acc,
        "aurc": aurc,
        "aurc_optimal": aurc_opt,
        "eaurc": eaurc,
        "full_acc": float(1.0 - err.mean()),
    }


def _at_coverage(rc: Dict[str, Any], cov: float) -> Tuple[float, float]:
    """返回指定 coverage 处的 (selective_acc, selective_risk)。"""
    i = int(np.clip(round(cov * len(rc["coverage"])) - 1, 0, len(rc["coverage"]) - 1))
    return float(rc["selective_acc"][i]), float(rc["selective_risk"][i])


def plot_risk_coverage(rc: Dict[str, Any], out_path: str,
                        title: str = "Risk–Coverage") -> str:
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    cov = rc["coverage"]
    N = len(cov)

    # oracle 下界（所有正确样本排前面）：可达 risk-coverage 的理论最优
    err = (1.0 - rc["selective_acc"][-1])                 # 全集错误率
    n_err = int(round(err * N))
    err_opt = np.concatenate([np.zeros(N - n_err), np.ones(n_err)])
    sel_risk_opt = np.cumsum(err_opt) / np.arange(1, N + 1)

    ax.plot(cov, rc["selective_risk"] * 100, "-", color=_C["accent"],
            lw=1.8, label=f"Proposed (AURC={rc['aurc']*100:.2f})")
    ax.plot(cov, sel_risk_opt * 100, "--", color=_C["accent2"], lw=1.2,
            label=f"Oracle (AURC={rc['aurc_optimal']*100:.2f})")
    ax.fill_between(cov, sel_risk_opt * 100, rc["selective_risk"] * 100,
                    color=_C["accent"], alpha=0.10,
                    label=f"E-AURC = {rc['eaurc']*100:.2f}")
    ax.axhline((1 - rc["full_acc"]) * 100, ls=":", color=_C["ref"], lw=1.0,
               label=f"Full-coverage risk ({(1-rc['full_acc'])*100:.2f}%)")
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective risk (%)")
    ax.set_title(title)
    ax.set_xlim(0.05, 1.0)
    ax.grid(True, color=_C["grid"], lw=0.5, alpha=0.6)
    ax.legend(loc="upper left", framealpha=0.9)
    return _save(fig, out_path)


def plot_rejection_curve(rc: Dict[str, Any], out_path: str,
                         title: str = "Accuracy–Coverage (Rejection)") -> str:
    """
    拒识曲线：横轴 coverage（= 1 - 拒识率），纵轴保留集精度。
    曲线随 coverage 下降而单调上升 == 不确定性度量有效（可信）。
    """
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    cov = rc["coverage"]
    ax.plot(cov, rc["selective_acc"] * 100, "-", color=_C["accent"], lw=1.8)
    ax.fill_between(cov, rc["full_acc"] * 100, rc["selective_acc"] * 100,
                    where=rc["selective_acc"] >= rc["full_acc"],
                    color=_C["accent3"], alpha=0.20,
                    label="Gain from rejecting low-conf. samples")
    ax.axhline(rc["full_acc"] * 100, ls=":", color=_C["ref"], lw=1.0,
               label=f"No rejection ({rc['full_acc']*100:.2f}%)")

    # 标注几个关键工作点
    for c in (0.95, 0.90, 0.80):
        a, _ = _at_coverage(rc, c)
        ax.plot(c, a * 100, "o", color=_C["accent2"], ms=4, zorder=5)
        ax.annotate(f"{a*100:.1f}%\n@cov={c:.2f}", (c, a * 100),
                    textcoords="offset points", xytext=(4, -16),
                    fontsize=6.8, color=_C["accent2"])

    ax.set_xlabel("Coverage  (1 − rejection rate)")
    ax.set_ylabel("Accuracy on retained set (%)")
    ax.set_title(title)
    ax.set_xlim(0.5, 1.0)
    ax.grid(True, color=_C["grid"], lw=0.5, alpha=0.6)
    ax.legend(loc="lower left", framealpha=0.9)
    return _save(fig, out_path)


# ======================================================================
#  3. 跌倒类安全分析（高风险场景，直接服务 abstract 的卖点）
# ======================================================================
def fall_safety_analysis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    conf: np.ndarray,
    fall_index: int,
) -> Dict[str, Any]:
    """
    跌倒(fall)是高风险类：silent miss（把 fall 判成别的且未被拒识）代价最大。

    指标（均随 coverage 变化）：
      * fall_recall          : 保留集内 fall 的召回
      * missed_fall_rate     : 在自动决策(保留)样本中漏报的 fall 占全部 fall 的比例
                               —— 安全核心，越快趋 0 越好
      * fall_escalation_rate : 被拒识/升级的 fall 占全部 fall 的比例
                               —— 把不确定的危险样本交人工，越高说明系统越保守可信
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    conf = np.asarray(conf, dtype=np.float64)
    N = len(y_true)

    order = np.argsort(-conf, kind="mergesort")
    yt, yp = y_true[order], y_pred[order]
    is_fall = (yt == fall_index)
    total_fall = int(is_fall.sum())
    if total_fall == 0:
        raise ValueError(f"测试集中没有 fall 类样本 (fall_index={fall_index})，无法做安全分析")

    coverage, recall, missed, escalated = [], [], [], []
    cum_fall = 0
    cum_fall_hit = 0          # 保留集中 fall 被正确判为 fall
    cum_fall_miss = 0         # 保留集中 fall 被判错（silent miss）
    for k in range(1, N + 1):
        if is_fall[k - 1]:
            cum_fall += 1
            if yp[k - 1] == fall_index:
                cum_fall_hit += 1
            else:
                cum_fall_miss += 1
        coverage.append(k / N)
        recall.append(cum_fall_hit / cum_fall if cum_fall else np.nan)
        missed.append(cum_fall_miss / total_fall)
        escalated.append((total_fall - cum_fall) / total_fall)

    coverage = np.array(coverage)
    recall = np.array(recall)
    missed = np.array(missed)
    escalated = np.array(escalated)

    # 关键标量
    full_recall = recall[-1]
    full_missed = missed[-1]
    # missed-fall 首次降到 0 时的 coverage（越高越好，说明代价低）
    zero_idx = np.where(missed <= 1e-9)[0]
    cov_zero_missed = float(coverage[zero_idx[-1]]) if len(zero_idx) else float("nan")

    return {
        "coverage": coverage,
        "fall_recall": recall,
        "missed_fall_rate": missed,
        "fall_escalation_rate": escalated,
        "total_fall": total_fall,
        "full_fall_recall": float(full_recall),
        "full_missed_fall_rate": float(full_missed),
        "coverage_at_zero_missed_fall": cov_zero_missed,
        "fall_index": int(fall_index),
    }


def plot_fall_safety(fs: Dict[str, Any], out_path: str,
                      title: str = "Fall-class Safety vs Coverage") -> str:
    fig, ax = plt.subplots(figsize=(3.8, 3.0))
    cov = fs["coverage"]
    ax.plot(cov, fs["fall_recall"] * 100, "-", color=_C["accent"],
            lw=1.8, label="Fall recall (retained)")
    ax.plot(cov, fs["missed_fall_rate"] * 100, "-", color=_C["accent2"],
            lw=1.8, label="Missed-fall rate (silent)")
    ax.plot(cov, fs["fall_escalation_rate"] * 100, "--", color=_C["accent3"],
            lw=1.5, label="Fall escalation rate")

    if not np.isnan(fs["coverage_at_zero_missed_fall"]):
        cz = fs["coverage_at_zero_missed_fall"]
        ax.axvline(cz, ls=":", color=_C["ref"], lw=1.0)
        ax.annotate(f"missed-fall → 0\n@cov = {cz:.2f}", (cz, 45),
                    textcoords="offset points", xytext=(8, 0),
                    fontsize=7, color=_C["ref"], ha="left")

    ax.set_xlabel("Coverage  (1 − rejection rate)")
    ax.set_ylabel("Percentage (%)")
    ax.set_title(title)
    ax.set_xlim(0.3, 1.0); ax.set_ylim(-2, 108)
    ax.grid(True, color=_C["grid"], lw=0.5, alpha=0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
              ncol=3, framealpha=0.9, fontsize=6.8,
              columnspacing=0.9, handletextpad=0.4)
    return _save(fig, out_path)


# ======================================================================
#  4. 预测收集适配器（连接你的 PyTorch 模型 / dataloader）
# ======================================================================
@dataclass
class UncertaintySource:
    """
    描述如何从模型输出里取置信度/不确定性。
    根据你 v3 模型 uncertainty head 的实际接线，三选一：

      mode='softmax' : 只用分类头 softmax（最稳，ECE 标准用这个）
      mode='entropy' : 用预测熵
      mode='interval': 用 quantile head([0.1,0.9]) 的上下界宽度
                       —— 需要 model 额外返回 (lo, hi) 或区间宽度
    """
    mode: str = "softmax"      # 'softmax' | 'entropy' | 'interval'


def collect_predictions(
    model,
    dataloader,
    device: str = "cpu",
    unc: UncertaintySource = UncertaintySource(),
    forward_adapter: Optional[Callable] = None,
) -> Dict[str, np.ndarray]:
    """
    在测试集上跑一遍模型，收集 logits / 概率 / 标签 / 置信度。

    对模型输出做了容错，支持以下任一返回形式：
      * logits  : Tensor[B,C]
      * (logits,) / [logits]
      * (logits, unc) : unc 为 Tensor[B] 或 Tensor[B,2](lo,hi) 或 Tensor[B,1]
      * dict : 含 'logits'，可选 'lo'/'hi' 或 'interval' 或 'uncertainty'

    若你的 forward 签名特殊，传一个 forward_adapter(model, batch)->(logits, extra)
    自行解包即可，extra 可为 None。

    Returns: dict(y_true[N], logits[N,C], probs[N,C], conf[N], unc_raw[N] 或 None)
    """
    import torch  # 仅在真正跑模型时才需要

    model.eval()
    model.to(device)
    ys, lg, uc = [], [], []

    with torch.no_grad():
        for batch in dataloader:
            if forward_adapter is not None:
                logits, extra = forward_adapter(model, batch)
            else:
                # 约定 batch 形如 (inputs..., label) 或 dict
                if isinstance(batch, dict):
                    label = batch["label"]
                    inputs = {k: v.to(device) for k, v in batch.items()
                              if k != "label"}
                    out = model(**inputs)
                else:
                    *inputs, label = batch
                    inputs = [x.to(device) for x in inputs]
                    out = model(*inputs)
                extra = None
                if isinstance(out, (tuple, list)):
                    logits = out[0]
                    extra = out[1] if len(out) > 1 else None
                elif isinstance(out, dict):
                    logits = out["logits"]
                    if "interval" in out:
                        extra = out["interval"]
                    elif "lo" in out and "hi" in out:
                        extra = torch.stack([out["lo"], out["hi"]], dim=-1)
                    elif "uncertainty" in out:
                        extra = out["uncertainty"]
                else:
                    logits = out

            logits = logits.detach().float().cpu().numpy()
            label = (label.detach().cpu().numpy()
                     if hasattr(label, "detach") else np.asarray(label))
            ys.append(label.reshape(-1))
            lg.append(logits)

            if unc.mode == "interval" and extra is not None:
                e = extra.detach().float().cpu().numpy()
                if e.ndim == 2 and e.shape[1] >= 2:
                    width = e[:, 1] - e[:, 0]          # hi - lo
                elif e.ndim == 2 and e.shape[1] == 1:
                    width = e[:, 0]
                else:
                    width = e.reshape(-1)
                uc.append(width)

    y_true = np.concatenate(ys).astype(int)
    logits = np.concatenate(lg, axis=0).astype(np.float64)
    probs = _softmax(logits)

    if unc.mode == "softmax":
        conf = probs.max(axis=1)
        unc_raw = 1.0 - conf
    elif unc.mode == "entropy":
        ent = -(probs * np.log(probs + 1e-12)).sum(axis=1)
        conf = -ent
        unc_raw = ent
    elif unc.mode == "interval":
        if not uc:
            raise ValueError(
                "unc.mode='interval' 但模型没有返回区间。请让 forward 返回 "
                "(logits, interval[B,2]) 或改用 mode='softmax'/'entropy'。")
        width = np.concatenate(uc).astype(np.float64).reshape(-1)
        conf = -width                                   # 越窄越自信
        unc_raw = width
    else:
        raise ValueError(f"unknown uncertainty mode: {unc.mode}")

    return {"y_true": y_true, "logits": logits, "probs": probs,
            "conf": conf, "unc_raw": unc_raw}


# ======================================================================
#  5. 一键编排：产出 4 张图 + results.json + LaTeX 表
# ======================================================================
def _save(fig, out_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    base, _ = os.path.splitext(out_path)
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".png", dpi=200)
    plt.close(fig)
    return base + ".pdf"


def evaluate_trustworthiness(
    y_true: np.ndarray,
    logits: np.ndarray,
    out_dir: str,
    class_names: Sequence[str],
    fall_class: str = "fall",
    tag: str = "dataset9",
    logits_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    conf_for_selective: Optional[np.ndarray] = None,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """
    主入口。给定测试集 (y_true, logits) 即可产出全部 trustworthy 证据。

    Args:
        y_true   : [N] 测试标签
        logits   : [N,C] 测试 logits（未过 softmax）
        out_dir  : 输出目录
        class_names : 长度 C 的类名（顺序与 logits 列一致）
        fall_class  : 高风险类名（默认 'fall'）
        tag      : 文件名/标题前缀（跨域时用 'dataset3' 等区分）
        logits_val, y_val : 若提供，则额外做温度缩放校准对照
        conf_for_selective: 拒识/风险/跌倒分析用的置信度（默认用 softmax 置信度）。
                            若想用 quantile 区间宽度，把 -width 传进来即可。
    Returns: 指标字典（同时写 out_dir/<tag>_trust_metrics.json）
    """
    y_true = np.asarray(y_true).astype(int)
    logits = np.asarray(logits, dtype=np.float64)
    probs = _softmax(logits)
    pred = probs.argmax(axis=1)
    class_names = list(class_names)
    if fall_class not in class_names:
        raise ValueError(f"fall_class='{fall_class}' 不在 class_names={class_names}")
    fall_idx = class_names.index(fall_class)
    os.makedirs(out_dir, exist_ok=True)

    # ---- (1) ECE / reliability ----
    cal = expected_calibration_error(y_true, probs, n_bins=n_bins, scheme="adaptive")  #初始为uniform
    cal_after = None
    T = None
    if logits_val is not None and y_val is not None:
        T = temperature_scale_fit(logits_val, y_val)
        probs_T = apply_temperature(logits, T)
        cal_after = expected_calibration_error(y_true, probs_T,
                                               n_bins=n_bins, scheme="adaptive")                   #初始为uniform
    f1 = plot_reliability_diagram(
        cal, os.path.join(out_dir, f"{tag}_reliability.pdf"),
        title=f"Reliability Diagram ({tag})", cal_after=cal_after,
        label_after=(f"After temp. (T={T:.2f})" if T else "After temp."))

    # ---- selective 置信度 ----
    conf = (np.asarray(conf_for_selective, dtype=np.float64)
            if conf_for_selective is not None else probs.max(axis=1))

    # ---- (2) risk-coverage ----
    rc = risk_coverage(y_true, pred, conf)
    f2 = plot_risk_coverage(rc, os.path.join(out_dir, f"{tag}_risk_coverage.pdf"),
                            title=f"Risk–Coverage ({tag})")

    # ---- (3) rejection / accuracy-coverage ----
    f3 = plot_rejection_curve(rc, os.path.join(out_dir, f"{tag}_rejection.pdf"),
                              title=f"Accuracy–Coverage ({tag})")

    # ---- (4) fall safety ----
    fs = fall_safety_analysis(y_true, pred, conf, fall_idx)
    f4 = plot_fall_safety(fs, os.path.join(out_dir, f"{tag}_fall_safety.pdf"),
                          title=f"Fall-class Safety ({tag})")

    acc95, risk95 = _at_coverage(rc, 0.95)
    acc90, risk90 = _at_coverage(rc, 0.90)

    metrics = {
        "tag": tag,
        "n_test": int(len(y_true)),
        "accuracy": cal["accuracy"],
        "ece": cal["ece"],
        "mce": cal["mce"],
        "nll": cal["nll"],
        "brier": cal["brier"],
        "temperature": T,
        "ece_after_temp": cal_after["ece"] if cal_after else None,
        "aurc": rc["aurc"],
        "eaurc": rc["eaurc"],
        "acc@cov0.95": acc95,
        "acc@cov0.90": acc90,
        "fall_recall_full": fs["full_fall_recall"],
        "missed_fall_rate_full": fs["full_missed_fall_rate"],
        "coverage_at_zero_missed_fall": fs["coverage_at_zero_missed_fall"],
        "figures": {"reliability": f1, "risk_coverage": f2,
                    "rejection": f3, "fall_safety": f4},
    }
    with open(os.path.join(out_dir, f"{tag}_trust_metrics.json"), "w") as fp:
        json.dump(metrics, fp, indent=2, ensure_ascii=False)

    # ---- LaTeX 行（可直接贴进论文 trustworthy 表）----
    latex = (
        f"% --- paste into Table (Trustworthiness), one row per domain ---\n"
        f"{tag} & {cal['accuracy']*100:.2f} & {cal['ece']*100:.2f} & "
        f"{cal['nll']:.3f} & {rc['aurc']*100:.2f} & {rc['eaurc']*100:.2f} & "
        f"{acc90*100:.2f} & {fs['full_fall_recall']*100:.2f} & "
        f"{fs['full_missed_fall_rate']*100:.2f} \\\\\n"
        f"% cols: Domain & Acc & ECE(%) & NLL & AURC(x100) & E-AURC(x100) & "
        f"Acc@cov0.90 & FallRecall & MissedFall(%)\n")
    print(latex)
    with open(os.path.join(out_dir, f"{tag}_latex_row.txt"), "w") as fp:
        fp.write(latex)

    return metrics


# ======================================================================
#  6. 合成数据自测（直接 `python trustworthiness_eval.py` 验证）
# ======================================================================
def _demo():
    """
    造一个"有意被设成轻度过自信"的 7 类问题，跑全流程，验证 4 张图与指标。
    真实使用时：用 collect_predictions() 拿到 logits/y_true，再调
    evaluate_trustworthiness()。
    """
    rng = np.random.default_rng(0)
    classes = ["walk", "run", "sitdown", "standup", "fall", "lie_down", "bend"]
    C = len(classes)
    N = 1400
    y = rng.integers(0, C, size=N)

    # 构造 logits：~96% 精度，且故意让置信度偏高(过自信) -> reliability 有 gap
    logits = rng.normal(0, 1.0, size=(N, C))
    for i in range(N):
        logits[i, y[i]] += 3.4                      # 正确类强信号
        if rng.random() < 0.045:                    # ~4.5% 翻成别的类
            j = rng.integers(0, C)
            logits[i, j] += 4.0
    logits *= 1.6                                   # 放大 -> 过自信

    # 验证集（用于温度缩放）
    Nv = 600
    yv = rng.integers(0, C, size=Nv)
    lv = rng.normal(0, 1.0, size=(Nv, C))
    for i in range(Nv):
        lv[i, yv[i]] += 3.4
        if rng.random() < 0.05:
            lv[i, rng.integers(0, C)] += 4.0
    lv *= 1.6

    out = "../results/trust_eval_demo"
    m = evaluate_trustworthiness(
        y_true=y, logits=logits, out_dir=out,
        class_names=classes, fall_class="fall", tag="dataset9_demo",
        logits_val=lv, y_val=yv,
    )
    print("=" * 64)
    print("DEMO metrics:")
    for k, v in m.items():
        if k != "figures":
            print(f"  {k:32s} = {v}")
    print("figures ->")
    for k, v in m["figures"].items():
        print(f"  {k:14s} {v}")
    print("=" * 64)


if __name__ == "__main__":
    _demo()
