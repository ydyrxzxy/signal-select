"""Mondrian（按类）分裂共形预测。

非一致性分数 s = 1 - p_true；对每类用校准集内的 (1-alpha) 顺序统计量得到 q_hat。
测试时 c 进入预测集当且仅当 1 - p(c) <= q_hat(c)。在类内可交换假设下
P(真实类 ∈ 预测集) >= 1 - alpha。
"""
from __future__ import annotations

import numpy as np


def fit_mondrian(probs: np.ndarray, y: np.ndarray, classes: list[str], alpha: float) -> dict[str, float]:
    probs = np.asarray(probs, np.float64)
    y = np.asarray(y).astype(str)
    idx = {c: i for i, c in enumerate(classes)}
    q: dict[str, float] = {}
    for c in classes:
        mask = y == c
        nc = int(mask.sum())
        if nc == 0 or c not in idx:
            q[c] = 1.0
            continue
        s = 1.0 - probs[mask, idx[c]]
        k = int(np.ceil((nc + 1) * (1.0 - alpha)))
        if k > nc:
            q[c] = 1.0  # 样本不足 → 保守不排除
            continue
        q[c] = float(np.sort(s)[k - 1])
    return q


def prediction_set(probs: dict[str, float], q_hat: dict[str, float], classes: list[str],
                   q_floor: float = 0.0, q_multiplier: float = 1.0) -> list[str]:
    """按类保形预测集。q_floor 为漂移保底（设计 §11.4 的简化占位）：
    合成→实测分布漂移时 q_hat 可能极小导致预测集恒空，用 max(q_hat, q_floor) 兜底。

    q_multiplier 为在线 ACI 的放宽系数（>=1，来自 gamma）：阈值 = max(q_hat * mult, q_floor)，
    上限收敛到 1.0（此时全部类别都进入预测集，不再排除）。
    """
    mult = max(1.0, float(q_multiplier))
    return [c for c in classes
            if (1.0 - float(probs.get(c, 0.0)))
            <= max(min(1.0, float(q_hat.get(c, 1.0)) * mult), q_floor) + 1e-12]


# ---------------------------------------------------------------- 分层 Mondrian（设计 §7.1）
SNR_EDGES = (-1e9, -12.5, -7.5, -2.5, 1e9)
SNR_LABELS = ("s0", "s1", "s2", "s3")
DUR_EDGES = (0.0, 0.04, 0.1, 1e9)
DUR_LABELS = ("d0", "d1", "d2")


def snr_bin(snr_db: float) -> str:
    idx = int(np.searchsorted(SNR_EDGES, float(snr_db), side="right") - 1)
    return SNR_LABELS[max(0, min(idx, len(SNR_LABELS) - 1))]


def stratum_key(snr_db: float, dur_s: float) -> str:
    """按驻留与 SNR 分层的键（设计 §7.1）：如 's1|d0'（SNR [-12.5,-7.5), 驻留 <40ms）。"""
    s = snr_bin(snr_db)
    d = DUR_LABELS[int(np.searchsorted(DUR_EDGES, float(dur_s), side="right") - 1)] if float(dur_s) > 0 else DUR_LABELS[0]
    return f"{s}|{d}"


def fit_mondrian_stratified(probs: np.ndarray, y: np.ndarray, classes: list[str], alpha: float,
                            strata: list[str], *, min_n: int = 20) -> dict:
    """分层 Mondrian：每层每类单独标定 q_hat；样本不足的层回退到全局 q_hat。

    返回 {"global": {c: q}, "strata": {stratum: {c: q}}}。
    """
    probs = np.asarray(probs, np.float64)
    y = np.asarray(y).astype(str)
    strata = np.asarray(strata).astype(str)
    global_q = fit_mondrian(probs, y, classes, alpha)
    out: dict = {"global": global_q, "strata": {}}
    for st in sorted(set(strata.tolist())):
        mask = strata == st
        if int(mask.sum()) < max(min_n, 2):
            continue
        q = fit_mondrian(probs[mask], y[mask], classes, alpha)
        # 缺失类回退全局
        for c in classes:
            if c not in q:
                q[c] = global_q.get(c, 1.0)
        out["strata"][st] = q
    return out


def prediction_set_stratified(probs: dict[str, float], q_table: dict, classes: list[str],
                              stratum: str | None = None, q_floor: float = 0.0,
                              q_multiplier: float = 1.0) -> list[str]:
    """按层取 q_hat。q_table 支持两种形态：
      - 完整表 {"global": {c: q}, "strata": {stratum: {c: q}}}；
      - 仅分层表 {stratum: {c: q}}（历史 policy_v2.json 的写法，回退缺省为空表）。
    取不到层/类的 q 时回退 1.0（保守：不排除该类），避免把表当成 {类: q} 误读成全部入集。
    """
    q_hat = None
    if isinstance(q_table, dict):
        if "strata" in q_table or "global" in q_table:
            if stratum is not None:
                q_hat = (q_table.get("strata") or {}).get(stratum)
            if q_hat is None:
                q_hat = q_table.get("global")
        elif stratum is not None:
            q_hat = q_table.get(stratum)
    if not isinstance(q_hat, dict):
        q_hat = {}
    return prediction_set(probs, q_hat, classes, q_floor, q_multiplier=q_multiplier)
