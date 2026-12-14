"""Learn-then-Test（LTT，设计 §7.2）：固定序列检验，控制 FWER ≤ delta。

给定二值损失序列（1=违反约束），对 H0: 真实风险 > alpha 计算有效 p 值
（Hoeffding-Bentkus，取二项/指数界的较小者），在按预定顺序排列的候选阈值上
逐个检验，遇到第一个不能拒绝的候选即停止；此前最后一个通过检验的阈值
满足 R(阈值) ≤ alpha，且该保证不依赖多阈值之间的联合界（固定序列控制 FWER）。
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def risk_pvalue(losses, alpha: float) -> float:
    """Hoeffding-Bentkus p 值：H0 = 真实风险 > alpha。losses: 0/1 数组。"""
    l = np.asarray(losses, np.float64).reshape(-1)
    n = len(l)
    if n == 0:
        return 1.0
    k = float(l.sum())
    r = k / n
    if r >= alpha:
        return 1.0
    if r <= 0.0:
        kl = -float(np.log1p(-alpha))
    else:
        kl = r * float(np.log(r / alpha)) + (1.0 - r) * float(np.log((1.0 - r) / (1.0 - alpha)))
    p_hoeff = float(np.exp(-n * max(kl, 0.0)))
    p_hb = float(min(1.0, np.e * stats.binom.cdf(int(k), n, alpha)))
    return float(min(1.0, p_hoeff, p_hb))


def ltt_fixed_sequence(pvalues: list[float], delta: float) -> int:
    """固定序列检验：返回最后一个通过（p<=delta）的候选下标；第一个失败即停止。"""
    best = -1
    for i, p in enumerate(pvalues):
        if p <= delta:
            best = i
        else:
            break
    return best


def ltt_unknown_threshold(known_maxp, *, alpha: float = 0.05, delta: float = 0.05,
                          n_grid: int = 40) -> float:
    """用 LTT 选取未知信号拒绝阈值 t（以 max_prob 为分数）：

    H(t): P_known(max_prob < t) > alpha，即对已知样本的误拒率超过 alpha。
    候选 t 按升序排列（风险递增），固定序列检验；返回最后一个满足风险 ≤ alpha 的 t。
    """
    km = np.asarray(known_maxp, np.float64).reshape(-1)
    if len(km) == 0:
        return 0.0
    qs = np.quantile(km, np.linspace(0.0, 0.5, max(2, n_grid)))
    cands = np.unique(np.concatenate([[0.0], qs]))
    pvals = []
    for t in cands:
        losses = (km < t).astype(np.float64)
        pvals.append(risk_pvalue(losses, alpha))
    idx = ltt_fixed_sequence(pvals, delta)
    if idx < 0:
        return 0.0
    return float(cands[idx])


def ltt_strata_certify(rows_by_stratum: dict, *, alpha: float, delta: float,
                       min_n: int = 30) -> dict:
    """对若干分层（每层给 {stratum: (correct_flags, n)}）做可行性认证。

    返回 {stratum: {"feasible": bool, "pvalue": float, "risk": float}}；
    每层风险 = 1 - 命中率，要求风险 ≤ alpha（FWER ≤ delta）。层样本不足或风险
    超过 alpha 判不可行（设计 §7.3）。
    """
    out = {}
    for key, val in rows_by_stratum.items():
        if isinstance(val, dict):
            flags = np.asarray(val.get("correct", []), np.float64)
        else:
            flags = np.asarray(val, np.float64)
        n = len(flags)
        if n < min_n:
            out[key] = {"feasible": False, "pvalue": 1.0, "risk": None, "n": n, "note": "样本不足"}
            continue
        losses = 1.0 - flags
        p = risk_pvalue(losses, alpha)
        out[key] = {"feasible": bool(p <= delta), "pvalue": float(p),
                    "risk": float(losses.mean()), "n": n}
    return out
