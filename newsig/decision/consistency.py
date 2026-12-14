"""结构一致性检查与打分（设计 §6）：高价值声明必须有对应的物理结构证据。

* check()      —— v1 兼容的三元组 (ok, fails, evidence)。
* score()      —— 打分式一致性：硬约束失败→0，仅软约束失败→0.5，全部通过→1，
                   并给出 [0,1] 连续 raw 分数（供置信度与 logit 融合）。
* typecheck()  —— 类型交叉校验（设计 §7.5）：族与谱/梳状特征的相容性。
* fuse_probs() —— 一致性 logit 融合：用一致性分数对高价值族后验做重加权。
"""
from __future__ import annotations

import numpy as np

from ..taxonomy import HV_CLASSES

FC_BANDS = {
    "entel_fm": ((156e6, 163e6),),
    "starlink": ((10.7e9, 12.7e9), (17.8e9, 20.2e9)),
}
FC_TOL = {"entel_fm": 1.5e6, "starlink": 60e6}

GUARDS = {
    # Entel 25 kHz FM：占用带宽窄（Carson 12–16 kHz）
    "entel_fm": {"b95_min": 6e3, "b95_max": 17.5e3, "snr_min": 0.5},
    # Starlink 宽带 OFDM：带宽足够宽 + CP 主峰单谐波证据（设计 §6.1 的 8σ 噪声门；
    # 用 sig1 主峰而非多谐波平均 comb_sig：短块/低 SNR 下多谐波平均被稀释，
    # Java-Starlink 1.333 ms 块上 sig1≈25–30 而 comb_sig≈6，见 docs 对比报告）。
    "starlink": {"b95_min": 40e6, "comb_sig1_min": 8.0},
}

# 守卫里可用的梳状统计量映射：守卫键 -> 特征键
COMB_GUARD_KEYS = {
    "comb_sig_min": "comb_sig",
    "comb_sig1_min": "comb_sig1",
    "comb_sig_top3_min": "comb_sig_top3",
}

# 软约束（失败只降为 0.5，不直接否决）
# comb_sig1 主峰证据在短块/极低 SNR 下会被稀释（开发集 8 条 −15/−10 dB Starlink
# 的 p_starlink≥0.98，但 sig1 4.2–7.9σ），因此由硬否决改为软降级：置信度×0.75、
# fusion 中减权；b95/fc 等硬约束保持不变。
SOFT_FAILS = {"snr_low"}
SOFT_FAIL_PREFIXES = ("comb_kflat<", "comb_sig1<")

# 类型交叉校验：给定期望特征的宽松区间（设计 §7.5）
TYPE_RULES = {
    "entel_fm": {"b95_hz": (8e3, 19e3), "snr_est_db": (-4.0, 60.0)},
    "starlink": {"b95_hz": (60e6, 260e6), "comb_sig1": (8.0, 1e9)},
}


def effective_sig1(feats: dict) -> tuple[float, bool]:
    """主峰只有单谐波时，用 k>=2 的多谐波备选候选提供可验证证据。

    默认扫描的全局最优可能是 L 接近 lmax/2 的单谐波伪峰（短驻留 1.333 ms 块
    尤其明显）；若存在 k>=2 且 kflat<=0.35 的备选候选，则取其 sig1 与主峰 sig1
    的较大值作为有效证据。不改变模型输入特征，只影响一致性守卫/类型校验。
    """
    main = float(feats.get("comb_sig1", 0.0))
    alt = float(feats.get("comb_sig1_alt", 0.0))
    k_main = float(feats.get("comb_k", 0.0))
    k_alt = float(feats.get("comb_k_alt", 0.0))
    kflat_alt = float(feats.get("comb_kflat_alt", 1.0))
    if k_main < 2 and k_alt >= 2 and kflat_alt <= 0.35:
        return max(main, alt), True
    return main, False


def check(family: str, feats: dict, fc_hz: float | None = None) -> tuple[bool, list[str], dict]:
    fails: list[str] = []
    ev: dict = {}
    g = GUARDS.get(family, {})
    b95 = float(feats.get("b95_hz", 0.0))
    if "b95_min" in g:
        ev["b95_hz"] = round(b95, 1)
        if b95 < g["b95_min"]:
            fails.append(f"b95<{g['b95_min']:.0f}")
    if "b95_max" in g and b95 > g["b95_max"]:
        fails.append(f"b95>{g['b95_max']:.0f}")
    if "snr_min" in g:
        snr = float(feats.get("snr_est_db", 0.0))
        ev["snr_est_db"] = round(snr, 2)
        if snr < g["snr_min"]:
            fails.append("snr_low")
    for gkey, fkey in COMB_GUARD_KEYS.items():
        if gkey in g:
            if fkey == "comb_sig1":
                cs, used_alt = effective_sig1(feats)
                if used_alt:
                    ev["comb_sig1_source"] = "alt"
            else:
                cs = float(feats.get(fkey, 0.0))
            ev[fkey] = round(cs, 2)
            if cs < g[gkey]:
                fails.append(f"{fkey}<{g[gkey]}")
    if "comb_kflat_min" in g:
        kf = float(feats.get("comb_kflat", 0.0))
        ev["comb_kflat"] = round(kf, 3)
        if kf < g["comb_kflat_min"]:
            fails.append(f"comb_kflat<{g['comb_kflat_min']}")
    if fc_hz is not None and family in FC_BANDS:
        fc = float(fc_hz)
        tol = FC_TOL.get(family, 0.0)
        ok = any((lo - tol) <= fc <= (hi + tol) for lo, hi in FC_BANDS[family])
        ev["fc_in_band"] = ok
        if not ok:
            fails.append("fc_out_of_band")
    return (len(fails) == 0), fails, ev


def _soft(fail: str) -> bool:
    return fail in SOFT_FAILS or fail.startswith(SOFT_FAIL_PREFIXES)


def score(family: str, feats: dict, fc_hz: float | None = None) -> dict:
    """打分式一致性：level ∈ {0, 0.5, 1} 与连续 raw 分数。"""
    ok, fails, ev = check(family, feats, fc_hz)
    hard = [f for f in fails if not _soft(f)]
    soft = [f for f in fails if _soft(f)]
    if hard:
        level = 0.0
    elif soft:
        level = 0.5
    else:
        level = 1.0

    ev["consistency_level"] = level
    ev["consistency_fails"] = fails
    # 连续 raw：按维度语义给 [0,1] 分量并加权
    comps: list[tuple[str, float, float]] = []
    g = GUARDS.get(family, {})
    b95 = float(feats.get("b95_hz", 0.0))
    if fc_hz is not None and family in FC_BANDS:
        inb = 1.0 if any((lo - FC_TOL.get(family, 0.0)) <= float(fc_hz) <= (hi + FC_TOL.get(family, 0.0))
                         for lo, hi in FC_BANDS[family]) else 0.0
        comps.append(("fc", 0.30, inb))
    if "b95_min" in g:
        lo, hi = g["b95_min"], g.get("b95_max", g["b95_min"] * 2)
        if b95 < lo:
            v = max(0.0, 1.0 - (lo - b95) / max(lo * 0.5, 1e-9))
        elif b95 > hi:
            v = max(0.0, 1.0 - (b95 - hi) / max(hi * 0.25, 1e-9))
        else:
            v = 1.0
        comps.append(("b95", 0.30, v))
    for gkey, fkey in COMB_GUARD_KEYS.items():
        if gkey in g:
            cs = effective_sig1(feats)[0] if fkey == "comb_sig1" else float(feats.get(fkey, 0.0))
            comps.append(("comb", 0.30, float(np.clip(cs / g[gkey], 0.0, 1.0))))
    if "snr_min" in g:
        snr = float(feats.get("snr_est_db", 0.0))
        comps.append(("snr", 0.10, float(np.clip((snr - g["snr_min"] + 1.0) / 3.0, 0.0, 1.0))))
    if comps:
        wsum = sum(w for _, w, _ in comps)
        raw = sum(w * v for _, w, v in comps) / wsum
    else:
        raw = float(level)
    raw = float(np.clip(0.5 * raw + 0.5 * level, 0.0, 1.0))
    ev["consistency_raw"] = round(raw, 4)
    return {"level": level, "raw": raw, "hard_fails": hard, "soft_fails": soft,
            "fails": fails, "ev": ev}


def typecheck(family: str, feats: dict) -> tuple[bool, list[str]]:
    """类型交叉校验：族声明与谱/梳状特征是否相容。"""
    rules = TYPE_RULES.get(family, {})
    bad: list[str] = []
    for key, (lo, hi) in rules.items():
        v = effective_sig1(feats)[0] if key == "comb_sig1" else float(feats.get(key, 0.0))
        if v < lo or v > hi:
            bad.append(f"{key}={v:.4g}∉[{lo:g},{hi:g}]")
    return (len(bad) == 0), bad


def fuse_probs(probs: dict[str, float], feats: dict, fc_hz: float | None = None, *,
               hv_classes=HV_CLASSES, temperature: float = 2.0) -> dict:
    """一致性 logit 融合：已由结构证据对高价值族后验做重加权，返回新概率与证据。"""
    p = np.asarray(list(probs.values()), np.float64)
    classes = list(probs.keys())
    logits = np.log(np.clip(p, 1e-12, 1.0))
    detail = {}
    for ci, c in enumerate(classes):
        if c not in hv_classes:
            continue
        sc = score(c, feats, fc_hz)
        ok_t, bad_t = typecheck(c, feats)
        t_factor = 1.0 if ok_t else 0.5
        factor = 0.5 + 0.5 * sc["level"]
        factor *= t_factor
        # 与决策流程一致：概率空间乘性因子等价于 logit 加 log 因子（再按温度缩放）
        logits[ci] += temperature * float(np.log(max(factor, 0.05)))
        detail[c] = {"consistency": sc["level"], "raw": sc["raw"], "type_ok": ok_t,
                     "type_bad": bad_t, "factor": round(factor, 4)}
    z = logits - logits.max()
    q = np.exp(z)
    q = q / q.sum()
    out = {c: float(v) for c, v in zip(classes, q)}
    return {"probs": out, "detail": detail}
