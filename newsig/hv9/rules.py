"""hv9 口径的频段/采样率规则（来自 data/family_specs.json）。

《数据生成要求》把"频段 fc 与采样率 fs"列为族定义的组成部分：每个族的
fc 落在规格给定时频段内、fs 不低于规格下限。这里把规格编码成可校验的规则，
用于：
  1. 一致性校验（判定结果是否与规格自洽，不自洽时拒绝为证据不足）；
  2. 可行候选集约束（观测到的 fc/fs 只可能属于哪些族 → 对模型概率做支持集裁剪，
     例如 fc=30 MHz 时 Link 4A 不可能出现、fc=2.4 GHz 时窄带 Link 11 不可能出现）。
"""
from __future__ import annotations

import json
from pathlib import Path

from ..taxonomy import HV9_ALL_CLASSES, HV9_FAMILY_ZH

SPEC_PATH = Path(__file__).resolve().parents[1] / "data" / "family_specs.json"

FC_TOL_FRAC = 0.02   # 频段容差：区间宽度的 2%
FS_TOL_FRAC = 0.02   # 采样率容差：下限的 98%

# 同波形、只能靠"频段/工作方式先验"区分的族对（preferred, deferred）：
#   * Link4A 与 Link22 在高带 225–400 MHz、fs≥200 kHz、20–30 kHz 窄带、1200–2400 Bd 上的
#     数据生成参数完全相同（《数据生成要求》family_specs.json），仅靠 IQ 无法区分；
#     Link4A 只出现在高带，因此当两类同时可行时，按"高带窄带数据链"先验归并为 Link4A。
#     评测中把高带 Link22 真值记作"同波形不可分辨"样本（见 metrics.type_acc_identifiable）。
TYPE_PRIOR_PAIRS: tuple[tuple[str, str], ...] = (("link4a", "link22"),)

_SPEC: dict | None = None


def _spec() -> dict:
    global _SPEC
    if _SPEC is None:
        d = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        _SPEC = d.get("families") or {}
    return _SPEC


def fc_ranges(family: str) -> list[tuple[float, float]] | None:
    """族的 fc 频段列表；None 表示任意频段（普通噪声/单音）。"""
    d = _spec().get(family) or {}
    fc = d.get("fc_hz")
    if fc is None or (isinstance(fc, str) and fc.strip().lower() in ("any", "*", "")):
        return None
    if isinstance(fc, (int, float)):
        return [(float(fc), float(fc))]
    if (isinstance(fc, (list, tuple)) and len(fc) == 2
            and all(isinstance(v, (int, float)) for v in fc)):
        return [(float(fc[0]), float(fc[1]))]
    out: list[tuple[float, float]] = []
    for r in fc:  # [[lo, hi], ...] 或 [lo, hi]
        if isinstance(r, (list, tuple)) and len(r) == 2:
            out.append((float(r[0]), float(r[1])))
    return out or None


def fs_min(family: str) -> float:
    d = _spec().get(family) or {}
    return float(d.get("fs_hz_min") or 0.0)


def _tol(lo: float, hi: float) -> float:
    return max(FC_TOL_FRAC * (hi - lo), 0.001 * abs(hi), 0.1e6) if hi > lo else max(0.001 * abs(hi), 0.1e6)


def fc_ok(family: str, fc_hz: float | None) -> bool:
    """fc 是否落在族的规格频段（含容差）；fc 未知时返回 True（不做否定判断）。"""
    if fc_hz is None:
        return True
    rs = fc_ranges(family)
    if rs is None:
        return True
    for lo, hi in rs:
        tol = _tol(lo, hi)
        if lo - tol <= fc_hz <= hi + tol:
            return True
    return False


def fs_ok(family: str, fs_hz: float | None) -> bool:
    if fs_hz is None:
        return True
    m = fs_min(family)
    return float(fs_hz) >= m * (1.0 - FS_TOL_FRAC)


def feasible(fc_hz: float | None, fs_hz: float | None,
             classes=HV9_ALL_CLASSES) -> list[str]:
    """在给定 (fc, fs) 下规格允许的候选族（按 classes 顺序）。"""
    return [c for c in classes if fc_ok(c, fc_hz) and fs_ok(c, fs_hz)]


def check(family: str, fc_hz: float | None, fs_hz: float | None) -> tuple[bool, list[str]]:
    """一致性校验：返回 (是否通过, 不通过原因列表)。"""
    bad: list[str] = []
    if not fc_ok(family, fc_hz):
        rs = fc_ranges(family) or []
        rng = " / ".join(f"[{lo/1e6:.1f}, {hi/1e6:.1f}] MHz" for lo, hi in rs)
        bad.append(f"fc={fc_hz/1e6:.1f} MHz 不在 {family} 规格频段 {rng}")
    if not fs_ok(family, fs_hz):
        bad.append(f"fs={fs_hz/1e6:.2f} MHz 低于 {family} 规格下限 {fs_min(family)/1e6:.2f} MHz")
    return (not bad), bad


def band_text(family: str) -> str:
    """族频段/采样率的展示文本（用于说明与报告）。"""
    rs = fc_ranges(family)
    if rs is None:
        fc = "任意频段"
    else:
        fc = " / ".join(f"[{lo/1e6:g}, {hi/1e6:g}] MHz" for lo, hi in rs)
    return f"{fc}；fs ≥ {fs_min(family)/1e6:g} MHz"


def family_zh(family: str) -> str:
    return HV9_FAMILY_ZH.get(family, family)


def resolve_type(pred: str, feasible_classes: list[str] | None = None) -> tuple[str, str | None]:
    """高带窄带数据链的类型先验归并（Link4A / Link22 同波形）。

    输入模型 argmax 与规格可行候选集；当族对的两个族同时可行（典型：fc 落在高带
    225–400 MHz）且 argmax 属于该族对时，归并到先验优先族（Link4A）。
    返回 (归并后族, 说明或 None)；未触发时原样返回。
    """
    feas = set(feasible_classes or [])
    for preferred, deferred in TYPE_PRIOR_PAIRS:
        if pred in (preferred, deferred) and preferred in feas and deferred in feas:
            if pred == preferred:
                return preferred, None
            return preferred, (
                f"{pred}→{preferred}：高带 {preferred}/{deferred} 同波形，"
                f"按高带窄带数据链先验归并"
            )
    return pred, None


def is_confusable_truth(truth: str, fc_hz: float | None) -> bool:
    """真值是否为"同波形不可分辨"样本（如高带 Link22：与 Link4A 仅靠先验区分）。

    fc 未知时返回 False（无法判断是否为高带，按可分辨样本计）。
    """
    if fc_hz is None:
        return False
    for preferred, deferred in TYPE_PRIOR_PAIRS:
        if truth == deferred and fc_ok(preferred, fc_hz) and fc_ok(deferred, fc_hz):
            return True
    return False
