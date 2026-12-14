"""1D CP lag 剖面（设计 §5.1 双路表征的 lag 路输入）。

取归一化谱自相关 |AC| 在 u = L/fs ∈ [0.5 µs, 70 µs] 的 log 等距网格上的取值，
做稳健 z 化并截断。与采样率无关，可与 2D 谱图表征互补（2D 看宏观结构，1D 看 CP 梳）。
"""
from __future__ import annotations

import numpy as np

from . import comb as comb_mod

U_MIN_S = 0.5e-6
U_MAX_S = 70.0e-6
_EPS = 1e-12


def _seg_len(fs: float, n: int) -> int:
    want = int(round(2.0 * U_MAX_S * fs))
    want = int(np.clip(want, 256, 65536))
    seg = 1 << int(np.ceil(np.log2(max(2, want))))
    if n // 2 < seg:
        seg = 1 << int(np.floor(np.log2(max(256, n // 2))))
    return int(np.clip(seg, 256, 65536))


def lag_profile(iq: np.ndarray, fs: float, bins: int = 64) -> np.ndarray:
    x = np.asarray(iq, dtype=np.complex128).reshape(-1)
    if len(x) < 256:
        return np.zeros(int(bins), np.float32)
    seg = _seg_len(fs, len(x))
    c = comb_mod._ac(x, seg) if hasattr(comb_mod, "_ac") else None
    if c is None:
        return np.zeros(int(bins), np.float32)
    us = np.geomspace(U_MIN_S, U_MAX_S, int(bins))
    lags = us * float(fs)
    lags = np.clip(lags, 0, len(c) - 1)
    idx = np.arange(len(c))
    vals = np.interp(lags, idx, np.abs(c))
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    z = (vals - med) / (1.4826 * mad + _EPS)
    z = np.clip(z, -2.0, 30.0) / 10.0
    return z.astype(np.float32)
