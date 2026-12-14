"""训练增广（设计 §9）：频移、子带 dropout、多径回波、IQ 失衡、幅度抖动、时间循环移位。

用随机开关/概率控制，均不改变标签与物理带宽量级（频移仅小范围，避免改变频段判定）。
"""
from __future__ import annotations

import numpy as np

TWO_PI = 2.0 * np.pi


def _shift(x: np.ndarray, fs: float, f_hz: float) -> np.ndarray:
    if abs(f_hz) < 1e-9:
        return x
    n = len(x)
    return x * np.exp(1j * TWO_PI * f_hz * np.arange(n) / fs)


def _subband_dropout(x: np.ndarray, fs: float, rng: np.random.Generator, max_frac: float) -> np.ndarray:
    n = len(x)
    if n < 64:
        return x
    frac = float(rng.uniform(0.02, max_frac))
    f0 = float(rng.uniform(-0.5, 0.5 - frac)) * fs
    f1 = f0 + frac * fs
    X = np.fft.fft(x)
    f = np.fft.fftfreq(n, 1.0 / fs)
    X[(f >= f0) & (f <= f1)] = 0.0
    return np.fft.ifft(X)


def _echo(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(x)
    if n < 32:
        return x
    d = int(rng.integers(1, max(2, min(n // 8, 512))))
    a = float(rng.uniform(0.1, 0.4))
    y = x.copy()
    y[d:] += a * x[:-d]
    return y


def _iq_imbalance(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    g = 10 ** (rng.uniform(-0.5, 0.5) / 20.0)
    phi = np.deg2rad(rng.uniform(-4, 4))
    i, q = x.real, x.imag * g
    re = i * np.cos(phi) - q * np.sin(phi)
    im = i * np.sin(phi) + q * np.cos(phi)
    return re + 1j * im


def augment_iq(iq: np.ndarray, fs_hz: float, rng: np.random.Generator, *,
               p_freq_shift: float = 0.5, max_shift_frac: float = 0.02,
               p_dropout: float = 0.3, dropout_max_frac: float = 0.12,
               p_echo: float = 0.3, p_iq: float = 0.25, p_amp: float = 0.5) -> np.ndarray:
    x = np.asarray(iq, dtype=np.complex128).reshape(-1).copy()
    fs = float(fs_hz)
    if rng.random() < p_freq_shift:
        x = _shift(x, fs, float(rng.uniform(-max_shift_frac, max_shift_frac)) * fs)
    if rng.random() < p_dropout:
        x = _subband_dropout(x, fs, rng, dropout_max_frac)
    if rng.random() < p_echo:
        x = _echo(x, rng)
    if rng.random() < p_iq:
        x = _iq_imbalance(x, rng)
    if rng.random() < p_amp:
        x = x * float(rng.uniform(0.5, 1.5))
    if rng.random() < 0.3:
        x = np.roll(x, int(rng.integers(0, max(1, len(x)))))
    return x.astype(np.complex128, copy=False)


def augment_record(rec: dict, rng: np.random.Generator) -> dict:
    """对 make_record 的记录做增广，返回新 dict（标签、族、参数不变）。"""
    out = dict(rec)
    out["iq"] = augment_iq(rec["iq"], rec["fs_hz"], rng)
    return out
