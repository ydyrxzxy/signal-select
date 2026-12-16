"""谱宏特征：占用带宽（b20/b95/b99）、平坦度、熵、峰均比、占空比、SNR 估计。

所有带宽同时给绝对 Hz 与相对 fs 的比例；绝对 Hz 用于族匹配，比例用于
跨采样率/跨域迁移（v3.1 设计的"尺度无关特征"要求）。
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-18


def welch_psd(x: np.ndarray, fs: float, nperseg: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """复数信号的 Welch 平均周期图（fftshift 后以 0 Hz 为中心）。"""
    n = len(x)
    if n < 16:
        raise ValueError("too short")
    if nperseg is None:
        nper = int(min(32768, max(1024, 2 ** int(np.floor(np.log2(max(256, n // 4)))))))
        nperseg = nper
    nperseg = int(min(nperseg, n))
    hop = max(1, nperseg // 2)
    win = np.hanning(nperseg).astype(np.float64)
    scale = 1.0 / (np.sum(win ** 2) * fs)
    p = np.zeros(nperseg, np.float64)
    cnt = 0
    for i in range(0, n - nperseg + 1, hop):
        seg = x[i:i + nperseg] * win
        X = np.fft.fft(seg)
        p += (X.real ** 2 + X.imag ** 2)
        cnt += 1
    if cnt == 0:
        seg = x[:nperseg] * win
        X = np.fft.fft(seg)
        p += (X.real ** 2 + X.imag ** 2)
        cnt = 1
    p /= cnt
    p *= scale
    f = np.fft.fftshift(np.fft.fftfreq(nperseg, 1.0 / fs))
    p = np.fft.fftshift(p)
    return f, p


def _smooth(p: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return p
    k = np.ones(int(w), np.float64) / float(w)
    return np.convolve(p, k, mode="same")


def _main_band(p: np.ndarray) -> tuple[int, int, float]:
    """在 PSD 上找占用主带：平滑 → 相对峰值 -20 dB 阈值 → 合并间隙 → 最强连续段。

    宽带到满带（信号覆盖整个 fs）时平滑后近似平坦，按满带处理。
    返回 (i0, i1, floor)。
    """
    n = len(p)
    w = int(round(0.006 * n))
    w = max(3, min(201, w | 1))
    sm = _smooth(p, w)
    floor = float(np.percentile(sm, 10))
    if floor <= 0:
        floor = float(np.median(sm)) + 1e-30
    mx = float(sm.max())
    if mx <= 0:
        return 0, n - 1, floor
    mask = sm > mx * 0.01  # -20 dB 相对峰值
    if mask.mean() > 0.9 or not mask.any():
        return 0, n - 1, floor
    idx = np.flatnonzero(mask)
    splits = np.flatnonzero(np.diff(idx) > 1)
    starts = list(np.r_[idx[0], idx[splits + 1]])
    ends = list(np.r_[idx[splits], idx[-1]])
    # 合并间隙：FM 的多条谱线、多音载波之间有空隙，不应被切碎
    gap = max(3, int(round(0.005 * n)))
    ms = [starts[0]]
    me = [ends[0]]
    for a, b in zip(starts[1:], ends[1:]):
        if a - me[-1] <= gap:
            me[-1] = b
        else:
            ms.append(a)
            me.append(b)
    best = int(np.argmax([sm[a:b + 1].sum() for a, b in zip(ms, me)]))
    i0, i1 = int(ms[best]), int(me[best])
    pad = max(1, w // 2)
    return max(0, i0 - pad), min(n - 1, i1 + pad), floor


def _width_from_peak(f: np.ndarray, p: np.ndarray, i0: int, i1: int, frac: float) -> float:
    """以带内峰值点为中心，向两侧累积到 frac 能量对应带宽（返回 Hz）。"""
    band = p[i0:i1 + 1]
    if len(band) < 2:
        return float(abs(f[i1] - f[i0])) if i1 > i0 else 0.0
    k = int(np.argmax(band))
    tot = band.sum()
    target = frac * tot
    left = k
    right = k
    acc = band[k]
    while acc < target and (left > 0 or right < len(band) - 1):
        gl = band[left - 1] if left > 0 else -1.0
        gr = band[right + 1] if right < len(band) - 1 else -1.0
        if gr >= gl:
            right += 1
            acc += band[right]
        else:
            left -= 1
            acc += band[left]
    return float(f[i0 + right] - f[i0 + left])


def spectrum_features(x: np.ndarray, fs: float) -> dict:
    f, p = welch_psd(x, fs)
    return spectrum_features_from_psd(f, p, x, fs)


def spectrum_features_from_psd(f: np.ndarray, p: np.ndarray, x: np.ndarray,
                               fs: float | None = None) -> dict:
    """由已算好的 Welch PSD 计算谱宏特征（供 hv9 复用同一份 PSD，避免重复 FFT）。"""
    if fs is None:
        df = float(abs(f[1] - f[0])) if len(f) > 1 else 1.0
        fs = float((f[-1] - f[0]) + df) if len(f) > 1 else 1.0
    total = float(p.sum())
    i0, i1, floor = _main_band(p)
    band = p[i0:i1 + 1]
    nb = len(band)
    bw_band = float(f[i1] - f[i0]) if i1 > i0 else float(abs(f[1] - f[0]))

    noise_pow = max(floor * nb, _EPS)
    sig_pow = max(band.sum() - noise_pow, _EPS)
    # SNR 代理：带内均值 / 带内 30% 分位（窄带低 SNR 时约 3–10 dB，宽带时高）
    p30 = float(np.percentile(band, 30))
    snr_db = 10.0 * np.log10(max(float(band.mean()), _EPS) / max(p30, _EPS))

    bw20 = _width_from_peak(f, p, i0, i1, 0.10)
    b95 = _width_from_peak(f, p, i0, i1, 0.95)
    b99 = _width_from_peak(f, p, i0, i1, 0.995)

    b = band / max(band.mean(), _EPS)
    flatness = float(np.exp(np.mean(np.log(b + 1e-12))))
    q = band / max(band.sum(), _EPS)
    ent = float(-(q * np.log(q + 1e-18)).sum() / np.log(max(nb, 2)))
    pmr_db = float(10.0 * np.log10(max(band.max(), _EPS) / max(band.mean(), _EPS)))

    thr = floor * 6.0
    pk = 0
    if nb > 4:
        for i in range(i0 + 1, i1):
            if p[i] > thr and p[i] >= p[i - 1] and p[i] > p[i + 1]:
                pk += 1

    e = np.abs(x) ** 2
    em = float(e.mean()) or 1.0
    duty = float(np.mean(e > 2.0 * em))
    env_cv = float(np.std(e) / em)
    kurt = float(np.mean((e / em) ** 2))

    return dict(
        b20_hz=bw20, b95_hz=b95, b99_hz=b99, bw_band_hz=bw_band,
        b20_frac=bw20 / fs, b95_frac=b95 / fs, b99_frac=b99 / fs,
        bw_band_frac=bw_band / fs,
        flatness=flatness, entropy=ent, pmr_db=pmr_db, n_peaks=float(pk),
        snr_est_db=float(snr_db), duty=duty, env_cv=env_cv, env_kurt=kurt,
        floor_db=float(10.0 * np.log10(floor + 1e-30)),
        total_pow_db=float(10.0 * np.log10(total + 1e-30)),
    )
