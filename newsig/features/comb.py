"""梳状 CP 检测器（v3.1 §5.2 的实现，含多段能量加权与多谐波加权扩展）。

核心统计量
    S(L) = mean_{k≤K} max(0, (max_{|δ|≤tol} c̄(k·L+δ) − med) / σ̂)
其中 c̄ 为分段平均的归一化自相关（谱自相关法：|FFT|² 的逆变换），
L 以样本计、按 1 样本步长扫描 u=L/fs ∈ [1 µs, 70 µs]（覆盖 14 kHz–1 MHz
子载波间隔：LTE/WiFi 到 Starlink），σ̂ 为 lag 轴上的 MAD 估计。

扩展（`scan(..., segments=4, harmonic_weight=True)`）：
  * 多段能量加权累积：把记录分 segments 段，每段归一化 AC 按段能量加权平均；
  * 多谐波加权：第 k 个谐波权重 w_k = k^(-1/2)（k=1 为主峰）。
默认参数下与旧实现完全一致，保证已复现结果不漂移。
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-18

U_MIN_S = 1.0e-6
U_MAX_S = 70.0e-6
K_MAX = 8
TOL_FRAC = 0.012


def seg_len_for(fs: float, dur: float, n: int | None = None,
                lo: int = 256, hi: int = 65536) -> int:
    """按“4 ms 一段”选 FFT 段长；若记录较短则缩到至少 ~16 段（保持 2 的幂）。"""
    want = int(round(4e-3 * fs))
    want = int(min(hi, max(lo, want)))
    seg = 1 << int(np.floor(np.log2(max(1, want))))
    if n is not None and n // 16 >= 256:
        seg = min(seg, 1 << int(np.floor(np.log2(n // 16))))
    return int(max(256, min(hi, seg)))


def _ac(x: np.ndarray, seg_len: int) -> np.ndarray | None:
    n = len(x)
    nseg = n // seg_len
    if nseg < 2:
        return None
    frames = x[: nseg * seg_len].reshape(nseg, seg_len)
    P = np.zeros(seg_len, np.float64)
    for fr in frames:
        X = np.fft.fft(fr)
        P += X.real ** 2 + X.imag ** 2
    P /= nseg
    ac = np.abs(np.fft.ifft(P))
    c0 = ac[0]
    if c0 <= 0:
        return None
    return ac / c0


def _weighted_ac(x: np.ndarray, seg_len: int, segments: int = 4) -> np.ndarray | None:
    """能量加权的多段平均 AC（设计 §5.2 多段能量加权累积）。"""
    n = len(x)
    nseg = n // seg_len
    if nseg < 2:
        return None
    frames = x[: nseg * seg_len].reshape(nseg, seg_len)
    per = max(1, nseg // max(1, segments))
    P = np.zeros(seg_len, np.float64)
    wsum = 0.0
    for g in range(max(1, segments)):
        block = frames[g * per:(g + 1) * per]
        if len(block) == 0:
            continue
        w = float(np.mean(np.abs(block) ** 2))
        if w <= 0:
            continue
        Pg = np.zeros(seg_len, np.float64)
        for fr in block:
            X = np.fft.fft(fr)
            Pg += X.real ** 2 + X.imag ** 2
        P += w * (Pg / len(block))
        wsum += w
    if wsum <= 0:
        return None
    P /= wsum
    ac = np.abs(np.fft.ifft(P))
    c0 = ac[0]
    if c0 <= 0:
        return None
    return ac / c0


def _group_acs(x: np.ndarray, seg_len: int, groups: int = 4) -> list[np.ndarray]:
    n = len(x)
    nseg = n // seg_len
    if nseg < groups * 2:
        return []
    frames = x[: nseg * seg_len].reshape(nseg, seg_len)
    per = max(1, nseg // groups)
    out = []
    for g in range(groups):
        block = frames[g * per:(g + 1) * per]
        if len(block) < 2:
            continue
        P = np.zeros(seg_len, np.float64)
        for fr in block:
            X = np.fft.fft(fr)
            P += X.real ** 2 + X.imag ** 2
        P /= len(block)
        ac = np.abs(np.fft.ifft(P))
        if ac[0] <= 0:
            continue
        out.append(ac / ac[0])
    return out


def _base_stats(c: np.ndarray, lmin: int, lmax: int) -> tuple[float, float]:
    base = np.abs(c[lmin:lmax + 1])
    med = float(np.median(base))
    sigma = float(1.4826 * np.median(np.abs(base - med))) + 1e-12
    return med, sigma


def _score_at(c: np.ndarray, L: int, lmax: int, med: float, sigma: float,
              kmax: int = K_MAX, harmonic_weight: bool = False) -> tuple[float, int, float, float, float]:
    """在给定符号长度 L 上计算梳状分数；返回 (score, k_used, good, peak_c, k_flat)。"""
    tol = max(1, int(round(TOL_FRAC * L)))
    scores = []
    kweights = []
    cvals = []
    k = 1
    while k <= kmax:
        tgt = k * L
        if tgt + tol >= lmax:
            break
        seg = c[tgt - tol: tgt + tol + 1]
        pk = float(seg.max())
        scores.append((pk - med) / max(sigma, _EPS))
        kweights.append(k ** -0.5)
        cvals.append(pk)
        k += 1
    if not scores:
        return 0.0, 0, 0, 0.0, 0.0
    s = np.asarray(scores, np.float64)
    good = int(np.sum(s >= 4.0))
    sp = np.maximum(s, 0.0)
    if harmonic_weight and len(sp) > 1:
        w = np.asarray(kweights, np.float64)
        score = float((w * sp).sum() / w.sum())
    else:
        score = float(np.mean(sp))
    k_flat = float(sp.min() / max(sp.max(), _EPS)) if len(sp) > 1 and sp.max() > 0 else 1.0
    return score, len(s), good, float(cvals[0]), k_flat


def _harmonic_scores(c: np.ndarray, L: int, lmax: int, med: float, sigma: float,
                     kmax: int = K_MAX) -> list[float]:
    tol = max(1, int(round(TOL_FRAC * L)))
    out: list[float] = []
    k = 1
    while k <= kmax:
        tgt = k * L
        if tgt + tol >= lmax:
            break
        seg = c[tgt - tol: tgt + tol + 1]
        out.append(float((float(seg.max()) - med) / max(sigma, _EPS)))
        k += 1
    return out


def _scan_core(c: np.ndarray | None, seglen: int, fs: float, n_time: int,
               x_for_groups: np.ndarray | None = None, *, harmonic_weight: bool = False,
               mode: dict | None = None, with_alt: bool = False) -> dict:
    if c is None:
        return dict(ok=False, reason="too_short")
    lmax = seglen // 2
    lmin = max(2, int(round(0.5e-6 * fs)))
    L_lo = max(8, int(round(U_MIN_S * fs)))
    L_hi = min(int(round(U_MAX_S * fs)), lmax - 4)
    if L_hi <= L_lo:
        return dict(ok=False, reason="lag_range_too_small")
    med, sigma = _base_stats(c, lmin, lmax)

    best = None
    best_multi = None
    for L in range(L_lo, L_hi + 1):
        s, k_used, good, pk, kf = _score_at(c, L, lmax, med, sigma,
                                            harmonic_weight=harmonic_weight)
        if k_used == 0:
            continue
        if best is None or s > best[0]:
            best = (s, L, k_used, good, pk, kf)
        # 备选候选：至少两个谐波可验证“梳状”周期性。不改变默认选择（保持已训模型
        # 的特征口径），只在 with_alt=True 时输出给一致性守卫做短块/低 SNR 救援。
        if k_used >= 2 and (best_multi is None or s > best_multi[0]):
            best_multi = (s, L, k_used, good, pk, kf)
    if best is None:
        return dict(ok=False, reason="no_candidate_L")

    s, L, k_used, good, pk, kf = best
    alt = None
    if with_alt and best_multi is not None and best_multi[1] != L:
        asig, aL, ak, agood, apk, akf = best_multi
        ahs = sorted(_harmonic_scores(c, aL, lmax, med, sigma), reverse=True)
        alt = dict(
            sig=float(asig), sig1=float(ahs[0]) if ahs else float(asig),
            sig_top3=float(np.mean(ahs[:3])) if ahs else float(asig),
            k=int(ak), good=int(agood), kflat=float(akf), L=int(aL),
            u_us=float(aL / fs * 1e6), scs_khz=float(fs / aL / 1e3),
        )
    hs = sorted(_harmonic_scores(c, L, lmax, med, sigma), reverse=True)
    sig_top3 = float(np.mean(hs[:3])) if hs else float(s)
    sig1 = float(hs[0]) if hs else float(s)
    if x_for_groups is not None:
        nseg = len(x_for_groups) // seglen
        ngroups = 4 if nseg >= 8 else (2 if nseg >= 4 else 0)
        grp = _group_acs(x_for_groups, seglen, ngroups) if ngroups else []
        gsig = []
        for gc in grp:
            gm, gs = _base_stats(gc, lmin, lmax)
            gg, kg, _, _, _ = _score_at(gc, L, lmax, gm, gs, harmonic_weight=harmonic_weight)
            gsig.append(gg if kg else 0.0)
        if not gsig:
            gsig = [s]
    else:
        gsig = [s]
    gsig_arr = np.asarray(gsig)

    out = dict(
        ok=True, seg_len=seglen, floor=med, sigma=sigma,
        sig=float(s), sig1=float(sig1),
        u_s=float(L / fs), L=int(L), k=int(k_used), good=int(good),
        conc=float(good / max(k_used, 1)), peak=float(pk), kflat=float(kf),
        scs_hz=float(fs / L), u_us=float(L / fs * 1e6), scs_khz=float(fs / L / 1e3),
        sig_min=float(gsig_arr.min()), sig_med=float(np.median(gsig_arr)),
        sig_max=float(gsig_arr.max()), sig_top3=float(sig_top3),
        mode=mode or dict(segments=1, harmonic_weight=bool(harmonic_weight)),
    )
    if with_alt:
        out["alt"] = alt
    return out


def scan(x: np.ndarray, fs: float, dur: float | None = None, *,
         segments: int = 1, harmonic_weight: bool = False,
         with_alt: bool = False) -> dict:
    """对一条记录做 L 全扫描，返回最佳梳状证据与平稳性指标。

    segments>1 时启用能量加权多段累积；harmonic_weight=True 时启用多谐波加权。
    默认（segments=1, harmonic_weight=False）与 v1 行为一致。
    with_alt=True 时附带 alt（k>=2 多谐波最优候选），供一致性守卫在短块/低 SNR 时救援。
    """
    dur = dur or len(x) / fs
    seglen = seg_len_for(fs, dur, len(x))
    c = _weighted_ac(x, seglen, segments) if segments > 1 else _ac(x, seglen)
    return _scan_core(c, seglen, fs, len(x), x_for_groups=x,
                      harmonic_weight=harmonic_weight,
                      mode=dict(segments=int(segments), harmonic_weight=bool(harmonic_weight)),
                      with_alt=with_alt)


def scan_weighted(x: np.ndarray, fs: float, dur: float | None = None) -> dict:
    """便捷入口：多段能量加权 + 多谐波加权（设计 §5.2 工程化版）。"""
    return scan(x, fs, dur, segments=4, harmonic_weight=True)


def scan_multi(looks: list[np.ndarray], fs: float, *, harmonic_weight: bool = True) -> dict:
    """多帧（多 look）AC 累积：各 look 归一化 AC 按能量加权平均后再扫描（设计 §8 多帧累积）。"""
    arrs = [np.asarray(v, np.complex128).reshape(-1) for v in looks if v is not None and len(v) >= 128]
    if not arrs:
        return dict(ok=False, reason="no_looks")
    seglen = seg_len_for(fs, len(arrs[0]) / fs, len(arrs[0]))
    acs, weights = [], []
    for a in arrs:
        c = _ac(a, seglen)
        if c is None:
            continue
        w = float(np.mean(np.abs(a) ** 2)) or 1.0
        acs.append(c * w)
        weights.append(w)
    if not acs:
        return dict(ok=False, reason="too_short")
    c_avg = np.sum(acs, axis=0) / max(sum(weights), _EPS)
    n_total = int(sum(len(a) for a in arrs))
    return _scan_core(c_avg, seglen, fs, n_total, x_for_groups=None,
                      harmonic_weight=harmonic_weight,
                      mode=dict(looks=len(arrs), harmonic_weight=bool(harmonic_weight)))
