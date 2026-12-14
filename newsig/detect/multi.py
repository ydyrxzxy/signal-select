"""多信号检测：滑动能量门限 → 事件区间（时间）。"""
from __future__ import annotations

import numpy as np


def energy_events(x, fs_hz: float, frame_s: float = 2e-3, hop_s: float = 1e-3,
                  thr_db: float = 6.0, min_frames: int = 2,
                  merge_gap_s: float = 2e-3) -> list[tuple[float, float]]:
    x = np.asarray(x, np.complex128).reshape(-1)
    n = len(x)
    if n == 0:
        return []
    dur = n / float(fs_hz)
    frame = max(8, int(round(frame_s * fs_hz)))
    hop = max(1, int(round(hop_s * fs_hz)))
    if frame >= n:
        return [(0.0, dur)]
    starts = np.arange(0, n - frame + 1, hop)
    p = np.empty(len(starts), np.float64)
    for i, s in enumerate(starts):
        seg = x[s:s + frame]
        p[i] = float(np.mean(seg.real ** 2 + seg.imag ** 2))
    floor = float(np.median(p))
    if floor <= 0:
        return [(0.0, dur)]
    active = 10.0 * np.log10(np.maximum(p, 1e-30) / floor) > thr_db
    if not active.any():
        return [(0.0, dur)]
    # 连续段合并（间隙 <= merge_gap）
    runs: list[list[int]] = []
    i = 0
    while i < len(active):
        if active[i]:
            j = i
            while j + 1 < len(active) and active[j + 1]:
                j += 1
            runs.append([i, j])
            i = j + 1
        else:
            i += 1
    gap = max(1, int(round(merge_gap_s / hop_s)))
    merged: list[list[int]] = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    events = []
    for a, b in merged:
        if b - a + 1 < min_frames:
            continue
        t0 = max(0.0, (starts[a]) / float(fs_hz))
        t1 = min(dur, (starts[b] + frame) / float(fs_hz))
        events.append((float(t0), float(t1)))
    return events or [(0.0, dur)]
