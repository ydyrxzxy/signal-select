"""滑窗流式检测（设计 §8）：20 ms 窗 / 5 ms 步长 → 逐帧判定 → 航迹关联 → 3 帧确认。

对每个滑窗调用 analyze_multi（学习式检测器优先，回退能量分割 + 逐事件分类），把高价值
事件作为检测框送入 Tracker 做匈牙利关联与族投票；确认航迹（≥ min_hits 帧）输出一条
事件，并对航迹覆盖的整段时间重新做一次 analyze（跨帧累积 CP 证据）。

用法：
    from newsig.detect.stream import stream_detect
    events = stream_detect(iq, fs_hz, fc_hz, win_s=0.02, hop_s=0.005, min_hits=3)
"""
from __future__ import annotations

import numpy as np

from .tracker import Tracker


def stream_detect(iq: np.ndarray, fs_hz: float, fc_hz: float | None = None, *,
                  win_s: float = 0.02, hop_s: float = 0.005, min_hits: int = 3,
                  model=None, policy=None, tracker: Tracker | None = None,
                  min_confidence: float = 0.0, **kw) -> list[dict]:
    """滑窗流式高价值事件检测，返回确认后又经整段复判的事件列表。"""
    from ..pipeline import analyze, analyze_multi

    x = np.asarray(iq, np.complex128).reshape(-1)
    n = len(x)
    fs = float(fs_hz)
    win = max(64, int(round(win_s * fs)))
    hop = max(1, int(round(hop_s * fs)))
    if n <= win:
        results = analyze_multi(x, fs, fc_hz, model=model, policy=policy, **kw)
        return [dict(r, t0=float(r.get("t0", 0.0)), t1=float(r.get("t1", n / fs)),
                     confirmed=True, hits=1, n_frames=1) for r in results]

    tracker = tracker or Tracker(iou_thr=0.2, max_gap=3, min_hits=min_hits)
    frames = []
    t = 0
    while t + win <= n:
        frames.append(t)
        t += hop
    for t0 in frames:
        t0s = t0 / fs
        t1s = (t0 + win) / fs
        seg = x[t0:t0 + win]
        results = analyze_multi(seg, fs, fc_hz, model=model, policy=policy, **kw)
        dets = []
        for r in results:
            if r.get("is_high_value") and float(r.get("confidence", 0.0)) >= min_confidence:
                dets.append({"t0": t0s + float(r.get("t0", 0.0)),
                             "t1": t0s + float(r.get("t1", win / fs)),
                             "f0": None, "f1": None, "family": r.get("family"),
                             "confidence": float(r.get("confidence", 0.0))})
        tracker.update(dets, t0s)

    events = []
    for tr in tracker.confirmed():
        a = max(0, int(round(tr.t0 * fs)))
        b = min(n, int(round(tr.t1 * fs)))
        if b - a < 64:
            continue
        final = analyze(x[a:b], fs, fc_hz, model=model, policy=policy, **kw)
        events.append({
            "t0": round(float(tr.t0), 6), "t1": round(float(tr.t1), 6),
            "family": final.get("family") or tr.family,
            "confidence": final.get("confidence", tr.summary()["confidence"]),
            "is_high_value": bool(final.get("is_high_value")),
            "reason": "multi_frame_" + str(final.get("family") or tr.family),
            "hits": tr.hits, "n_frames": len(tr.boxes), "votes": dict(tr.votes),
            "final": final,
        })
    events.sort(key=lambda e: (e["t0"], e["t1"]))
    return events
