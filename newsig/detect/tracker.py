"""时频航迹关联（设计 §8）：匈牙利匹配 + 3 帧确认 + 族投票。

框格式：{"t0": float, "t1": float, "f0": float|None, "f1": float|None,
         "family": str, "confidence": float}
时间单位秒；频率单位 Hz（可为 None，此时只按时间 IoU 关联）。
"""
from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

_next_id = itertools.count(1)


def box_iou(a: dict, b: dict) -> float:
    """支持 1D（仅时间）与 2D（时间×频率）IoU。"""
    inter_t = max(0.0, min(a["t1"], b["t1"]) - max(a["t0"], b["t0"]))
    if inter_t <= 0:
        return 0.0
    union_t = max(a["t1"], b["t1"]) - min(a["t0"], b["t0"])
    if (a.get("f0") is not None and b.get("f0") is not None
            and a.get("f1") is not None and b.get("f1") is not None):
        inter_f = max(0.0, min(a["f1"], b["f1"]) - max(a["f0"], b["f0"]))
        union_f = max(a["f1"], b["f1"]) - min(a["f0"], b["f0"])
        if union_f <= 0 or union_t <= 0:
            return 0.0
        return float((inter_t * inter_f) / max(union_t * union_f, 1e-12))
    return float(inter_t / max(union_t, 1e-12))


@dataclass
class Track:
    id: int
    boxes: list[dict] = field(default_factory=list)
    votes: Counter = field(default_factory=Counter)
    confidences: list[float] = field(default_factory=list)
    age: int = 0
    hits: int = 0
    last_t: float = 0.0
    confirmed: bool = False

    def add(self, box: dict, t_now: float) -> None:
        self.boxes.append(dict(box))
        self.votes[str(box.get("family") or "none")] += 1
        self.confidences.append(float(box.get("confidence", 0.0)))
        self.hits += 1
        self.age = 0
        self.last_t = float(t_now)

    @property
    def t0(self) -> float:
        return float(min(b["t0"] for b in self.boxes))

    @property
    def t1(self) -> float:
        return float(max(b["t1"] for b in self.boxes))

    @property
    def family(self) -> str:
        return self.votes.most_common(1)[0][0] if self.votes else "none"

    def summary(self) -> dict:
        return {"id": self.id, "t0": round(self.t0, 6), "t1": round(self.t1, 6),
                "family": self.family,
                "confidence": round(float(np.mean(self.confidences)) if self.confidences else 0.0, 4),
                "hits": self.hits, "votes": dict(self.votes)}


class Tracker:
    """HUNGARIAN 航迹关联器（SORT 风格，支持 1D/2D 框）。"""

    def __init__(self, *, iou_thr: float = 0.2, max_gap: int = 3, min_hits: int = 3):
        self.iou_thr = float(iou_thr)
        self.max_gap = int(max_gap)
        self.min_hits = int(min_hits)
        self.tracks: list[Track] = []

    def update(self, dets: list[dict], t_now: float | None = None) -> list[Track]:
        t = float(t_now) if t_now is not None else 0.0
        dets = [d for d in dets if d is not None]
        active = list(self.tracks)
        matched_det: set[int] = set()
        if active and dets:
            cost = np.ones((len(active), len(dets)), np.float64) * 1e6
            for i, tr in enumerate(active):
                ref = tr.boxes[-1]
                for j, d in enumerate(dets):
                    iou = box_iou(ref, d)
                    if iou >= self.iou_thr:
                        cost[i, j] = 1.0 - iou
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < 1e5:
                    active[r].add(dets[c], t)
                    matched_det.add(int(c))
        for tr in active:
            if tr.last_t != t:
                tr.age += 1
            if tr.hits >= self.min_hits:
                tr.confirmed = True
        for j, d in enumerate(dets):
            if j in matched_det:
                continue
            tr = Track(id=next(_next_id))
            tr.add(d, t)
            self.tracks.append(tr)
        for tr in self.tracks:
            if tr.hits >= self.min_hits:
                tr.confirmed = True
        self.tracks = [tr for tr in self.tracks if tr.age <= self.max_gap]
        return self.tracks

    def confirmed(self) -> list[Track]:
        return [tr for tr in self.tracks if tr.hits >= self.min_hits]

    def reset(self) -> None:
        self.tracks = []
