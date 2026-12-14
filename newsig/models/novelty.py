"""开集新类发现与增量学习（设计 §5.5）。

* 用 HDBSCAN（sklearn.cluster.HDBSCAN；缺失时回退到简单阈值聚类）对未知样本嵌入聚类，
  每个新簇（≥ min_cluster_size）给出原型向量（归一化质心 + 半径）。
* PrototypeBank：已知类原型库，支持余弦阈值匹配、按簇追加新类、JSON+npz 存取。
* IncrementalLearner：把被拒样本持续聚类，簇稳定后命名注册为新类（如 novel_01）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

try:  # sklearn>=1.3 直接有 HDBSCAN
    from sklearn.cluster import HDBSCAN as _HDBSCAN
except Exception:  # noqa: BLE001
    _HDBSCAN = None


def _l2(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def discover_novel(embeddings, *, min_cluster_size: int = 10, min_samples: int = 5) -> dict:
    """对未知样本嵌入做 HDBSCAN 聚类；返回标签、各簇原型与大小。"""
    x = _l2(np.atleast_2d(np.asarray(embeddings, np.float64)))
    if len(x) < min_cluster_size:
        return {"labels": np.full(len(x), -1, int), "clusters": [], "methods": "insufficient"}
    if _HDBSCAN is not None:
        try:
            cl = _HDBSCAN(min_cluster_size=max(2, int(min_cluster_size)),
                          min_samples=max(1, int(min_samples)), copy=True,
                          allow_single_cluster=True)
            labels = cl.fit_predict(x)
            method = "hdbscan"
        except Exception:  # noqa: BLE001
            labels = _fallback_cluster(x, min_cluster_size)
            method = "fallback"
    else:
        labels = _fallback_cluster(x, min_cluster_size)
        method = "fallback"
    clusters = []
    for lab in sorted(set(int(v) for v in labels) - {-1}):
        idx = np.flatnonzero(labels == lab)
        proto = _l2(x[idx].mean(axis=0))
        radius = float(np.percentile(np.linalg.norm(x[idx] - proto, axis=1), 95)) if len(idx) > 1 else 0.0
        clusters.append({"cluster": lab, "size": int(len(idx)), "prototype": proto,
                         "radius": round(radius, 4),
                         "label_names": []})
    return {"labels": np.asarray(labels, int), "clusters": clusters, "method": method}


def _fallback_cluster(x: np.ndarray, min_cluster_size: int) -> np.ndarray:
    """无 HDBSCAN 时的贪心余弦聚类。"""
    labels = np.full(len(x), -1, int)
    centers = []
    cur = 0
    for i, v in enumerate(x):
        if not centers:
            centers.append(v)
            labels[i] = cur
            cur += 1
            continue
        best, best_sim = -1, 0.85
        for ci in range(len(centers)):
            s = float(centers[ci] @ v)
            if s > best_sim:
                best, best_sim = ci, s
        if best < 0:
            centers.append(v)
            labels[i] = cur
            cur += 1
        else:
            labels[i] = best
    for lab in range(len(centers)):
        if int((labels == lab).sum()) < min_cluster_size:
            labels[labels == lab] = -1
    return labels


class PrototypeBank:
    """已知类 + 增量新类的原型库（余弦相似度匹配）。"""

    def __init__(self, class_names: list[str] | None = None, *, match_thr: float = 0.75):
        self.class_names = list(class_names or [])
        self.match_thr = float(match_thr)
        self.prototypes: dict[str, np.ndarray] = {}

    def fit(self, embeddings, labels, classes: list[str]) -> "PrototypeBank":
        e = _l2(np.atleast_2d(np.asarray(embeddings, np.float64)))
        y = np.asarray(labels).astype(str)
        self.class_names = list(classes)
        for c in self.class_names:
            m = y == c
            if m.any():
                self.prototypes[c] = _l2(e[m].mean(axis=0))
        return self

    def match(self, embedding, thr: float | None = None) -> tuple[str | None, float]:
        if not self.prototypes:
            return None, 0.0
        v = _l2(np.asarray(embedding, np.float64).reshape(1, -1))[0]
        names = list(self.prototypes.keys())
        sims = np.array([float(self.prototypes[n] @ v) for n in names])
        idx = int(np.argmax(sims))
        t = self.match_thr if thr is None else float(thr)
        return (names[idx] if sims[idx] >= t else None), float(sims[idx])

    def add_novel(self, cluster: dict, name: str | None = None) -> str:
        if name is None:
            n = 1
            while f"novel_{n:02d}" in self.prototypes:
                n += 1
            name = f"novel_{n:02d}"
        self.prototypes[name] = _l2(np.asarray(cluster["prototype"], np.float64))
        if name not in self.class_names:
            self.class_names.append(name)
        return name

    def save(self, path, extra: dict | None = None) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = {"class_names": self.class_names, "match_thr": self.match_thr,
                "names": list(self.prototypes.keys()), "extra": extra or {}}
        arrs = {"meta": np.array(json.dumps(meta, ensure_ascii=False))}
        for i, n in enumerate(self.prototypes.keys()):
            arrs[f"p{i}"] = self.prototypes[n]
        np.savez_compressed(p, **arrs)
        return str(p)

    @classmethod
    def load(cls, path) -> "PrototypeBank":
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        bank = cls(meta.get("class_names"), match_thr=meta.get("match_thr", 0.75))
        for i, n in enumerate(meta.get("names", [])):
            bank.prototypes[n] = d[f"p{i}"]
        return bank


class IncrementalLearner:
    """被拒样本的增量新类发现器：累积嵌入 → 聚类 → 稳定簇注册为新类。"""

    def __init__(self, bank: PrototypeBank | None = None, *, min_cluster_size: int = 10,
                 match_thr: float = 0.75, min_stable: int = 2):
        self.bank = bank or PrototypeBank(match_thr=match_thr)
        self.min_cluster_size = int(min_cluster_size)
        self.min_stable = int(min_stable)
        self.pending: list[np.ndarray] = []
        self.history: list[dict] = []

    def observe(self, embeddings) -> None:
        e = np.atleast_2d(np.asarray(embeddings, np.float64))
        for row in e:
            self.pending.append(row)

    def step(self) -> list[dict]:
        if len(self.pending) < self.min_cluster_size:
            return []
        e = np.stack(self.pending, axis=0)
        res = discover_novel(e, min_cluster_size=self.min_cluster_size)
        added = []
        for cl in res["clusters"]:
            name = self.bank.add_novel(cl)
            added.append({"name": name, "size": cl["size"], "radius": cl["radius"]})
            cl["label_names"] = [name]
        self.history.append({"n_observed": len(e), "method": res["method"],
                             "clusters": len(res["clusters"]), "added": added})
        self.pending = []
        return added

    def predict(self, embeddings) -> list[dict]:
        e = _l2(np.atleast_2d(np.asarray(embeddings, np.float64)))
        out = []
        for v in e:
            name, sim = self.bank.match(v)
            out.append({"name": name, "similarity": round(sim, 4)})
        return out
