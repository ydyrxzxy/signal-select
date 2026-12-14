"""开集（未知信号）分数、四合一 EVT 组合与阈值标定（设计 §5.4）。

四类分数（越高越像 OOD）：
  * maxprob: 1 - max_c p_c（softmax 置信度取反）
  * energy : -T·logsumexp(logits/T)；无 logits（如 GBDT）时退化为归一化熵
  * mahalanobis: min_c 到类条件高斯（收缩协方差）的 Mahalanobis 距离
  * cosine : 1 - max_c 与类原型（背景余弦）的余弦相似度

每个分数用已知校准集拟合 GPD 尾部（EVT，超过 90% 分位 u 的超额服从广义帕累托），
测试时得到 P_known(S > s) 尾部概率，再用 Fisher 方法合并 4 个 p 值，
p_combined < alpha 判为未知（统计意义上的开集拒绝）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

_EPS = 1e-12
_TAIL_FLOOR = 1e-12


# ---------------------------------------------------------------- 基础分数
def max_prob(probs: dict[str, float]) -> float:
    return float(max(probs.values())) if probs else 0.0


def margin(probs: dict[str, float]) -> float:
    vals = sorted(probs.values(), reverse=True)
    return float(vals[0] - vals[1]) if len(vals) > 1 else float(vals[0])


def entropy(probs: dict[str, float]) -> float:
    p = np.asarray([v for v in probs.values() if v > 0], np.float64)
    if len(p) == 0:
        return 0.0
    return float(-(p * np.log(p)).sum() / np.log(max(len(probs), 2)))


def fit_unknown_threshold(known_maxp, unseen_maxp, *, min_known: float = 0.90) -> float:
    """以 max_prob 为未知分数：在保持已知样本 >= min_known 的前提下最大化未见检出率。"""
    known_maxp = np.asarray(known_maxp, np.float64)
    unseen_maxp = np.asarray(unseen_maxp, np.float64)
    cands = np.unique(np.concatenate([known_maxp, unseen_maxp]))
    best_t, best_score = 0.0, -1e9
    for t in cands:
        keep = float(np.mean(known_maxp >= t))
        if keep < min_known:
            continue
        rej = float(np.mean(unseen_maxp < t))
        if rej > best_score:
            best_t, best_score = float(t), rej
    return best_t


def energy_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """标准能量分数 E(x) = -T·logsumexp(logits/T)，越大越 OOD。"""
    z = np.asarray(logits, np.float64) / max(float(temperature), 1e-6)
    m = z.max(axis=-1, keepdims=True)
    lse = m[..., 0] + np.log(np.exp(z - m).sum(axis=-1))
    return -float(temperature) * lse


# ---------------------------------------------------------------- EVT (GPD 尾拟合)
class EVTModel:
    """已知分数分布的上尾 GPD 模型：P_known(S > s)。

    对 s <= u 用校准集经验生存函数；对 s > u 用
    P(S>s) = (1-q) * (1 - GPD_cdf(s-u))。
    """

    def __init__(self, quantile: float = 0.9):
        self.quantile = float(quantile)
        self.u = 0.0
        self.c = 0.0
        self.scale = 1.0
        self.sorted_scores: np.ndarray = np.zeros(0, np.float64)

    def fit(self, scores) -> "EVTModel":
        s = np.sort(np.asarray(scores, np.float64).reshape(-1))
        self.sorted_scores = s
        if len(s) < 8:
            self.u = float(s.max()) if len(s) else 0.0
            self.c, self.scale = 0.0, 1.0
            return self
        self.u = float(np.quantile(s, self.quantile))
        exc = s[s > self.u] - self.u
        if len(exc) < 5:
            self.c, self.scale = 0.0, max(float(s.std()), 1e-6)
            return self
        try:
            c, _, scale = stats.genpareto.fit(exc, floc=0.0)
            if not np.isfinite(c) or not np.isfinite(scale) or scale <= 0:
                raise ValueError("bad fit")
            # 极端参数限制，保证尾部概率单调、有界
            self.c = float(np.clip(c, -0.5, 0.5))
            self.scale = float(max(scale, 1e-9))
        except Exception:  # noqa: BLE001
            self.c, self.scale = 0.0, float(max(exc.mean(), 1e-9))
        return self

    def survival(self, scores) -> np.ndarray:
        s = np.atleast_1d(np.asarray(scores, np.float64))
        n = len(self.sorted_scores)
        if n == 0:
            return np.ones_like(s)
        emp = (n - np.searchsorted(self.sorted_scores, s, side="right")) / n
        out = np.empty_like(s)
        above = s > self.u
        out[~above] = np.maximum(emp[~above], _TAIL_FLOOR)
        if np.any(above):
            excess = s[above] - self.u
            with np.errstate(over="ignore", invalid="ignore"):
                tail = stats.genpareto.sf(excess, c=self.c, loc=0.0, scale=self.scale)
            out[above] = np.maximum((1.0 - self.quantile) * tail, _TAIL_FLOOR)
        return out

    def to_dict(self) -> dict:
        return {"quantile": self.quantile, "u": self.u, "c": self.c, "scale": self.scale,
                "n": int(len(self.sorted_scores))}

    @classmethod
    def from_dict(cls, d: dict, sorted_scores) -> "EVTModel":
        m = cls(d["quantile"])
        m.u, m.c, m.scale = float(d["u"]), float(d["c"]), float(d["scale"])
        m.sorted_scores = np.asarray(sorted_scores, np.float64)
        return m


# ---------------------------------------------------------------- 四合一打分器
class OpenSetScorer:
    """在已知校准样本上拟合四个 OOD 分数 + EVT，并对新样本给出组合 p 值。"""

    SCORE_KEYS = ("maxprob", "energy", "mahalanobis", "cosine")

    def __init__(self, classes: list[str], alpha: float = 0.05, evt_quantile: float = 0.9):
        self.classes = list(classes)
        self.alpha = float(alpha)
        self.evt_quantile = float(evt_quantile)
        self.evts: dict[str, EVTModel] = {}
        self.centroids: np.ndarray | None = None
        self.precisions: np.ndarray | None = None
        self.emb_mean: np.ndarray | None = None
        self.emb_std: np.ndarray | None = None

    # -- 原始分数
    def _standardize(self, emb: np.ndarray) -> np.ndarray:
        e = np.asarray(emb, np.float64)
        if e.ndim == 1:
            e = e[None, :]
        if self.emb_mean is not None:
            e = (e - self.emb_mean) / self.emb_std
        return e

    def _raw_scores(self, probs: np.ndarray, logits: np.ndarray | None,
                    emb: np.ndarray | None, *, emb_standardized: bool = False) -> dict[str, np.ndarray]:
        p = np.atleast_2d(np.asarray(probs, np.float64))
        p = np.clip(p, _EPS, 1.0)
        out: dict[str, np.ndarray] = {"maxprob": 1.0 - p.max(axis=1)}
        if logits is not None:
            out["energy"] = energy_score(np.atleast_2d(logits))
        else:
            out["energy"] = -(p * np.log(p)).sum(axis=1) / np.log(p.shape[1])
        if emb is not None and self.centroids is not None:
            # 训练与推理必须用同一标准化口径：fit 传入的是已标准化的 e，
            # score_one 传入原始特征在内部标准化。
            e = np.atleast_2d(np.asarray(emb, np.float64)) if emb_standardized else self._standardize(emb)
            # Mahalanobis 到各类质心（取最小）
            dists = []
            for c in range(len(self.classes)):
                d = e - self.centroids[c]
                m = np.einsum("bi,ij,bj->b", d, self.precisions[c], d)
                dists.append(np.sqrt(np.maximum(m, 0.0)))
            out["mahalanobis"] = np.min(np.stack(dists, axis=1), axis=1)
            # 背景余弦：1 - 最大类原型余弦
            en = self.centroids / (np.linalg.norm(self.centroids, axis=1, keepdims=True) + _EPS)
            en = en / (np.linalg.norm(en, axis=1, keepdims=True) + _EPS)
            cos = (e @ en.T) / (np.linalg.norm(e, axis=1, keepdims=True) + _EPS)
            out["cosine"] = 1.0 - np.max(cos, axis=1)
        else:
            out["mahalanobis"] = out["maxprob"] * 0.0
            out["cosine"] = out["maxprob"] * 0.0
        return out

    def fit(self, probs, labels, classes: list[str] | None = None, *,
            logits=None, embeddings=None, shrink: float = 0.15) -> "OpenSetScorer":
        if classes is not None:
            self.classes = list(classes)
        y = np.asarray(labels).astype(str)
        p = np.atleast_2d(np.asarray(probs, np.float64))
        known = np.isin(y, self.classes)
        if embeddings is not None:
            emb = np.atleast_2d(np.asarray(embeddings, np.float64))
            self.emb_mean = emb[known].mean(axis=0)
            self.emb_std = emb[known].std(axis=0) + 1e-6
            e = self._standardize(emb)
            d = e.shape[1]
            centroids = np.zeros((len(self.classes), d), np.float64)
            precisions = np.zeros((len(self.classes), d, d), np.float64)
            global_cov = np.cov(e[known].T) if known.sum() > 2 else np.eye(d)
            global_cov = self._center_cov(np.atleast_2d(global_cov), d)
            for ci, c in enumerate(self.classes):
                mask = known & (y == c)
                if mask.sum() >= 2:
                    ec = e[mask]
                    centroids[ci] = ec.mean(axis=0)
                    cov = np.cov(ec.T) if len(ec) > 1 else global_cov
                    cov = self._center_cov(np.atleast_2d(cov), d)
                    cov = (1.0 - shrink) * cov + shrink * global_cov + 1e-6 * np.eye(d)
                else:
                    centroids[ci] = e[known].mean(axis=0) if known.any() else 0.0
                    cov = global_cov + 1e-6 * np.eye(d)
                precisions[ci] = np.linalg.pinv(cov)
            self.centroids, self.precisions = centroids, precisions
        else:
            self.centroids = self.precisions = None

        logits_arr = None if logits is None else np.atleast_2d(np.asarray(logits, np.float64))
        raw_emb = None
        if embeddings is not None:
            raw_emb = e[known]
        raw = self._raw_scores(p[known], None if logits_arr is None else logits_arr[known],
                               raw_emb, emb_standardized=True)
        self.evts = {}
        for k in self.SCORE_KEYS:
            self.evts[k] = EVTModel(self.evt_quantile).fit(raw[k])
        return self

    @staticmethod
    def _center_cov(cov: np.ndarray, d: int) -> np.ndarray:
        if cov.ndim != 2 or cov.shape[0] != d:
            cov = np.eye(d)
        if cov.shape != (d, d):
            cov = np.eye(d)
        return (cov + cov.T) / 2.0

    # -- 打分
    def score_one(self, probs: dict[str, float] | np.ndarray, *, logits=None,
                  embedding=None) -> dict:
        if isinstance(probs, dict):
            p = np.array([[float(probs.get(c, 0.0)) for c in self.classes]], np.float64)
        else:
            p = np.atleast_2d(np.asarray(probs, np.float64))
        lg = None if logits is None else np.atleast_2d(np.asarray(logits, np.float64))
        emb = None if embedding is None else np.atleast_1d(np.asarray(embedding, np.float64))[None, :]
        raw = self._raw_scores(p, lg, emb)
        scores = {k: float(raw[k][0]) for k in self.SCORE_KEYS}
        tail = {}
        for k in self.SCORE_KEYS:
            ev = self.evts.get(k)
            tail[k] = float(ev.survival([scores[k]])[0]) if ev is not None else 1.0
        ps = np.clip(np.array([tail[k] for k in self.SCORE_KEYS], np.float64), _TAIL_FLOOR, 1.0)
        stat = float(-2.0 * np.log(ps).sum())
        p_comb = float(stats.chi2.sf(stat, df=2 * len(self.SCORE_KEYS)))
        return {"scores": scores, "tail_probs": tail, "p_combined": p_comb,
                "is_unknown": bool(p_comb < self.alpha)}

    # -- 存取
    def save(self, path) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = {"classes": self.classes, "alpha": self.alpha,
                "evt_quantile": self.evt_quantile,
                "evts": {k: self.evts[k].to_dict() for k in self.SCORE_KEYS if k in self.evts},
                "has_emb": self.centroids is not None}
        arrays = {"meta": np.array(json.dumps(meta, ensure_ascii=False))}
        for k in self.SCORE_KEYS:
            if k in self.evts:
                arrays[f"evt_scores_{k}"] = self.evts[k].sorted_scores
        if self.centroids is not None:
            arrays["centroids"] = self.centroids
            arrays["precisions"] = self.precisions
            arrays["emb_mean"] = self.emb_mean
            arrays["emb_std"] = self.emb_std
        np.savez_compressed(p, **arrays)
        return str(p)

    @classmethod
    def load(cls, path) -> "OpenSetScorer":
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        s = cls(meta["classes"], alpha=meta["alpha"], evt_quantile=meta["evt_quantile"])
        s.evts = {}
        for k in cls.SCORE_KEYS:
            if k in meta["evts"]:
                s.evts[k] = EVTModel.from_dict(meta["evts"][k], d[f"evt_scores_{k}"])
        if meta.get("has_emb"):
            s.centroids = d["centroids"]
            s.precisions = d["precisions"]
            s.emb_mean = d["emb_mean"]
            s.emb_std = d["emb_std"]
        return s
