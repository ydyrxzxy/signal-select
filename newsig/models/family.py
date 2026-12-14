"""族分类模型：HistGradientBoosting 多分类（CPU 可训、可复现、pickle 存盘）。"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

CLASSES = ["entel_fm", "fm_voice", "fm_broadcast", "starlink", "gsm", "wifi", "tone", "noise", "qpsk_wide"]
HV_CLASSES = ("entel_fm", "starlink")
UNSEEN_CLASSES = ("chirp", "ppm_burst", "gfsk_hop")


class FamilyModel:
    def __init__(self, classes: list[str] | None = None, clf=None):
        self.classes = list(classes if classes is not None else CLASSES)
        self.clf = clf

    def fit(self, X, y, *, max_iter: int = 300, lr: float = 0.05,
            max_leaf_nodes: int = 31, seed: int = 0) -> "FamilyModel":
        self.clf = HistGradientBoostingClassifier(
            max_iter=max_iter, learning_rate=lr, max_leaf_nodes=max_leaf_nodes,
            l2_regularization=1.0, random_state=seed, early_stopping=False,
        )
        self.clf.fit(np.asarray(X, np.float64), np.asarray(y))
        self.classes = [str(c) for c in self.clf.classes_]
        return self

    def proba(self, X) -> np.ndarray:
        X2 = np.atleast_2d(np.asarray(X, np.float64))
        return self.clf.predict_proba(X2)

    def prob_dict(self, x) -> dict[str, float]:
        p = self.proba(x)[0]
        return {c: float(v) for c, v in zip(self.classes, p)}

    def save(self, path) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as fh:
            pickle.dump({"classes": self.classes, "clf": self.clf}, fh)
        return str(p)

    @classmethod
    def load(cls, path) -> "FamilyModel":
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        return cls(classes=d["classes"], clf=d["clf"])
