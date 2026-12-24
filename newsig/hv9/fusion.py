"""Independent nine-family experiment. Keep existing profiles unchanged."""
from dataclasses import replace
from functools import lru_cache
import pickle

import numpy as np

from .clean import CleanAnalyzer, BUNDLE, signature
from .analyzer import HV9Analyzer, load_hv9_defaults
from ..taxonomy import HV9_ALL_CLASSES, HV9_HV_CLASSES

MODEL = BUNDLE.with_name("hv9_fusion.pkl")


class FusionAnalyzer(CleanAnalyzer):
    def __init__(self, base, bundle):
        super().__init__(base, bundle)
        self.full = HV9Analyzer(base.model, replace(base.policy, t_hv=.60))

    def batch(self, X, missing):
        X = np.atleast_2d(X)
        clf = self.bundle["missing" if missing else "full"]
        probs = clf.predict_proba(X[:, 4:] if missing else X)
        for x, p, (_, prior) in zip(X, probs, super().batch(X, missing)):
            raw = dict(zip(clf.classes_.tolist(), p.tolist()))
            raw["ordinary_digital"] += raw.pop("ordinary_hard", 0.)
            mixed = {c: (raw[c] + prior["probs"][c]) / 2 for c in HV9_ALL_CLASSES}
            # Preserve the previous family ranking when frequency evidence is absent.
            if missing:
                mass = sum(mixed[c] for c in HV9_HV_CLASSES)
                total = sum(prior["probs"][c] for c in HV9_HV_CLASSES)
                if total:
                    for c in HV9_HV_CLASSES:
                        mixed[c] = mass * prior["probs"][c] / total
            dec = (self.wave if missing else self.full).decide(
                mixed, fc_hz=None if missing else x[2]*1e6, fs_hz=x[0]*1e6)
            dec.update(route=prior["route"], gate_score=prior["gate_score"])
            if not missing and dec["is_high_value"]:
                score = sum(mixed[c] for c in HV9_HV_CLASSES)
                if score < .60 or not prior["is_high_value"]:
                    dec.update(is_high_value=False, family=None, verdict="evidence_insufficient",
                               reason="evidence_insufficient", confidence=0.0)
            yield mixed, dec

    def analyze(self, *args, **kwargs):
        result = super().analyze(*args, **kwargs)
        result["meta"]["profile"] = "hv9_fusion"
        return result


@lru_cache(maxsize=1)
def load_fusion():
    with MODEL.open("rb") as f:
        bundle = pickle.load(f)
    if bundle["signature"] != signature():
        raise ValueError("Retrain hv9_fusion for current base model")
    return FusionAnalyzer(load_hv9_defaults(), bundle)
