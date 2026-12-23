"""Opt-in screening model for screening-civil-iq-20261208."""
from dataclasses import replace
from functools import lru_cache
import hashlib
import pickle

import numpy as np

from .analyzer import HV9Analyzer, load_hv9_defaults, DEFAULT_MODEL, DEFAULT_POLICY
from ..config import ARTIFACTS
from ..features.hv9 import FEATURE_NAMES, vector
from ..taxonomy import HV9_HV_CLASSES

BUNDLE = ARTIFACTS / "hv9_clean.pkl"


def short_score(iq):
    """Scale-free correlation evidence. A low score is inconclusive, not a negative label."""
    x = np.asarray(iq, dtype=np.complex128).reshape(-1)
    if x.size < 1024:
        return 0.0
    x = x - x.mean()
    ac = np.fft.ifft(np.abs(np.fft.fft(x))**2)
    if ac[0].real <= 0:
        return 0.0
    energy = x.size * np.abs(ac[1:min(4097, x.size//2)] / ac[0])**2
    return float(max(energy[:64].sum()/96, energy.max()/16))


def guard_short(dec, score):
    if dec["is_high_value"] and score < 1:
        dec.update(is_high_value=False, family=None, verdict="evidence_insufficient",
                   reason="evidence_insufficient", confidence=0.0)


def signature():
    return (list(FEATURE_NAMES), *(hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (DEFAULT_MODEL, DEFAULT_POLICY)))


class CleanAnalyzer(HV9Analyzer):
    def __init__(self, base, bundle):
        super().__init__(base.model, base.policy)
        self.bundle = bundle
        self.wave = HV9Analyzer(base.model, replace(base.policy, type_prior=False,
                                                     t_hv=bundle["threshold"]))

    def batch(self, X, missing):
        """One route per batch. IQ labels and paths are never used for routing."""
        X = np.atleast_2d(X)
        if not missing:
            p = self.model.proba(X)
            gate = self.bundle["gate"].predict_proba(X)[:, 1]
            for x, row, g in zip(X, p, gate):
                raw = dict(zip(self.classes, row.tolist()))
                dec = self.decide(raw, fc_hz=x[2]*1e6, fs_hz=x[0]*1e6)
                dec.update(route="full", gate_score=float(g))
                if dec["is_high_value"] and g < self.bundle["veto"]:
                    dec.update(is_high_value=False, family=None, verdict="evidence_insufficient",
                               reason="evidence_insufficient", confidence=0.0)
                yield raw, dec
            return
        forest = self.bundle["forest"]
        p = forest.predict_proba(X[:, 4:])
        gate = self.bundle["binary"].predict_proba(X[:, 4:])[:, 1]
        hv = np.isin(forest.classes_, HV9_HV_CLASSES)
        for x, row, g in zip(X, p, gate):
            # Keep conditional family rankings while blending two screening scores.
            score = (row[hv].sum() + g) / 2
            for mask, mass in ((hv, score), (~hv, 1-score)):
                total = row[mask].sum()
                if total:
                    row[mask] *= mass / total
            raw = dict(zip(forest.classes_.tolist(), row.tolist()))
            raw["ordinary_digital"] += raw.pop("ordinary_hard", 0.0)
            dec = self.wave.decide(raw, fc_hz=None, fs_hz=x[0]*1e6)
            dec.update(route="waveform", gate_score=float(g))
            yield raw, dec

    def classify(self, feats, fc, fs):
        return next(self.batch(vector(feats), fc is None))

    def analyze(self, iq, fs_hz, fc_hz=None):
        x = np.asarray(iq)
        if not x.size or not np.isfinite(x).all() or not np.isfinite(fs_hz) or fs_hz <= 0:
            raise ValueError("IQ must be finite and nonempty with a positive finite sample rate")
        flags = []
        if fc_hz is None or not np.isfinite(fc_hz) or fc_hz <= 0:
            flags.append("no_fc")
            fc_hz = None
        if x.size < .02 * fs_hz:
            flags.append("short")
        out = super().analyze(x, fs_hz, fc_hz)
        if "short" in flags:
            score = short_score(x)
            out["evidence"]["short_score"] = score
            guard_short(out, score)
            if out["reason"] == "evidence_insufficient":
                out["need"] = ["more_dwell_or_manual_review"]
                out["signals"][0].update({k: out[k] for k in
                                          ("is_high_value", "family", "confidence", "reason")})
        out["meta"]["profile"] = "hv9_clean"
        out["quality_flags"] = flags
        out["type_score"] = (round(out["probs"][out["family"]] / out["p_hv"], 4)
                             if out["family"] else None)
        out["evidence"]["gate_score"] = out["gate_score"]
        return out


@lru_cache(maxsize=1)
def load_clean():
    if not BUNDLE.exists():
        raise FileNotFoundError("Run python -m newsig.scripts.train_cleaning first")
    with BUNDLE.open("rb") as f:
        bundle = pickle.load(f)
    if bundle["signature"] != signature():
        raise ValueError("Feature order, baseline or policy changed. Retrain hv9_clean.")
    return CleanAnalyzer(load_hv9_defaults(), bundle)
