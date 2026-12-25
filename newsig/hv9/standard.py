"""High-SNR standard screening. Only target families are band-limited."""
from functools import lru_cache
import gzip
import pickle

import numpy as np

from ..config import ARTIFACTS
from ..features.hv9 import FEATURE_NAMES, META_KEYS, vector
from ..models.family import FamilyModel
from ..taxonomy import HV9_ORDINARY_CLASSES
from . import rules
from .analyzer import HV9Analyzer, HV9Policy

MODEL = ARTIFACTS / "hv9_standard.pkl.gz"
WAVE_KEYS = FEATURE_NAMES[len(META_KEYS):]


class StandardAnalyzer(HV9Analyzer):
    def __init__(self, clf):
        super().__init__(FamilyModel(clf.classes_.tolist(), clf),
                         HV9Policy(version="standard-2"))

    def candidates(self, fc_hz, fs_hz):
        # A receiver tuned to a target band can still receive ordinary signals.
        return [c for c in self.classes if c in HV9_ORDINARY_CLASSES or
                (rules.fc_ok(c, fc_hz) and rules.fs_ok(c, fs_hz))]

    def raw_probs(self, feats):
        return self.model.prob_dict(vector(feats)[len(META_KEYS):])

    def decide(self, raw, *, fc_hz, fs_hz):
        # Low-rate ordinary BPSK shares a waveform with the narrow data links.
        # Keep that digital evidence when all three links are out of band.
        links = ("link11", "link22", "link4a")
        if (fc_hz is not None and rules.fc_ok("ordinary_digital", fc_hz)
                and rules.fs_ok("ordinary_digital", fs_hz)
                and not any(rules.fc_ok(c, fc_hz) for c in links)):
            raw = raw.copy()
            raw["ordinary_digital"] = raw.get("ordinary_digital", 0.) + sum(
                raw.pop(c, 0.) for c in links)
        return super().decide(raw, fc_hz=fc_hz, fs_hz=fs_hz)

    def analyze(self, iq, fs_hz, fc_hz=None):
        x = np.asarray(iq)
        if not x.size or not np.isfinite(x).all() or not np.isfinite(fs_hz) or fs_hz <= 0:
            raise ValueError("Expected finite nonempty IQ and a positive finite sample rate")
        if fc_hz is not None and (not np.isfinite(fc_hz) or fc_hz <= 0):
            fc_hz = None
        out = super().analyze(x, fs_hz, fc_hz)
        out["meta"]["profile"] = "hv9_standard"
        return out


@lru_cache(maxsize=1)
def load_standard():
    try:
        with gzip.open(MODEL, "rb") as f:
            bundle = pickle.load(f)
    except Exception as exc:  # 跨版本反序列化失败时给出可操作提示
        raise RuntimeError(
            "加载 hv9_standard.pkl.gz 失败：模型产物由 scikit-learn 1.9.1 序列化，"
            "请使用 pyproject.toml 约束的 scikit-learn<1.10，或运行 "
            "`python -m newsig.scripts.train_standard --workers 4` 重新导出") from exc
    if bundle["features"] != WAVE_KEYS:
        raise ValueError("hv9_standard feature order mismatch")
    return StandardAnalyzer(bundle["clf"])
