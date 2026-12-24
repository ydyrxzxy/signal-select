"""Read verified IQ annotations. Environment tags stratify training, never define truth."""
import csv
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

from ..features.hv9 import extract_hv9, vector
from ..io import load_iq
from ..taxonomy import HV9_HV_CLASSES

PURPOSES = ("通信", "探测", "干扰", "侦查", "监测")


def read_annotations(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    sources = {}
    for r in rows:
        split, source = r["split"], r["recording_id"].strip()
        if not source or split not in ("train", "validation", "test"):
            raise ValueError("Invalid recording_id or split")
        if sources.setdefault(source, split) != split:
            raise ValueError("Recording appears in multiple splits")
        if r["verified"] != "1":
            raise ValueError("Verified labels required")
        if r["family"] not in HV9_HV_CLASSES and not (
                r["family"] == "ordinary" and r["purpose"] in PURPOSES):
            raise ValueError("Expected target family or confirmed ordinary purpose")
    return rows


def training_samples(path, known):
    rows = read_annotations(path)
    data, labels, strata = [], [], []
    seen = set(known)
    for r in rows:
        if r["split"] != "train":
            continue
        iq, fs, fc = load_iq(Path(path).parent / r["path"])
        fs = float(r["fs_hz"] or fs)
        fc = float(r["fc_hz"]) if r["fc_hz"] else fc
        if not np.isfinite(fs) or fs <= 0 or not iq.size or not np.isfinite(iq).all():
            raise ValueError("Invalid IQ or sample rate")
        if fc is not None and (not np.isfinite(fc) or fc <= 0):
            raise ValueError("Invalid center frequency")
        digests = {hashlib.sha256(iq.astype(dt).tobytes()).hexdigest()
                   for dt in (np.complex64, np.complex128)}
        if seen.intersection(digests):
            raise ValueError("Duplicate IQ")
        seen.update(digests)
        data.append(vector(extract_hv9(iq, fs, fc)["feats"]))
        labels.append("ordinary_hard" if r["family"] == "ordinary" else r["family"])
        strata.append((r["purpose"], r["ionosphere_group"], r["troposphere_group"]))
    if not data:
        raise ValueError("No verified training rows")
    counts = Counter(strata)
    weight = np.array([(len(data)/len(counts)/counts[s])**.5 for s in strata])
    return np.array(data), labels, np.clip(weight, .5, 2.)
