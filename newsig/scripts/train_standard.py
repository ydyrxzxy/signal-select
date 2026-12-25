"""Train on synthetic pairs or independently evaluate the saved standard model."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import pickle

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits

from ..config import REPORTS
from ..data.standard import build
from ..eval.contract_audit import audit
from ..features.hv9 import META_KEYS
from ..hv9.analyzer import load_hv9_defaults
from ..hv9.standard import MODEL, WAVE_KEYS, load_standard


def train(workers):
    x, y, _ = build("train", workers)
    clf = ExtraTreesClassifier(n_estimators=96, random_state=7)
    clf.fit(x[:, len(META_KEYS):], y)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    bundle = pickle.dumps({"features": WAVE_KEYS, "clf": clf}, protocol=5)
    MODEL.write_bytes(gzip.compress(bundle, compresslevel=6, mtime=0))
    load_standard.cache_clear()


def summarize(rows, role):
    result = audit(rows, role)
    return {k: result[k] for k in ("n", "correct", "reference_accuracy", "counts")}


def evaluate(split, workers):
    x, y, levels = build(split, workers)
    role = "validation" if split == "validation" else "test"
    report = {"split": split, "synthetic": True, "families": dict(Counter(y.tolist()))}
    for name, analyzer, inputs in [
        ("hv9", load_hv9_defaults(), x),
        ("hv9_standard", load_standard(), x[:, len(META_KEYS):]),
    ]:
        rows = []
        with threadpool_limits(limits=1):
            probs = analyzer.model.proba(inputs)
        for features, p, truth, snr in zip(x, probs, y, levels, strict=True):
            dec = analyzer.decide(dict(zip(analyzer.classes, p.tolist())),
                                  fc_hz=features[2]*1e6, fs_hz=features[0]*1e6)
            rows.append({"truth": str(truth), "snr_db": float(snr), **dec})
        overall = summarize(rows, role)
        assert overall["n"] == len(x)
        report[name] = {
            "overall": overall,
            "by_snr": {str(int(db)): summarize([r for r in rows if r["snr_db"] == db], role)
                       for db in sorted(set(levels))},
            "by_family": {family: summarize([r for r in rows if r["truth"] == family], role)["counts"]
                          for family in sorted(report["families"])},
        }
        print(split, name, overall, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--test", action="store_true", help="Evaluate the saved artifact without fitting")
    modes.add_argument("--regression", action="store_true", help="Replay the development checks")
    args = parser.parse_args()
    if args.regression:
        splits = ("regression", "native_regression")
    elif args.test:
        splits = ("test", "native")
    else:
        train(args.workers)
        splits = ("validation",)
    result = {"policy": load_standard().policy.version,
              "model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
              "results": [evaluate(split, args.workers) for split in splits]}
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"standard_{splits[0]}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
