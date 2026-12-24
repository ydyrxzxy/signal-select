"""Train and evaluate hv9_fusion without editing the previous checkpoint."""
import argparse
from collections import Counter
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .train_cleaning import CACHE, datasets, standard, measure
from ..hv9.clean import load_clean, guard_short, FEATURE_NAMES
from ..hv9.fusion import MODEL, load_fusion
from ..taxonomy import HV9_HV_CLASSES


def fit(X, meta, annotations=None):
    d = standard("train")
    ix = [i for i, r in enumerate(meta) if r[2] == "train"]
    x = np.vstack([d["X"], X[ix]])
    y = np.array(d["family"] + [meta[i][3] for i in ix])
    weights = None
    original_count = len(x)
    if annotations:
        from .field_samples import training_samples
        extra, labels, w = training_samples(annotations, [r[8] for r in meta])
        weights = np.r_[np.ones(len(x)), w]
        x, y = np.vstack([x, extra]), np.concatenate([y, labels])
    if not set(HV9_HV_CLASSES).issubset(y):
        raise ValueError("Missing target family")
    bundle = dict(load_clean().bundle, threshold=.72, counts=dict(Counter(y.tolist())))
    for key, start in [("full", 0), ("missing", 4)]:
        use = x[:, 3] > 0 if key == "full" else np.ones(len(x), dtype=bool)
        use[:original_count] = True
        bundle[key] = HistGradientBoostingClassifier(
            max_iter=100, random_state=42, l2_regularization=1).fit(
                x[use, start:], y[use], sample_weight=None if weights is None else weights[use])
    tmp = MODEL.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(bundle, protocol=5))
    tmp.replace(MODEL)
    load_fusion.cache_clear()


def evaluate(X, meta, split):
    scores = {r[0]: r[9] for r in meta}
    models = {"clean": load_clean(), "fusion": load_fusion()}
    report = {"split": split, "train": models["fusion"].bundle["counts"], "groups": {}}
    for src, features, labels, files, snr in datasets(X, meta, split):
        for missing in ([True] if src == "java" else [False, True]):
            x = features.copy()
            if missing:
                x[:, 2:4] = [-1, 0]
            group = src + ("_missing" if missing else "_full")
            rows = [dict(truth=t, snr=s) for t, s in zip(labels, snr)]
            stats = report["groups"][group] = {}
            for name, analyzer in models.items():
                for row, path, (_, dec) in zip(rows, files, analyzer.batch(x, missing)):
                    if scores.get(path) is not None:
                        guard_short(dec, scores[path])
                    row[name] = dec["family"]
                    row[name+"_reason"] = dec["reason"]
                stats[name] = measure(rows, name)
                stats[name]["by_family"] = {
                    t: measure([r for r in rows if r["truth"] == t], name)
                    for t in sorted(set(labels))}
            print(group, [(v["hit"], v["correct"], v["false_accept"], v["review"])
                          for v in stats.values()])
    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/fusion_{split}.json").write_text(json.dumps(report, indent=2), "utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--annotations", type=Path, help="Additional verified training CSV")
    args = parser.parse_args()
    with np.load(CACHE) as z, threadpool_limits(limits=1):
        if z["names"].tolist() != list(FEATURE_NAMES):
            raise ValueError("Unexpected feature schema")
        X, meta = z["X"], json.loads(str(z["meta"]))
        if not args.test:
            fit(X, meta, args.annotations)
        evaluate(X, meta, "test" if args.test else "validation")
