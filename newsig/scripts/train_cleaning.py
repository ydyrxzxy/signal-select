"""Train only on train partitions. Evaluate frozen candidates on a separate invocation."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .import_cleaning import CACHE, FEATURE_NAMES
from .train_hv9 import load_cache, concat_caches
from ..hv9.clean import BUNDLE, signature, load_clean, guard_short
from ..taxonomy import HV9_HV_CLASSES


def standard(split):
    folder = CACHE.parent / "hv9_feats"
    key = "val" if split == "validation" else split
    return concat_caches([load_cache(folder / f"hv9_{key}{suffix}.npz")
                          for suffix in ("", "_cap")])


def train(X, meta):
    d = standard("train")
    ix = [i for i, r in enumerate(meta) if r[2] == "train"]
    x = np.vstack([d["X"], X[ix]])
    y = np.array(d["family"] + [meta[i][3] for i in ix])
    pos = np.isin(y, HV9_HV_CLASSES)
    forest = ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=1)
    bundle = dict(signature=signature(), threshold=.70, veto=.10,
                  forest=forest.fit(x[:, 4:], y), n_train=len(y))
    for key, data in (("gate", x), ("binary", x[:, 4:])):
        bundle[key] = HistGradientBoostingClassifier(max_iter=100, random_state=42).fit(data, pos)
    tmp = BUNDLE.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(bundle, protocol=5))
    tmp.replace(BUNDLE)
    load_clean.cache_clear()


def datasets(X, meta, split):
    d = standard(split)
    yield "hv9", d["X"], d["family"], d["file"], d["snr_db"]
    for source in ("civil", "java", "unseen"):
        ix = [i for i, r in enumerate(meta) if r[1] == source and r[2] == split]
        if ix:
            yield (source, X[ix], *([meta[i][k] for i in ix] for k in (3, 0, 6)))


def measure(rows, key):
    pos = [r for r in rows if r["truth"] in HV9_HV_CLASSES]
    neg = [r for r in rows if r["truth"] not in HV9_HV_CLASSES]
    hits = [r for r in pos if r[key]]
    return dict(positive=len(pos), negative=len(neg), hit=len(hits),
                correct=sum(r[key] == r["truth"] for r in hits),
                false_accept=sum(bool(r[key]) for r in neg),
                review=sum(r[key+"_reason"] in ("unknown_signal", "evidence_insufficient")
                           for r in rows))


def evaluate(X, meta, split):
    an = load_clean()
    scores = {r[0]: r[9] for r in meta}
    summary, details = {}, []
    for source, features, labels, files, snr in datasets(X, meta, split):
        for missing in ([True] if source == "java" else [False, True]):
            x = features.copy()
            if missing:
                x[:, 2:4] = [-1, 0]
            group = source + ("_missing" if missing else "_full")
            rows = []
            old = an.model.proba(x)
            for i, (_, new) in enumerate(an.batch(x, missing)):
                score = scores.get(files[i])
                if score is not None:
                    guard_short(new, score)
                base = an.decide(dict(zip(an.classes, old[i])), fs_hz=x[i, 0]*1e6,
                                 fc_hz=None if missing else x[i, 2]*1e6)
                rows.append(dict(group=group, file=str(files[i]).replace(chr(92), "/").split("/")[-1],
                                 truth=labels[i], snr=snr[i], baseline=base["family"],
                                 baseline_reason=base["reason"], candidate=new["family"],
                                 candidate_reason=new["reason"], score=new["p_hv"],
                                 gate=round(new["gate_score"], 6)))
            details.extend(rows)
            summary[group] = {key: measure(rows, key) for key in ("baseline", "candidate")}
            print(group, summary[group])
    return summary, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="evaluate saved model without fitting")
    args = parser.parse_args()
    with np.load(CACHE) as data:
        if data["names"].tolist() != list(FEATURE_NAMES):
            raise ValueError("Feature schema mismatch")
        X, meta = data["X"], json.loads(str(data["meta"]))
        info = dict(verified=data["verified"].tolist(), missing=data["missing"].tolist())
    split = "test" if args.test else "validation"
    with threadpool_limits(limits=1):
        if not args.test:
            train(X, meta)
        info["summary"], rows = evaluate(X, meta, split)
    out = Path("reports")
    out.mkdir(exist_ok=True)
    (out / f"cleaning_{split}.json").write_text(json.dumps(info, indent=2), "utf-8")
    (CACHE.parent / f"cleaning_{split}.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows), "utf-8")


if __name__ == "__main__":
    main()
