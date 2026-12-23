"""Verify the screening-civil-iq-20261208 release and extract features without executing external code."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from newsig.features.hv9 import FEATURE_NAMES, extract_hv9, vector
from newsig.hv9.clean import short_score

CACHE = Path(__file__).resolve().parents[1] / "artifacts" / "cleaning.npz"


def manifest(root):
    rows = {}
    for path in (root / "MenSAD").rglob("dataset.json"):
        for r in json.loads(path.read_text("utf-8-sig"))["records"]:
            name = f"MenSAD/{path.parent.parent.name}/{path.parent.name}/{r['file']}"
            rows[name] = ("unseen" if r["family"].startswith("unseen_") else "civil",
                          r["split"], r["family"], r["fs_hz"], r["fc_hz"], r["snr_db"],
                          str(r["seed_key"]))
    for path in (root / "Java-Starlink").glob("*.csv"):
        with path.open(encoding="utf-8-sig") as stream:
            for r in csv.DictReader(stream):
                rows["Java-Starlink/" + r["path"]] = (
                    "java", r["split"], r["waveform"], float(r["fs_hz"]), None,
                    float(r["snr_db"]), r["source_seed"])
    return rows


def extract(task):
    archive, name, row = task
    with zipfile.ZipFile(archive) as z:
        iq = loadmat(io.BytesIO(z.read(name)), variable_names=["iq"])["iq"].ravel()
    source, split, family, fs, fc, snr, seed = row
    x = vector(extract_hv9(iq, fs, fc)["feats"])
    score = short_score(iq) if iq.size < .02*fs else None
    return x, (name, source, split, family, fs, fc, snr, seed,
               hashlib.sha256(iq.tobytes()).hexdigest(), score)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("archives", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    rows = manifest(args.root)
    tasks, missing, verified = [], [], []
    for item in json.loads((args.root / "下载清单.json").read_text("utf-8-sig")):
        path = args.archives / item["name"]
        if not path.exists() and path.name.startswith("java-starlink-train-"):
            missing.append(path.name)
            continue
        with path.open("rb") as f:
            digest = hashlib.sha256()
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
            if digest.hexdigest() != item["sha256"]:
                raise ValueError(path)
        verified.append(path.name)
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if name.endswith(".mat"):
                    tasks.append((path, name, rows.pop(name)))
    if any(r[:2] != ("java", "train") for r in rows.values()) or not tasks:
        raise ValueError("Incomplete release")
    print(len(tasks), missing, flush=True)
    result = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, item in enumerate(pool.map(extract, tasks), 1):
            result.append(item)
            if i % 100 == 0:
                print(i, flush=True)
    features, meta = zip(*result)
    splits = {}
    for name, source, split, family, fs, fc, snr, seed, digest, score in meta:
        for key in (digest, ("java" if source == "java" else "civil", seed)):
            if splits.setdefault(key, split) != split:
                raise ValueError(f"cross-split duplicate: {name}")
    CACHE.parent.mkdir(exist_ok=True)
    np.savez_compressed(CACHE, X=features, meta=json.dumps(meta), names=FEATURE_NAMES,
                        verified=verified, missing=missing)


if __name__ == "__main__":
    main()
