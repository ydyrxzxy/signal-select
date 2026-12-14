"""并行生成合成训练/校准数据（直接抽特征存 npz）。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..features import base as feat_base
from . import synth

KNOWN = ["entel_fm", "fm_voice", "fm_broadcast", "starlink", "gsm", "wifi", "tone", "noise", "qpsk_wide"]
UNSEEN = ["chirp", "ppm_burst", "gfsk_hop"]

DEFAULT_N_PER = {
    "entel_fm": 100, "fm_voice": 100, "fm_broadcast": 100, "starlink": 90,
    "gsm": 100, "wifi": 100, "tone": 80, "noise": 60, "qpsk_wide": 40,
}

def _task(args):
    fam, snr, seed, weighted = args
    rng = np.random.default_rng(int(seed))
    rec = synth.make_record(fam, float(snr), rng)
    ex = feat_base.extract(rec["iq"], rec["fs_hz"], rec["fc_hz"], weighted=bool(weighted))
    return feat_base.vector(ex["feats"]).astype(np.float32), fam, float(snr), int(seed)


def default_tasks(n_per: dict | None = None, n_unseen: int = 40,
                  snrs=(0.0, -5.0, -10.0, -15.0), seed: int = 20261214,
                  weighted: bool = False) -> list[tuple]:
    n_per = dict(n_per or DEFAULT_N_PER)
    tasks: list[tuple] = []
    i = 0
    for fam, n in n_per.items():
        for snr in snrs:
            for _ in range(int(n)):
                tasks.append((fam, float(snr), seed * 100000 + i, bool(weighted)))
                i += 1
    for fam in UNSEEN:
        for snr in snrs:
            for _ in range(int(n_unseen)):
                tasks.append((fam, float(snr), seed * 100000 + i, bool(weighted)))
                i += 1
    return tasks


def build(out_path, *, n_per=None, n_unseen: int = 40, workers: int = 12,
          seed: int = 20261214, snrs=(0.0, -5.0, -10.0, -15.0),
          weighted: bool = False) -> dict:
    from multiprocessing import Pool

    tasks = default_tasks(n_per=n_per, n_unseen=n_unseen, snrs=snrs, seed=seed,
                          weighted=weighted)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(_task, tasks, chunksize=4)):
            rows.append(r)
            if (k + 1) % 100 == 0:
                print(f"  {k+1}/{len(tasks)}", flush=True)
    X = np.stack([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    snr = np.array([r[2] for r in rows], np.float32)
    seeds = np.array([r[3] for r in rows], np.int64)
    np.savez_compressed(out, X=X, y=y, snr=snr, seed=seeds,
                        weighted=np.array(bool(weighted)))
    return {"path": str(out), "n": len(rows), "weighted": bool(weighted),
            "classes": sorted(set(y.tolist()))}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "artifacts" / "train_v1.npz"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--weighted", action="store_true",
                    help="使用 v2 梳状特征（多段加权+多谐波）；训练时需与运行时口径一致")
    args = ap.parse_args()
    print(build(args.out, workers=args.workers, weighted=args.weighted))
