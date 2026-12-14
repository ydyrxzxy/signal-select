"""双路神经表征数据集（设计 §5.1）：2D 谱图 + 1D CP lag 剖面 + 族/参数标签。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..features.lagprofile import lag_profile
from ..features.spectrogram import stft_image
from . import synth

REPR_DEFAULT_N_PER = {
    "entel_fm": 45, "fm_voice": 45, "fm_broadcast": 45, "starlink": 24,
    "gsm": 45, "wifi": 45, "tone": 30, "noise": 30, "qpsk_wide": 20,
}
UNSEEN = ["chirp", "ppm_burst", "gfsk_hop"]
SNRS = (0.0, -5.0, -10.0, -15.0)


def default_tasks(n_per: dict | None = None, n_unseen: int = 15,
                  snrs=SNRS, seed: int = 20261214) -> list[tuple]:
    n_per = dict(n_per or REPR_DEFAULT_N_PER)
    tasks: list[tuple] = []
    i = 0
    for fam, n in n_per.items():
        for snr in snrs:
            for _ in range(int(n)):
                tasks.append((fam, float(snr), seed * 100000 + i))
                i += 1
    for fam in UNSEEN:
        for snr in snrs:
            for _ in range(int(n_unseen)):
                tasks.append((fam, float(snr), seed * 100000 + i))
                i += 1
    return tasks


def _task(args):
    fam, snr, seed, spec_shape, lag_bins = args
    rng = np.random.default_rng(int(seed))
    rec = synth.make_record(fam, float(snr), rng)
    spec = stft_image(rec["iq"], rec["fs_hz"], spec_shape)
    lag = lag_profile(rec["iq"], rec["fs_hz"], lag_bins)
    p = rec.get("params") or {}
    cp = float(p.get("cp_frac", 0.0)) if fam in ("starlink", "wifi") else 0.0
    scs = float(p.get("scs_hz", 0.0)) if fam in ("starlink", "wifi") else 0.0
    bw = float(rec.get("bw_hz") or 0.0)
    return (spec.astype(np.float16), lag.astype(np.float32), fam, float(snr), int(seed),
            cp, bw, scs)


def build(out_path, *, n_per=None, n_unseen: int = 15, workers: int = 12,
          seed: int = 20261214, spec_shape=(96, 96), lag_bins: int = 64) -> dict:
    from multiprocessing import Pool

    tasks = default_tasks(n_per=n_per, n_unseen=n_unseen, seed=seed)
    args = [(f, snr, sd, tuple(spec_shape), int(lag_bins)) for f, snr, sd in tasks]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(_task, args, chunksize=4)):
            rows.append(r)
            if (k + 1) % 100 == 0:
                print(f"  {k + 1}/{len(tasks)}", flush=True)
    np.savez_compressed(
        out,
        spec=np.stack([r[0] for r in rows]),
        lag=np.stack([r[1] for r in rows]),
        y=np.array([r[2] for r in rows]),
        snr=np.array([r[3] for r in rows], np.float32),
        seed=np.array([r[4] for r in rows], np.int64),
        cp_frac=np.array([r[5] for r in rows], np.float32),
        bw_hz=np.array([r[6] for r in rows], np.float32),
        scs_hz=np.array([r[7] for r in rows], np.float32),
    )
    return {"path": str(out), "n": len(rows)}
