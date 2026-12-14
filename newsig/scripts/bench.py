"""基准测试：单条延迟与批量吞吐（设计 §9 性能目标：CPU 130–150 ms/条，GPU ~16 ms）。

用法：python -m newsig.scripts.bench --n 6
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from ..data import synth
from ..pipeline import analyze


def bench(n_per_family: int = 4, families=("entel_fm", "starlink", "gsm", "qpsk_wide"),
          snr: float = -5.0, seed: int = 20261216) -> dict:
    rng = np.random.default_rng(seed)
    rows = []
    for fam in families:
        for _ in range(int(n_per_family)):
            rec = synth.make_record(fam, snr, rng)
            t0 = time.time()
            r = analyze(rec["iq"], rec["fs_hz"], rec["fc_hz"])
            dt = time.time() - t0
            rows.append({"family": fam, "fs_hz": rec["fs_hz"], "n": int(len(rec["iq"])),
                         "elapsed_s": round(dt, 3), "is_high_value": bool(r["is_high_value"]),
                         "reason": r.get("reason")})
    per_fam = {}
    for fam in families:
        v = [r["elapsed_s"] for r in rows if r["family"] == fam]
        if v:
            per_fam[fam] = {"n": len(v), "mean_s": round(float(np.mean(v)), 3),
                            "max_s": round(float(np.max(v)), 3)}
    res = {"snr": snr, "per_family": per_fam,
           "mean_s": round(float(np.mean([r["elapsed_s"] for r in rows])), 3),
           "rows": rows}
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--snr", type=float, default=-5.0)
    a = ap.parse_args()
    print(json.dumps(bench(a.n, snr=a.snr), ensure_ascii=False, indent=1))
