"""构建双路神经表征数据集（谱图 + lag 剖面）→ artifacts/repr_v1.npz。

用法：
    python -m newsig.scripts.build_repr --out newsig/artifacts/repr_v1.npz --workers 12
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


def main():
    from ..data import repr as repr_data

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ARTIFACTS / "repr_v1.npz"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--n-unseen", type=int, default=15)
    ap.add_argument("--seed", type=int, default=20261214)
    a = ap.parse_args()
    t0 = time.time()
    st = repr_data.build(a.out, n_unseen=a.n_unseen, workers=a.workers, seed=a.seed)
    st["elapsed_s"] = round(time.time() - t0, 1)
    print(json.dumps(st, ensure_ascii=False))


if __name__ == "__main__":
    main()
