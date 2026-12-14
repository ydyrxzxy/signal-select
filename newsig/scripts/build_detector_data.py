"""构建学习式检测器数据集（多信号混合谱图 + 框标签）→ artifacts/detector_v1.npz。"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


def main():
    from ..data import detector_data

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ARTIFACTS / "detector_v1.npz"))
    ap.add_argument("--n-train", type=int, default=240)
    ap.add_argument("--n-val", type=int, default=60)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--img-size", type=int, default=96)
    a = ap.parse_args()
    t0 = time.time()
    st = detector_data.build(a.out, n_train=a.n_train, n_val=a.n_val, workers=a.workers,
                             img_size=a.img_size)
    st["elapsed_s"] = round(time.time() - t0, 1)
    print(json.dumps(st, ensure_ascii=False))


if __name__ == "__main__":
    main()
