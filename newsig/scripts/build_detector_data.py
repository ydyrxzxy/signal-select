"""构建学习式检测器数据集（多信号混合谱图 + 框标签）→ artifacts/detector_v1.npz。"""
from __future__ import annotations

import argparse
import json
import time

from ..config import ARTIFACTS, DetectorConfig
from ..features.spectrogram import parse_img_shape


def main():
    from ..data import detector_data

    cfg = DetectorConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ARTIFACTS / "detector_v4.npz"))
    ap.add_argument("--n-train", type=int, default=cfg.n_train)
    ap.add_argument("--n-val", type=int, default=cfg.n_val)
    ap.add_argument("--n-test", type=int, default=cfg.n_test,
                    help="独立测试折混合样本数（不参与训练/选模，用于无偏泛化评估）")
    ap.add_argument("--workers", type=int, default=cfg.workers)
    ap.add_argument("--img-size", "--img-shape", dest="img_shape", type=str,
                    default="x".join(map(str, cfg.img_shape)),
                    help="谱图形状：96 或 '192x96'（H=频率轴像素，W=时间轴像素）")
    a = ap.parse_args()
    shape = parse_img_shape(a.img_shape)
    t0 = time.time()
    st = detector_data.build(a.out, n_train=a.n_train, n_val=a.n_val, n_test=a.n_test,
                             workers=a.workers,
                             img_size=shape)
    st["elapsed_s"] = round(time.time() - t0, 1)
    print(json.dumps(st, ensure_ascii=False))


if __name__ == "__main__":
    main()
