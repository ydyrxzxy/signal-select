"""学习式检测器数据集：多信号混合的谱图 + 框标签（设计 §4）。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..features.spectrogram import stft_image
from . import multisig

MAX_BOXES = 4


def _task(args):
    seed, img_size = args
    rng = np.random.default_rng(int(seed))
    mix = multisig.make_mixture(rng, max_signals=3)
    img = stft_image(mix["iq"], mix["fs_hz"], (img_size, img_size))
    b = multisig.boxes_to_xyxy(mix["boxes"], img_size)
    boxes = np.zeros((MAX_BOXES, 4), np.float32)
    mask = np.zeros(MAX_BOXES, bool)
    k = min(len(b), MAX_BOXES)
    boxes[:k] = b[:k]
    mask[:k] = True
    return img, boxes, mask, mix["group"]


def build(out_path, *, n_train: int = 360, n_val: int = 80,
          workers: int = 12, seed: int = 11, img_size: int = 96) -> dict:
    from multiprocessing import Pool

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tasks_all = [("train", i, seed * 100000 + i) for i in range(n_train)]
    tasks_all += [("val", i, seed * 100000 + 900000 + i) for i in range(n_val)]
    res = {"train": ([], [], [], []), "val": ([], [], [], [])}
    with Pool(workers) as pool:
        for k, (split, _, _), r in zip(range(len(tasks_all)), tasks_all,
                                       pool.imap(_task, [(t[2], img_size) for t in tasks_all], chunksize=4)):
            img, boxes, mask, group = r
            res[split][0].append(img)
            res[split][1].append(boxes)
            res[split][2].append(mask)
            res[split][3].append(group)
    arrays = {}
    for split, (xs, bs, ms, gs) in res.items():
        arrays[f"X_{split}"] = np.stack(xs).astype(np.float16)
        arrays[f"boxes_{split}"] = np.stack(bs)
        arrays[f"mask_{split}"] = np.stack(ms)
    np.savez_compressed(out, **arrays)
    return {"path": str(out), "n_train": n_train, "n_val": n_val, "img_size": img_size}
