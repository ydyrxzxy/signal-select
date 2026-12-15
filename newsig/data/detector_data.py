"""学习式检测器数据集：多信号混合的谱图 + 框标签（设计 §4）。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..features.spectrogram import img_shape as _img_shape, stft_image
from . import multisig

MAX_BOXES = 4


def _task(args):
    seed, img_size = args
    rng = np.random.default_rng(int(seed))
    mix = multisig.make_mixture(rng, max_signals=3)
    shape = _img_shape(img_size)
    img = stft_image(mix["iq"], mix["fs_hz"], shape)
    b = multisig.boxes_to_xyxy(mix["boxes"], shape)
    boxes = np.zeros((MAX_BOXES, 4), np.float32)
    mask = np.zeros(MAX_BOXES, bool)
    k = min(len(b), MAX_BOXES)
    boxes[:k] = b[:k]
    mask[:k] = True
    return img, boxes, mask, mix["group"]


def build(out_path, *, n_train: int = 360, n_val: int = 80, n_test: int = 0,
          workers: int = 12, seed: int = 11,
          img_size: int | tuple[int, int] = 96) -> dict:
    from multiprocessing import Pool

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    shape = _img_shape(img_size)
    tasks_all = [("train", i, seed * 100000 + i) for i in range(n_train)]
    tasks_all += [("val", i, seed * 100000 + 900000 + i) for i in range(n_val)]
    tasks_all += [("test", i, seed * 100000 + 1900000 + i) for i in range(n_test)]
    res = {split: ([], [], [], []) for split in {t[0] for t in tasks_all}}
    with Pool(workers) as pool:
        for k, (split, _, _), r in zip(range(len(tasks_all)), tasks_all,
                                       pool.imap(_task, [(t[2], shape) for t in tasks_all], chunksize=4)):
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
    arrays["img_shape"] = np.asarray(shape, np.int32)
    np.savez_compressed(out, **arrays)
    return {"path": str(out), "n_train": n_train, "n_val": n_val, "n_test": n_test,
            "img_size": img_size, "img_shape": list(shape)}
