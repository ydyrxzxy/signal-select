"""训练 CenterNetLite 检测器（多信号谱图定位）→ artifacts/detector_v1.pt。

用法：python -m newsig.scripts.train_detector --data newsig/artifacts/detector_v1.npz --epochs 10
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..models import detector as det

from ..config import ARTIFACTS, DetectorConfig


def _batch_targets(boxes: np.ndarray, mask: np.ndarray, img_size: int) -> dict:
    b = np.zeros((len(boxes), img_size // 4, img_size // 4), np.float32)
    wh = np.zeros((len(boxes), img_size // 4, img_size // 4, 2), np.float32)
    off = np.zeros((len(boxes), img_size // 4, img_size // 4, 2), np.float32)
    m = np.zeros((len(boxes), img_size // 4, img_size // 4), np.float32)
    for i in range(len(boxes)):
        t = det.encode_targets([boxes[i][mask[i].astype(bool)]], img_size)
        b[i], wh[i], off[i], m[i] = t["hm"], t["wh"], t["off"], t["mask"]
    return {"hm": torch.from_numpy(b), "wh": torch.from_numpy(wh),
            "off": torch.from_numpy(off), "mask": torch.from_numpy(m)}


def train(data_path: str, out_dir: str | None = None, *, epochs: int = 10, lr: float = 1e-3,
          batch_size: int = 16, seed: int = 0, img_size: int = 96) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    d = np.load(data_path, allow_pickle=False)
    X = np.asarray(d["X_train"], np.float32)
    boxes = np.asarray(d["boxes_train"], np.float32)
    mask = np.asarray(d["mask_train"]).astype(bool)
    Xv = np.asarray(d["X_val"], np.float32)
    boxv = np.asarray(d["boxes_val"], np.float32)
    maskv = np.asarray(d["mask_val"]).astype(bool)
    model = det.CenterNetLite()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    t0 = time.time()
    history = []
    for ep in range(int(epochs)):
        model.train()
        perm = np.random.permutation(len(X))
        tot, n = 0.0, 0
        for i in range(0, len(perm), batch_size):
            ids = perm[i:i + batch_size]
            tg = _batch_targets(boxes[ids], mask[ids], img_size)
            xs = torch.from_numpy(X[ids][:, None])
            out = model(xs)
            loss = det.det_loss(out, tg)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(ids)
            n += len(ids)
        # 验证 mAP（用 gt 框数量 >0 的样本）
        model.eval()
        preds, gts = [], []
        with torch.no_grad():
            for i in range(len(Xv)):
                out = model(torch.from_numpy(Xv[i][None, None]))
                hm = torch.sigmoid(out["hm"][0].squeeze(0)).numpy()
                pb = det.decode_boxes(hm,
                                      out["wh"][0].permute(1, 2, 0).numpy(),
                                      out["off"][0].permute(1, 2, 0).numpy(),
                                      stride=img_size // out["hm"].shape[-1],
                                      topk=20, thr=0.3)
                preds.append([[p[0], p[1], p[2], p[3], p[4]] for p in pb])
                gts.append([[float(b[0]), float(b[1]), float(b[2]), float(b[3])] for b in boxv[i][maskv[i]]])
        mp = det.detection_map(preds, gts)
        history.append({"epoch": ep + 1, "loss": round(tot / max(n, 1), 4), **mp})
        print(json.dumps(history[-1], ensure_ascii=False), flush=True)
    out = Path(out_dir) if out_dir else ARTIFACTS
    out.mkdir(parents=True, exist_ok=True)
    meta = {"epochs": epochs, "img_size": img_size, "history": history,
            "mAP@0.50": history[-1].get("mAP@0.50"), "mAP@0.75": history[-1].get("mAP@0.75")}
    path = det.save_detector(model, out / "detector_v1.pt", meta=meta)
    (out / "detector_train_stats.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"path": path, **{k: meta[k] for k in ("mAP@0.50", "mAP@0.75", "epochs")},
            "elapsed_s": round(time.time() - t0, 1)}


if __name__ == "__main__":
    cfg = DetectorConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ARTIFACTS / "detector_v3.npz"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=cfg.epochs)
    ap.add_argument("--lr", type=float, default=cfg.lr)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(json.dumps(train(a.data, a.out, epochs=a.epochs, lr=a.lr, seed=a.seed), ensure_ascii=False, indent=1))
