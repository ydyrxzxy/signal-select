"""评测检测器（多信号混合验证折）→ reports/detector_eval.md/json。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..models import detector as det

from ..config import ARTIFACTS, REPORTS, DetectorConfig


def evaluate(model_path: str, data_path: str, out_prefix: str | None = None, *,
             thr: float = 0.3, img_size: int = 96) -> dict:
    model, meta = det.load_detector(model_path)
    d = np.load(data_path, allow_pickle=False)
    Xv = np.asarray(d["X_val"], np.float32)
    boxv = np.asarray(d["boxes_val"], np.float32)
    maskv = np.asarray(d["mask_val"]).astype(bool)
    preds, gts = [], []
    with torch.no_grad():
        for i in range(len(Xv)):
            out = model(torch.from_numpy(Xv[i][None, None]))
            hm = torch.sigmoid(out["hm"][0].squeeze(0)).numpy()
            pb = det.decode_boxes(hm,
                                  out["wh"][0].permute(1, 2, 0).numpy(),
                                  out["off"][0].permute(1, 2, 0).numpy(),
                                  stride=img_size // out["hm"].shape[-1],
                                  topk=20, thr=thr)
            preds.append([[p[0], p[1], p[2], p[3], p[4]] for p in pb])
            gts.append([[float(b[0]), float(b[1]), float(b[2]), float(b[3])] for b in boxv[i][maskv[i]]])
    mp = det.detection_map(preds, gts)
    res = {"n_val": int(len(Xv)), "thr": thr, **mp,
           "avg_pred_boxes": round(float(np.mean([len(p) for p in preds])), 3),
           "avg_gt_boxes": round(float(np.mean([len(g) for g in gts])), 3)}
    if out_prefix:
        p = Path(out_prefix)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        lines = [f"# 检测器评测（val n={res['n_val']}，thr={thr}）", "",
                 f"- mAP@0.50：{res.get('mAP@0.50')}",
                 f"- mAP@0.75：{res.get('mAP@0.75')}",
                 f"- 平均预测框数：{res['avg_pred_boxes']}，平均真值框数：{res['avg_gt_boxes']}"]
        p.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    return res


if __name__ == "__main__":
    cfg = DetectorConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ARTIFACTS / "detector_v1.pt"))
    ap.add_argument("--data", default=str(ARTIFACTS / "detector_v3.npz"))
    ap.add_argument("--out", default=str(REPORTS / "detector_v1"))
    ap.add_argument("--thr", type=float, default=cfg.score_thr)
    a = ap.parse_args()
    print(json.dumps(evaluate(a.model, a.data, a.out, thr=a.thr), ensure_ascii=False, indent=1))
