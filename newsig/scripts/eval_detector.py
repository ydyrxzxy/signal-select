"""评测检测器（多信号混合验证折）→ reports/detector_eval.md/json。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..features.spectrogram import img_shape as _img_shape
from ..models import detector as det

from ..config import ARTIFACTS, REPORTS, DetectorConfig


def evaluate(model_path: str, data_path: str, out_prefix: str | None = None, *,
             thr: float = 0.3, img_size: int | tuple[int, int] | None = None,
             split: str = "val", thrs: tuple[float, ...] | None = None) -> dict:
    model, meta = det.load_detector(model_path)
    d = np.load(data_path, allow_pickle=False)
    if "img_shape" in d.files:
        shape = tuple(int(v) for v in np.asarray(d["img_shape"]).reshape(-1))
    elif img_size is not None:
        shape = _img_shape(img_size)
    else:
        shape = _img_shape(meta.get("img_shape") or meta.get("img_size") or 96)
    n_freq, n_time = shape
    Xv = np.asarray(d[f"X_{split}"], np.float32)
    boxv = np.asarray(d[f"boxes_{split}"], np.float32)
    maskv = np.asarray(d[f"mask_{split}"]).astype(bool)
    gts = [[[float(b[0]), float(b[1]), float(b[2]), float(b[3])] for b in boxv[i][maskv[i]]]
           for i in range(len(boxv))]
    outs = []
    with torch.no_grad():
        for i in range(len(Xv)):
            out = model(torch.from_numpy(Xv[i][None, None]))
            hm = torch.sigmoid(out["hm"][0].squeeze(0)).numpy()
            outs.append((hm, out["wh"][0].permute(1, 2, 0).numpy(),
                         out["off"][0].permute(1, 2, 0).numpy()))

    def _score(t: float) -> tuple[dict, float]:
        preds = []
        for hm, wh, off in outs:
            pb = det.decode_boxes(hm, wh, off, stride=n_time // hm.shape[-1], topk=20, thr=t)
            preds.append([[p[0], p[1], p[2], p[3], p[4]] for p in pb])
        return det.detection_map(preds, gts), round(float(np.mean([len(p) for p in preds])), 3)

    mp, avg_pred = _score(float(thr))
    res = {"n_val": int(len(Xv)), "split": split, "thr": thr, "img_shape": list(shape), **mp,
           "avg_pred_boxes": avg_pred,
           "avg_gt_boxes": round(float(np.mean([len(g) for g in gts])), 3)}
    sweep = {}
    for t in (thrs or ()):
        if abs(float(t) - float(thr)) < 1e-12:
            sweep[f"{t:g}"] = {"mAP@0.50": res.get("mAP@0.50"), "mAP@0.75": res.get("mAP@0.75"),
                               "avg_pred_boxes": avg_pred}
            continue
        smp, sp = _score(float(t))
        sweep[f"{t:g}"] = {"mAP@0.50": smp.get("mAP@0.50"), "mAP@0.75": smp.get("mAP@0.75"),
                           "avg_pred_boxes": sp}
    if sweep:
        res["sweep"] = sweep
    if out_prefix:
        p = Path(out_prefix)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        lines = [f"# 检测器评测（{split} n={res['n_val']}，thr={thr}）", "",
                 f"- mAP@0.50：{res.get('mAP@0.50')}",
                 f"- mAP@0.75：{res.get('mAP@0.75')}",
                 f"- 平均预测框数：{res['avg_pred_boxes']}，平均真值框数：{res['avg_gt_boxes']}",
                 f"- 谱图形状：{shape}；模型 best_epoch：{meta.get('best_epoch')}，"
                 f"epochs：{meta.get('epochs')}"]
        if sweep:
            lines += ["", "| thr | mAP@0.50 | mAP@0.75 | 平均预测框 |", "|---|---|---|---|"]
            lines += [f"| {t} | {v['mAP@0.50']} | {v['mAP@0.75']} | {v['avg_pred_boxes']} |"
                      for t, v in sweep.items()]
        p.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    return res


if __name__ == "__main__":
    cfg = DetectorConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ARTIFACTS / "detector_v1.pt"))
    ap.add_argument("--data", default=str(cfg.data_path))
    ap.add_argument("--out", default=str(REPORTS / "detector_v1"))
    ap.add_argument("--thr", type=float, default=cfg.score_thr)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--thrs", default=None,
                    help="逗号分隔的附加阈值扫描，如 0.05,0.1,0.2（写入报告 sweep 表）")
    a = ap.parse_args()
    thrs = tuple(float(x) for x in a.thrs.split(",")) if a.thrs else None
    print(json.dumps(evaluate(a.model, a.data, a.out, thr=a.thr, split=a.split, thrs=thrs),
                     ensure_ascii=False, indent=1))
