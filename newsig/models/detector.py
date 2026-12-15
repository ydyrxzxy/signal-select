"""学习式时频检测器（设计 §4）：CenterNet-lite（热图 + 宽高 + 偏移），
输入单通道谱图（默认 96×96，可矩形 (n_freq, n_time)），输出事件框（时间×频率）。

仅在安装 torch 时可用（models/__init__ 不导入本模块）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..features.spectrogram import img_shape as _img_shape, stft_image

__all__ = ["CenterNetLite", "encode_targets", "det_loss", "decode_boxes", "boxes_iou",
           "detection_map", "detect_boxes", "save_detector", "load_detector"]


def gaussian_radius(h: float, w: float, min_overlap: float = 0.7) -> float:
    a1, b1, c1 = 1, (h + w), w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + np.sqrt(max(b1 ** 2 - 4 * a1 * c1, 0))) / 2
    a2, b2, c2 = 4, 2 * (h + w), (1 - min_overlap) * w * h
    r2 = (b2 + np.sqrt(max(b2 ** 2 - 4 * a2 * c2, 0))) / 2
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (h + w), (min_overlap - 1) * w * h
    r3 = (b3 + np.sqrt(max(b3 ** 2 - 4 * a3 * c3, 0))) / 2
    return float(max(min(r1, r2, r3), 1.0))


def draw_gaussian(hm: np.ndarray, cx: float, cy: float, radius: float, k: float = 1.0) -> None:
    h, w = hm.shape
    r = int(max(1, round(float(radius))))
    sigma = (2 * r + 1) / 6.0
    xs = np.arange(int(cx) - r, int(cx) + r + 1, dtype=np.float64)
    ys = np.arange(int(cy) - r, int(cy) + r + 1, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)  # 2D，形状 (2r+1, 2r+1)
    g = np.exp(-((gx - float(cx)) ** 2 + (gy - float(cy)) ** 2) / (2 * sigma * sigma))
    g = np.clip(g, 0, 1) * float(k)
    gx_i = gx.astype(np.int32)
    gy_i = gy.astype(np.int32)
    mask = (gx_i >= 0) & (gx_i < w) & (gy_i >= 0) & (gy_i < h)
    if not mask.any():
        return
    yy, xx, gg = gy_i[mask], gx_i[mask], g[mask]
    hm[yy, xx] = np.maximum(hm[yy, xx], gg)
    # 关键点中心必须精确等于 k（=1.0），否则 focal_loss 的 pos（gt>=1）恒为空
    ix, iy = int(cx), int(cy)
    if 0 <= ix < w and 0 <= iy < h:
        hm[iy, ix] = max(hm[iy, ix], float(k))


def encode_targets(boxes: list[np.ndarray], img_size: int | tuple[int, int],
                   stride: int = 4) -> dict:
    """boxes: [(k,4) xyxy 像素]，输出 hm(Gh,Gw) / wh(Gh,Gw,2) / off(Gh,Gw,2) / mask(Gh,Gw)。

    img_size 支持方形边长或 ``(n_freq, n_time)``；输出网格 Gh=H//stride、Gw=W//stride。
    """
    n_freq, n_time = _img_shape(img_size)
    out_h, out_w = n_freq // stride, n_time // stride
    hm = np.zeros((out_h, out_w), np.float32)
    wh = np.zeros((out_h, out_w, 2), np.float32)
    off = np.zeros((out_h, out_w, 2), np.float32)
    mask = np.zeros((out_h, out_w), np.float32)
    for bx in boxes:
        for x0, y0, x1, y1 in bx:
            w, h = (x1 - x0) / stride, (y1 - y0) / stride
            if w <= 0 or h <= 0:
                continue
            cx, cy = ((x0 + x1) / 2) / stride, ((y0 + y1) / 2) / stride
            r = gaussian_radius(h, w)
            draw_gaussian(hm, cx, cy, max(1.0, r))
            ix, iy = int(cx), int(cy)
            if 0 <= ix < out_w and 0 <= iy < out_h:
                wh[iy, ix] = (w, h)
                off[iy, ix] = (cx - ix, cy - iy)
                mask[iy, ix] = 1.0
    return {"hm": hm, "wh": wh, "off": off, "mask": mask}


class CenterNetLite(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 48, 3, stride=1, padding=1), nn.BatchNorm2d(48), nn.ReLU(inplace=True),
        )
        self.hm_head = nn.Sequential(nn.Conv2d(48, 48, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(48, 1, 1))
        self.wh_head = nn.Sequential(nn.Conv2d(48, 48, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(48, 2, 1))
        self.off_head = nn.Sequential(nn.Conv2d(48, 48, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(48, 2, 1))
        nn.init.constant_(self.hm_head[-1].bias, -4.6)

    def forward(self, x: torch.Tensor) -> dict:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        f = self.body(x)
        return {"hm": self.hm_head(f), "wh": self.wh_head(f), "off": self.off_head(f)}


def focal_loss(pred: torch.Tensor, gt: torch.Tensor, alpha: float = 2.0, beta: float = 4.0) -> torch.Tensor:
    """CenterNet penalty-reduced focal loss。pred: logits 热图，gt: [0,1]。"""
    p = torch.sigmoid(pred).clamp(1e-4, 1 - 1e-4)
    pos = (gt >= 1.0).float()
    neg = 1.0 - pos
    pos_loss = -(torch.log(p) * ((1 - p) ** alpha) * pos).sum()
    neg_loss = -(torch.log(1 - p) * (p ** alpha) * ((1 - gt) ** beta) * neg).sum()
    n_pos = pos.sum().clamp_min(1.0)
    return (pos_loss + neg_loss) / n_pos


def det_loss(preds: dict, targets: dict) -> torch.Tensor:
    l_hm = focal_loss(preds["hm"].squeeze(1), targets["hm"])
    mask = targets["mask"]
    n_pos = mask.sum().clamp_min(1.0)
    # 预测头输出通道优先 (B, 2, G, G)，目标为 (B, G, G, 2)——统一到后者再对齐
    pwh = preds["wh"].permute(0, 2, 3, 1)
    poff = preds["off"].permute(0, 2, 3, 1)
    l_wh = (torch.abs(pwh - targets["wh"]).sum(dim=-1) * mask).sum() / n_pos
    l_off = (torch.abs(poff - targets["off"]).sum(dim=-1) * mask).sum() / n_pos
    return l_hm + 1.0 * l_wh + 1.0 * l_off


def _nms(heat: np.ndarray, kernel: int = 3) -> np.ndarray:
    """局部极大值抑制：仅保留 3×3 邻域内的峰值。"""
    pad = kernel // 2
    hm = np.pad(heat, ((pad, pad), (pad, pad)), mode="constant", constant_values=0)
    out = np.zeros_like(heat)
    h, w = heat.shape
    for i in range(kernel):
        for j in range(kernel):
            out = np.maximum(out, hm[i:i + h, j:j + w])
    keep = heat >= out - 1e-7
    return heat * keep


def decode_boxes(hm: np.ndarray, wh: np.ndarray, off: np.ndarray, *,
                 stride: int = 4, topk: int = 20, thr: float = 0.3) -> list[tuple[float, float, float, float, float]]:
    """解码为像素框 (x0,y0,x1,y1,score)，与输入谱图同尺度（如 96×96 / 192×96）。"""
    h, w = hm.shape
    pooled = _nms(hm, 3)
    flat = pooled.reshape(-1)
    if len(flat) == 0:
        return []
    idx = np.argsort(-flat)[:topk]
    out = []
    for k in idx:
        score = float(flat[k])
        if score < thr:
            break
        ys, xs = divmod(int(k), w)
        cx, cy = xs + float(off[ys, xs, 0]), ys + float(off[ys, xs, 1])
        bw, bh = float(wh[ys, xs, 0]), float(wh[ys, xs, 1])
        x0, y0 = (cx - bw / 2) * stride, (cy - bh / 2) * stride
        x1, y1 = (cx + bw / 2) * stride, (cy + bh / 2) * stride
        out.append((max(0.0, x0), max(0.0, y0), min(w * stride, x1), min(h * stride, y1), score))
    return out


@torch.no_grad()
def detect_boxes(model: CenterNetLite, iq: np.ndarray, fs_hz: float, *,
                 img_size: int | tuple[int, int] | None = None,
                 thr: float = 0.3, topk: int = 20) -> list[dict]:
    """对一段 IQ 做检测，返回归一化时频框（t0/t1 秒，f0/f1 Hz）。

    img_size 省略时优先用 ``model.meta["img_shape"]``，再退回方形
    ``meta["img_size"]`` / 96，保证旧模型可用。
    """
    if img_size is None:
        meta = getattr(model, "meta", None) or {}
        img_size = meta.get("img_shape") or meta.get("img_size") or 96
    n_freq, n_time = _img_shape(img_size)
    img = stft_image(np.asarray(iq), float(fs_hz), shape=(n_freq, n_time))
    x = torch.from_numpy(img[None, None].astype(np.float32))
    model.eval()
    out = model(x)
    hm = torch.sigmoid(out["hm"][0].squeeze(0)).numpy()
    out_h, out_w = out["hm"].shape[-2], out["hm"].shape[-1]
    stride_x, stride_y = n_time // out_w, n_freq // out_h
    stride = stride_x if stride_x == stride_y else max(stride_x, stride_y)
    boxes = decode_boxes(hm,
                         out["wh"][0].permute(1, 2, 0).numpy(),
                         out["off"][0].permute(1, 2, 0).numpy(),
                         stride=stride,
                         topk=topk, thr=thr)
    dur = len(iq) / float(fs_hz)
    events = []
    for x0, y0, x1, y1, score in boxes:
        events.append({"t0": round(float(x0 / n_time * dur), 6),
                       "t1": round(float(x1 / n_time * dur), 6),
                       "f0": round(float(y0 / n_freq * fs_hz), 1),
                       "f1": round(float(y1 / n_freq * fs_hz), 1),
                       "score": round(score, 4)})
    events.sort(key=lambda e: -e["score"])
    return events


def boxes_iou(a: np.ndarray, b: np.ndarray) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(inter / max(area_a + area_b - inter, 1e-12))


def detection_map(preds: list[list[list[float]]], gts: list[list[list[float]]],
                  iou_thrs: tuple[float, ...] = (0.5, 0.75)) -> dict:
    """VOC 风格 mAP：preds[i] = [[x0,y0,x1,y1,score],...]，gts[i] = [[x0,y0,x1,y1],...]。"""
    out = {}
    for thr in iou_thrs:
        recs = []
        for i, (pr, gt) in enumerate(zip(preds, gts)):
            matched = set()
            for box in sorted(pr, key=lambda b: -b[4]):
                best_iou, best_j = 0.0, -1
                for j, g in enumerate(gt):
                    if j in matched:
                        continue
                    iou = boxes_iou(np.asarray(box[:4]), np.asarray(g[:4]))
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_iou >= thr and best_j >= 0:
                    matched.add(best_j)
                    recs.append((float(box[4]), 1, 1))
                else:
                    recs.append((float(box[4]), 0, 1))
        recs.sort(key=lambda r: -r[0])
        n_gt = sum(len(g) for g in gts)
        tp = fp = 0
        prec, rec_curve = [], []
        for _, t, _ in recs:
            tp += t
            fp += 1 - t
            prec.append(tp / max(tp + fp, 1))
            rec_curve.append(tp / max(n_gt, 1))
        if not recs or n_gt == 0:
            out[f"mAP@{thr:.2f}"] = 0.0
            continue
        mrec = [0.0] + rec_curve + [1.0]
        mpre = [1.0] + prec + [0.0]
        for i in range(len(mpre) - 1, 0, -1):
            mpre[i - 1] = max(mpre[i - 1], mpre[i])
        ap = sum((mrec[i] - mrec[i - 1]) * mpre[i] for i in range(1, len(mrec)))
        out[f"mAP@{thr:.2f}"] = round(float(ap), 4)
    return out


def save_detector(model: CenterNetLite, path, *, meta: dict | None = None) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta or {}}, p)
    return str(p)


def load_detector(path) -> tuple[CenterNetLite, dict]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    model = CenterNetLite()
    model.load_state_dict(payload["state_dict"])
    model.eval()
    meta = payload.get("meta", {})
    model.meta = meta
    return model, meta
