"""带时间-频率箱（box）标签的多信号混合（设计 §3/§4 的检测层数据来源）。

每个混合样本选一个采样率组，组内各分量先按自然参数生成再到公共 fs 下，
频移到互不重叠的频段槽位、时间上放到随机子段，叠加得到 IQ；同时输出
归一化框 (t0,t1,f0,f1)（f 为相对 fs 的 0..1，低→高）。
"""
from __future__ import annotations

import numpy as np

from ..features.spectrogram import img_shape as _img_shape
from . import synth

TWO_PI = 2.0 * np.pi

# 分组：(公共 fs, 可选的族)
GROUPS = {
    "narrow": (500e3, ["entel_fm", "fm_voice", "fm_broadcast", "tone", "noise"]),
    "gsm": (2.166667e6, ["gsm", "entel_fm", "tone", "noise"]),
    "wifi": (20e6, ["wifi", "tone", "noise"]),
    "wide": (240e6, ["starlink", "tone", "fm_broadcast"]),
}
GROUP_WEIGHTS = {"narrow": 0.45, "gsm": 0.20, "wifi": 0.20, "wide": 0.15}


def _shift(x: np.ndarray, fs: float, f_hz: float) -> np.ndarray:
    if abs(f_hz) < 1e-9:
        return x
    n = len(x)
    return x * np.exp(1j * TWO_PI * f_hz * np.arange(n) / fs)


def make_mixture(rng: np.random.Generator, *, group: str | None = None,
                 max_signals: int = 3, dur: float = 0.02,
                 snr_range: tuple[float, float] = (-3.0, 12.0)) -> dict:
    if group is None:
        keys = list(GROUP_WEIGHTS)
        w = np.array([GROUP_WEIGHTS[k] for k in keys], float)
        group = str(rng.choice(keys, p=w / w.sum()))
    fs, families = GROUPS[group]
    fs = float(fs)
    k = int(rng.integers(1, max_signals + 1))
    n_out = int(round(fs * dur))
    parts: list[np.ndarray] = []
    boxes = []
    # 频段槽位：把 [-fs/2*0.85, fs/2*0.85] 切成 k 个槽，随机顺序
    slot_edges = np.linspace(-0.42 * fs, 0.42 * fs, k + 1)
    order = rng.permutation(k)
    for j in range(k):
        fam = str(rng.choice(families))
        rec = synth.make_record(fam, float(rng.uniform(*snr_range)), rng, dur=dur, fs=fs)
        x = rec["iq"]
        # 时间子段
        t_len = int(round(len(x) * rng.uniform(0.45, 0.95)))
        t0 = int(rng.integers(0, max(1, len(x) - t_len + 1)))
        seg = x[t0:t0 + t_len]
        bw = float(rec.get("bw_hz") or fs * 0.2)
        # 槽位中心与占用带宽（不允许越出槽位附近）
        slot = int(order[j])
        lo, hi = float(slot_edges[slot]), float(slot_edges[slot + 1])
        width = max(min(bw, hi - lo), 1e3)
        center = float(rng.uniform(lo + width / 2, hi - width / 2)) if hi - lo > width else 0.5 * (lo + hi)
        seg = _shift(seg, fs, center)
        # 放到总时长中的随机起点
        start = int(rng.integers(0, max(1, n_out - len(seg) + 1)))
        y = np.zeros(n_out, np.complex128)
        y[start:start + len(seg)] += seg * float(rng.uniform(0.5, 1.0))
        parts.append(y)
        f0 = float(np.clip(0.5 + (center - width / 2) / fs, 0.0, 1.0))
        f1 = float(np.clip(0.5 + (center + width / 2) / fs, 0.0, 1.0))
        boxes.append(dict(family=fam, label=rec["label"],
                          t0=start / n_out, t1=(start + len(seg)) / n_out,
                          f0=f0, f1=f1))
    iq = np.sum(parts, axis=0)
    return dict(iq=iq.astype(np.complex128, copy=False), fs_hz=fs, fc_hz=None,
                dur_s=dur, snr_db=None,
                family="+".join(b["family"] for b in boxes), label="mixed",
                name_zh="多信号", params={}, boxes=boxes, group=group)


def boxes_to_xyxy(boxes: list[dict], img_size: int | tuple[int, int] = 96) -> np.ndarray:
    """归一化 box → 像素 xyxy（x=时间轴，y=频率轴，图像形状 (freq, time)）。

    img_size 支持方形边长或 ``(n_freq, n_time)`` 二元组。
    """
    n_freq, n_time = _img_shape(img_size)
    out = []
    for b in boxes:
        x0 = float(np.clip(b["t0"], 0, 1)) * n_time
        x1 = float(np.clip(b["t1"], 0, 1)) * n_time
        y0 = float(np.clip(b["f0"], 0, 1)) * n_freq
        y1 = float(np.clip(b["f1"], 0, 1)) * n_freq
        if x1 - x0 < 1.0:
            x1 = min(n_time, x0 + 1.0)
        if y1 - y0 < 1.0:
            y1 = min(n_freq, y0 + 1.0)
        out.append([x0, y0, x1, y1])
    return np.asarray(out, np.float32).reshape(-1, 4)
