"""2D 时频表征（设计 §5.1 的规范谱图输入）。

输出的二维数组形状固定 (n_freq, n_time)（默认 96×96），频率轴 0=低、1=高，
时间轴 0=早、1=晚；数值为 log 功率经稳健归一化到约 [0, 1]。
采样方式：对长记录等间隔取 n_time 帧做 Hann 窗 FFT（不是每点 STFT，代价 O(n_time·n_fft)），
对短记录补零。频域按线性频率轴等分池化到 n_freq 个 bin。
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-12


def _pick_nfft(n: int) -> int:
    if n <= 64:
        return 64
    want = n // 8
    want = int(np.clip(want, 64, 2048))
    return 1 << int(round(np.log2(max(2, want))))


def stft_image(iq: np.ndarray, fs: float, shape: tuple[int, int] = (96, 96)) -> np.ndarray:
    """返回 (n_freq, n_time) float32 归一化 log 功率谱图。"""
    x = np.asarray(iq, dtype=np.complex128).reshape(-1)
    n = len(x)
    n_freq, n_time = int(shape[0]), int(shape[1])
    nfft = _pick_nfft(n)
    if n < nfft:
        x = np.concatenate([x, np.zeros(nfft - n, np.complex128)])
        n = nfft
    if n_time > 1:
        hop = max(1, (n - nfft) // (n_time - 1)) if n > nfft else 1
        starts = np.minimum(np.arange(n_time) * hop, max(0, n - nfft))
    else:
        starts = np.array([max(0, (n - nfft) // 2)])
    win = np.hanning(nfft)
    frames = np.stack([x[s:s + nfft] * win for s in starts])  # (n_time, nfft)
    F = np.fft.fftshift(np.fft.fft(frames, axis=1), axes=1)
    P = F.real ** 2 + F.imag ** 2  # (n_time, nfft)
    logp = np.log10(P + _EPS)
    # 频率池化到 n_freq
    edges = np.linspace(0, nfft, n_freq + 1).astype(int)
    pooled = np.empty((n_time, n_freq), np.float64)
    for i in range(n_freq):
        a, b = int(edges[i]), int(edges[i + 1])
        if b <= a:
            b = min(nfft, a + 1)
        pooled[:, i] = logp[:, a:b].mean(axis=1)
    img = pooled.T  # (n_freq, n_time)
    med = float(np.median(img))
    hi = float(np.percentile(img, 99.0)) - med
    scale = max(hi, 1e-3)
    out = np.clip((img - med) / scale, 0.0, 4.0) / 4.0
    return out.astype(np.float32)


def spec_to_db_like(img: np.ndarray) -> np.ndarray:
    """辅助：把归一化谱图转回可读的 dB 相对量（测试/可视化用）。"""
    return (np.asarray(img, np.float64) * 4.0).astype(np.float32)
