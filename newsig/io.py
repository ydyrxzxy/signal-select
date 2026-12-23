"""IQ 文件读取（.mat / .npz / .npy），供 CLI 与脚本共用。

支持的编码键：iq / data / x / samples；采样率键：fs_hz / sample_rate_hz / fs；
中心频率键：fc_hz / center_hz。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_IQ_KEYS = ("iq", "data", "x", "samples")
_FS_KEYS = ("fs_hz", "sample_rate_hz", "fs")
_FC_KEYS = ("fc_hz", "center_hz")


def _pick(d: dict, keys: tuple[str, ...]) -> str | None:
    for k in keys:
        if k in d:
            return k
    return None


def _scalar(d: dict, key: str | None) -> float | None:
    if key is None:
        return None
    v = np.asarray(d[key]).ravel()
    return float(v[0]) if v.size else None


def load_iq(path: str | Path) -> tuple[np.ndarray, float | None, float | None]:
    """读取 IQ 文件，返回 (complex128 向量, fs_hz 或 None, fc_hz 或 None)。"""
    p = Path(path)
    sfx = p.suffix.lower()
    if sfx == ".mat":
        import scipy.io as sio

        try:
            d = sio.loadmat(str(p))
        except NotImplementedError as exc:  # MATLAB v7.3 = HDF5，scipy 不支持
            raise ValueError(f"{p.name} 是 MATLAB v7.3 (HDF5) 格式，当前不支持；请另存为 v5 或导出 .npy/.npz") from exc
    elif sfx == ".npz":
        d = np.load(p, allow_pickle=False)
    else:
        iq = np.load(p).ravel().astype(np.complex128)
        return iq, None, None
    key = _pick(d, _IQ_KEYS)
    if key is None:
        bad = [k for k in d if not str(k).startswith("__")] if sfx == ".mat" else list(d.keys())
        raise ValueError(f"no iq key in {p}: {bad}")
    iq = np.asarray(d[key]).ravel().astype(np.complex128)
    return iq, _scalar(d, _pick(d, _FS_KEYS)), _scalar(d, _pick(d, _FC_KEYS))
