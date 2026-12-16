"""SigMF 录制读取与统一加载（hv9 真实数据复评/重标工具链）。

本模块是真实录制数据（SigMF 或 ``.mat`` / ``.npz`` / ``.npy``）的统一入口，
供 ``newsig.scripts.eval_real``、``newsig.scripts.eval_hv9_external`` 与
``newsig.scripts.calibrate_hv9`` 复用：

* :func:`find_recordings`：递归查找 ``.sigmf-meta``；
* :func:`probe_sigmf`：只解析元信息（不读 IQ），返回样本数 / 采样率 / 中心频率；
* :func:`read_sigmf`：按偏移 / 长度分片读取 SigMF 录制（不把整文件读入内存）；
* :func:`load_recording`：按扩展名分派到 SigMF 或 ``newsig.io.load_iq``。

SigMF 约定（参考 https://sigmf.org/ 与 MenSAD ``docs/真实数据接入.md``）：

* 元文件 ``x.sigmf-meta`` 为 JSON；数据文件为同名 ``x.sigmf-data``；
* ``global.core:datatype`` 支持 ``cf32_le``、``cf32_be``、``ci16_le``、``ci16_be``；
* ``global.core:sample_rate``（Hz，必填且为正）；
* ``captures[0].core:frequency`` 优先，缺失时回退到 ``global.core:frequency``；
  两者都缺失时中心频率返回 ``None``（由上层决定按 ``fc=None`` 评估或假定值）；
* ``ci16_*`` 为 I/Q 交错 int16，按 ``/32768.0`` 缩放到 ``[-1, 1)``；
* 返回的 IQ 统一为 ``complex128``。

错误约定：文件缺失抛 ``FileNotFoundError``；缺字段、非法 JSON、不支持的
``core:datatype``、数据长度与样本字节数不整除、offset/count 越界等抛 ``ValueError``。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from newsig import io

SIGMF_META_SUFFIX = ".sigmf-meta"
SIGMF_DATA_SUFFIX = ".sigmf-data"
#: 支持的 SigMF ``core:datatype``（统一小写比较）
SUPPORTED_DATATYPES: tuple[str, ...] = ("cf32_le", "cf32_be", "ci16_le", "ci16_be")
#: 非 SigMF 录制扩展名（交给 ``newsig.io.load_iq``）
OTHER_SUFFIXES: tuple[str, ...] = (".mat", ".npz", ".npy")

# datatype -> (numpy 读取 dtype, 每样本字节数, 每样本分量数, 缩放)
# 分量数 1 表示已按复数 dtype 读取；2 表示 I/Q 交错 int16（需 /32768）。
_FORMATS: dict[str, tuple[str, int, int, float]] = {
    "cf32_le": ("<c8", 8, 1, 1.0),
    "cf32_be": (">c8", 8, 1, 1.0),
    "ci16_le": ("<i2", 4, 2, 1.0 / 32768.0),
    "ci16_be": (">i2", 4, 2, 1.0 / 32768.0),
}


# --------------------------------------------------------------------------- #
# 参数校验小工具
# --------------------------------------------------------------------------- #
def _validate_slice_args(offset: int, count: int | None) -> tuple[int, int | None]:
    """校验并归一化 offset/count（单位：复数样本）。"""
    if isinstance(offset, bool) or not isinstance(offset, (int, np.integer)):
        raise ValueError(f"offset 必须为非负整数，实际：{offset!r}")
    offset = int(offset)
    if offset < 0:
        raise ValueError(f"offset 不能为负数，实际：{offset}")
    if count is None:
        return offset, None
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
        raise ValueError(f"count 必须为正整数或 None，实际：{count!r}")
    count = int(count)
    if count <= 0:
        raise ValueError(f"count 必须为正整数或 None，实际：{count}")
    return offset, count


def _finite_float(value: Any, name: str, *, positive: bool = False) -> float:
    """把 JSON 数值字段转成有限 float；非法类型/NaN/Inf 抛 ValueError。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须为数值，实际：{value!r}")
    out = float(value)
    if not np.isfinite(out):
        raise ValueError(f"{name} 必须为有限数值，实际：{value!r}")
    if positive and out <= 0.0:
        raise ValueError(f"{name} 必须为正数，实际：{value!r}")
    return out


# --------------------------------------------------------------------------- #
# 元信息
# --------------------------------------------------------------------------- #
def probe_sigmf(meta_path: str | Path) -> dict[str, Any]:
    """解析 SigMF 元信息并统计数据样本数（不读取 IQ 数据）。

    Parameters
    ----------
    meta_path:
        ``.sigmf-meta`` 文件路径；同目录同名的 ``.sigmf-data`` 必须存在。

    Returns
    -------
    dict
        字段：``meta_path``、``data_path``、``datatype``、``sample_rate``（Hz）、
        ``frequency``（Hz 或 None）、``total_samples``、``bytes_per_sample``、
        ``components``、``scale``、``duration_ms``。

    Raises
    ------
    FileNotFoundError
        元文件或数据文件不存在。
    ValueError
        元文件不是合法 JSON、缺少 ``global`` / ``core:datatype`` /
        ``core:sample_rate``、不支持的 datatype、数据长度非样本字节数整数倍、
        数据为空或频率字段非法。
    """
    meta_path = Path(meta_path)
    if meta_path.suffix.lower() != SIGMF_META_SUFFIX:
        raise ValueError(f"SigMF 元文件必须以 {SIGMF_META_SUFFIX} 结尾：{meta_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"SigMF 元文件不存在：{meta_path}")
    try:
        raw_text = meta_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"SigMF 元文件读取失败：{meta_path}：{exc}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"SigMF 元文件不是 UTF-8 文本：{meta_path}：{exc}") from exc
    try:
        meta = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"SigMF 元文件不是合法 JSON：{meta_path}：{exc}") from exc
    if not isinstance(meta, dict):
        raise ValueError(f"SigMF 元文件顶层必须为 JSON 对象：{meta_path}")

    glob = meta.get("global")
    if not isinstance(glob, dict):
        raise ValueError(f"SigMF 元文件缺少 global 段：{meta_path}")

    datatype_raw = glob.get("core:datatype")
    if not isinstance(datatype_raw, str) or not datatype_raw.strip():
        raise ValueError(f"SigMF 缺少 global.core:datatype：{meta_path}")
    datatype = datatype_raw.strip().lower()
    fmt = _FORMATS.get(datatype)
    if fmt is None:
        raise ValueError(
            f"SigMF 不支持的 core:datatype={datatype_raw!r}：{meta_path}"
            f"（支持：{', '.join(SUPPORTED_DATATYPES)}）"
        )

    if "core:sample_rate" not in glob:
        raise ValueError(f"SigMF 缺少 global.core:sample_rate：{meta_path}")
    sample_rate = _finite_float(glob["core:sample_rate"], "global.core:sample_rate", positive=True)

    # 中心频率：captures[0].core:frequency 优先，缺失时回退到 global.core:frequency
    captures = meta.get("captures")
    cap0 = captures[0] if isinstance(captures, list) and captures and isinstance(captures[0], dict) else {}
    freq_raw = cap0.get("core:frequency")
    if freq_raw is None:
        freq_raw = glob.get("core:frequency")
    frequency: float | None = None
    if freq_raw is not None:
        frequency = _finite_float(freq_raw, "core:frequency")

    data_path = meta_path.with_suffix(SIGMF_DATA_SUFFIX)
    if not data_path.is_file():
        raise FileNotFoundError(f"SigMF 数据文件不存在：{data_path}（由 {meta_path} 推导）")
    size = data_path.stat().st_size
    read_dtype, bytes_per_sample, components, scale = fmt
    if size % bytes_per_sample != 0:
        raise ValueError(
            f"SigMF 数据文件长度 {size} 不是 {datatype} 样本字节数 {bytes_per_sample} 的整数倍：{data_path}"
        )
    total_samples = size // bytes_per_sample
    if total_samples <= 0:
        raise ValueError(f"SigMF 数据文件为空：{data_path}")

    return {
        "meta_path": str(meta_path),
        "data_path": str(data_path),
        "datatype": datatype,
        "dtype": read_dtype,
        "sample_rate": sample_rate,
        "frequency": frequency,
        "total_samples": int(total_samples),
        "bytes_per_sample": int(bytes_per_sample),
        "components": int(components),
        "scale": float(scale),
        "duration_ms": float(total_samples) / sample_rate * 1000.0,
    }


# --------------------------------------------------------------------------- #
# 读取
# --------------------------------------------------------------------------- #
def read_sigmf(
    meta_path: str | Path,
    *,
    offset: int = 0,
    count: int | None = None,
) -> tuple[np.ndarray, float, float | None, dict[str, Any]]:
    """分片读取 SigMF 录制，返回 ``(iq, fs_hz, fc_hz, info)``。

    Parameters
    ----------
    meta_path:
        ``.sigmf-meta`` 文件路径。
    offset:
        起始样本偏移（复数样本，非负整数）。
    count:
        读取样本数（复数样本）；``None`` 表示读到文件末尾；``offset + count``
        超出末尾时截断到末尾（不报错）。

    Returns
    -------
    tuple
        ``iq``：``complex128`` 一维数组；``fs_hz``：采样率；``fc_hz``：中心频率
        或 ``None``；``info``：在 :func:`probe_sigmf` 字段基础上增加
        ``offset``、``count``、``offset_s``、``duration_ms``（本次读取片段）。

    Raises
    ------
    FileNotFoundError
        元文件或数据文件不存在。
    ValueError
        参数非法、元信息非法、offset 超出录制长度或数据读取不完整。
    """
    offset, count = _validate_slice_args(offset, count)
    info = probe_sigmf(meta_path)
    total = int(info["total_samples"])
    if offset >= total:
        raise ValueError(f"offset={offset} 超出录制总样本数 {total}：{info['meta_path']}")
    available = total - offset
    n = available if count is None else min(count, available)
    if n <= 0:  # 理论上 count 已校验为正、available >= 1，这里做防御
        raise ValueError(f"读取样本数必须为正：offset={offset}，count={count}，total={total}")

    read_dtype = np.dtype(info["dtype"])
    components = int(info["components"])
    data_path = Path(info["data_path"])
    try:
        with data_path.open("rb") as fh:
            fh.seek(offset * int(info["bytes_per_sample"]))
            raw = np.fromfile(fh, dtype=read_dtype, count=n * components)
    except OSError as exc:
        raise ValueError(f"SigMF 数据文件读取失败：{data_path}：{exc}") from exc
    if raw.size != n * components:
        raise ValueError(
            f"SigMF 数据读取不完整：期望 {n * components} 个分量，实际 {raw.size}"
            f"（{data_path}，offset={offset}，count={n}）"
        )

    if components == 1:
        iq = np.asarray(raw, dtype=np.complex128)
    else:
        # ci16：I/Q 交错 int16，按 /32768 缩放（与 MenSAD 真实数据接入约定一致）
        scale = float(info["scale"])
        iq = (raw[0::2].astype(np.float64) + 1j * raw[1::2].astype(np.float64)) * scale
        iq = np.asarray(iq, dtype=np.complex128)

    fs_hz = float(info["sample_rate"])
    fc_hz = info["frequency"]
    read_info: dict[str, Any] = dict(info)
    read_info.update(
        {
            "offset": int(offset),
            "count": int(n),
            "offset_s": float(offset) / fs_hz,
            "duration_ms": float(n) / fs_hz * 1000.0,
        }
    )
    return iq, fs_hz, (float(fc_hz) if fc_hz is not None else None), read_info


def find_recordings(root: str | Path) -> list[Path]:
    """递归查找 ``root`` 下所有 ``.sigmf-meta`` 文件（按路径排序，结果确定）。

    ``root`` 可以是目录或单个 ``.sigmf-meta`` 文件；不存在抛 ``FileNotFoundError``。
    """
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"录制目录不存在：{root_path}")
    if root_path.is_file():
        return [root_path] if root_path.name.lower().endswith(SIGMF_META_SUFFIX) else []
    found = [
        p
        for p in root_path.rglob("*")
        if p.is_file() and p.name.lower().endswith(SIGMF_META_SUFFIX)
    ]
    return sorted(found, key=lambda p: str(p).lower())


def load_recording(
    path: str | Path,
    *,
    offset: int = 0,
    count: int | None = None,
) -> tuple[np.ndarray, float | None, float | None]:
    """按扩展名加载录制，返回 ``(iq, fs_hz, fc_hz)``。

    * ``.sigmf-meta`` / ``.sigmf-data``：走 :func:`read_sigmf`（按 offset/count
      分片读取，不把整文件读入内存）；``.sigmf-data`` 需同目录存在同名
      ``.sigmf-meta``；
    * ``.mat`` / ``.npz`` / ``.npy``：走 ``newsig.io.load_iq``（整文件载入后按
      offset/count 切片；``.npy`` 不携带 fs/fc，返回 ``None``）；
    * 其他扩展名抛 ``ValueError``。

    ``offset``/``count`` 以复数样本为单位；``offset`` 越界抛 ``ValueError``。
    """
    p = Path(path)
    offset, count = _validate_slice_args(offset, count)
    sfx = p.suffix.lower()

    if sfx == SIGMF_META_SUFFIX:
        iq, fs, fc, _info = read_sigmf(p, offset=offset, count=count)
        return iq, fs, fc

    if sfx == SIGMF_DATA_SUFFIX:
        meta = p.with_suffix(SIGMF_META_SUFFIX)
        if not meta.is_file():
            raise FileNotFoundError(f"缺少与 {p} 同名的 SigMF 元文件：{meta}")
        iq, fs, fc, _info = read_sigmf(meta, offset=offset, count=count)
        return iq, fs, fc

    if sfx in OTHER_SUFFIXES:
        if not p.is_file():
            raise FileNotFoundError(f"录制文件不存在：{p}")
        iq_raw, fs_raw, fc_raw = io.load_iq(p)
        iq = np.asarray(iq_raw, dtype=np.complex128).ravel()
        if iq.size == 0:
            raise ValueError(f"录制为空：{p}")
        if offset >= iq.size:
            raise ValueError(f"offset={offset} 超出录制总样本数 {iq.size}：{p}")
        iq = iq[offset : offset + count] if count is not None else iq[offset:]
        fs = float(fs_raw) if fs_raw is not None else None
        fc = float(fc_raw) if fc_raw is not None else None
        if fs is not None and (not np.isfinite(fs) or fs <= 0.0):
            raise ValueError(f"录制采样率 fs_hz 非正或非有限：{fs!r}（{p}）")
        return iq, fs, fc

    raise ValueError(
        f"不支持的录制格式：{p.name}（支持 {SIGMF_META_SUFFIX}/{SIGMF_DATA_SUFFIX}/"
        f"{'/'.join(OTHER_SUFFIXES)}）"
    )


__all__ = [
    "SIGMF_META_SUFFIX",
    "SIGMF_DATA_SUFFIX",
    "SUPPORTED_DATATYPES",
    "OTHER_SUFFIXES",
    "probe_sigmf",
    "read_sigmf",
    "find_recordings",
    "load_recording",
]
