"""无标签真实录制「疑似误收」评测（eval_real）。

用途：真实录制数据到位后，在没有任何标签的前提下，把录制切成 20 ms 切片，逐片
送入 ``pipeline.analyze(..., profile=...)``，统计被判为高价值（疑似误收）的切片
比例、原因分布、被判族分布与 ``no_signal`` / ``ordinary`` / ``unknown`` /
``evidence_insufficient`` 分布，输出 JSON + Markdown 报告。

诚实边界：
* 实测录制默认被视为“非高价值 / 负样本”，但数据本身**无真值**：
  报告只能给出「疑似高价值 / 疑似误收」比例，不是真实误报率；
* 若录制中本来就含真实高价值信号，会被保守地计入「疑似误收」；
* 样本数较小时比例不稳定，报告同时给出 Wilson 95% 置信区间，建议结合 CI 上限判断。

用法::

    python -m newsig.scripts.eval_real --dir D:\\data\\real --out reports/real_demo
    # 退出码：0 未超线；1 疑似误收率 > --max-fa-rate；2 输入/读取错误

模块导出 :func:`collect`（发现录制并生成切片描述，不推理）与 :func:`run`
（完整评测；支持注入 ``analyze_fn`` 便于测试）。

切片策略：按录制顺序（相对路径排序）以 ``slice_ms`` 为步长、**不重叠**切分；
长录制尾部不足一片时按尾片评估；总时长不足一片时按整段评估（均标记
``short``）；总切片数受 ``max_slices`` 限制。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from newsig import config, pipeline
from newsig.eval.protocol import wilson_ci
from newsig.hv9 import sigmf

#: 允许的 profile（原样传给 ``pipeline.analyze``）
PROFILES: tuple[str, ...] = ("civil", "hv9", "hv9_proto")
DEFAULT_PROFILE = "hv9"
DEFAULT_SLICE_MS = 20.0
DEFAULT_MAX_SLICES = 200
DEFAULT_MAX_FA_RATE = 0.01

_VERDICT_ORDER: tuple[str, ...] = ("high_value", "no_signal", "ordinary", "unknown", "evidence_insufficient")
_VERDICT_ZH: dict[str, str] = {
    "high_value": "高价值（疑似误收）",
    "no_signal": "无信号",
    "ordinary": "普通信号",
    "unknown": "未知/拒判",
    "evidence_insufficient": "证据不足",
}

LIMITATIONS: list[str] = [
    "无真值：实测录制默认视为“非高价值/负样本”，本报告只给「疑似高价值/疑似误收」比例，不是真实误报率；若录制中本就含真实高价值信号，会被保守地计入误收。",
    "样本量：切片数较少时比例不稳定（见 Wilson 95% CI）；建议至少数百片，或要求 CI 上限不超过验收线后再下结论。",
    "无 fc：录制缺少中心频率且未给 --fc-hz 时按 fc=None 评估，规则不做频段否定，可能落入 unknown/evidence_insufficient；此类切片单列（n_no_fc），不应直接当作带内误收解读。",
    "短切片：总时长不足一片时按整段评估；长录制尾部不足一片时按尾片评估（均标注 short），特征可信度下降。",
    "截断：切片总数受 --max-slices 限制，按录制顺序截断；未覆盖的录制/时段不计入本报告。",
    "profile：结论依赖 --profile；若请求 hv9_proto 而 pipeline 尚未分发该 profile（或模型/策略仍为 hv9），结果会不一致并在报告告警。",
    "数据来源：仓库不内置真实录制；.npy 不携带 fs_hz，会被跳过并计入读取错误（请使用 SigMF 或携带 fs 的 .mat/.npz）。",
    "执行方式：当前为单进程串行（--workers 仅校验并记录）；读取/推理失败的切片从分母剔除并在报告中列出。",
]


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _json_default(obj: Any) -> Any:
    """json.dumps 的兜底转换（numpy 标量/数组、Path 等）。"""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _pct(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:.{digits}f}%"


def _esc(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(_esc(h) for h in headers) + " |"]
    out.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        out.append("| " + " | ".join(_esc("" if c is None else c) for c in row) + " |")
    return "\n".join(out)


def _verdict_of(result: dict) -> str:
    """从 analyze 结果取 verdict；缺失时按 is_high_value/reason 推断（便于注入测试）。"""
    verdict = result.get("verdict")
    if verdict:
        return str(verdict)
    if result.get("is_high_value"):
        return "high_value"
    reason = str(result.get("reason", ""))
    if reason.startswith("no_signal"):
        return "no_signal"
    if reason.startswith("ordinary"):
        return "ordinary"
    if reason.startswith("evidence_insufficient"):
        return "evidence_insufficient"
    return "unknown"


# --------------------------------------------------------------------------- #
# 录制发现与切片描述
# --------------------------------------------------------------------------- #
def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.name


def _discover(root: Path) -> list[tuple[str, Path]]:
    """发现录制并返回 ``[(kind, path), ...]``，``kind`` 为 ``"sigmf"`` 或 ``"other"``。

    ``root`` 可为目录（递归）或单个录制文件。``.sigmf-data`` 只通过同名 meta
    配对，不会单独成条；无 meta 的孤立 ``.sigmf-data`` 会被忽略。
    """
    if root.is_file():
        name = root.name.lower()
        if name.endswith(sigmf.SIGMF_META_SUFFIX):
            return [("sigmf", root)]
        if name.endswith(sigmf.SIGMF_DATA_SUFFIX):
            meta = root.with_suffix(sigmf.SIGMF_META_SUFFIX)
            if not meta.is_file():
                raise FileNotFoundError(f"缺少与 {root} 同名的 SigMF 元文件：{meta}")
            return [("sigmf", meta)]
        if root.suffix.lower() in sigmf.OTHER_SUFFIXES:
            return [("other", root)]
        raise ValueError(
            f"不支持的录制格式：{root.name}（支持 .sigmf-meta/.sigmf-data/"
            f"{'/'.join(sigmf.OTHER_SUFFIXES)}）"
        )

    files = [p for p in root.rglob("*") if p.is_file()]
    sig_metas = [p for p in files if p.name.lower().endswith(sigmf.SIGMF_META_SUFFIX)]
    others = [p for p in files if p.suffix.lower() in sigmf.OTHER_SUFFIXES]
    found: list[tuple[str, Path]] = [("sigmf", p) for p in sig_metas] + [("other", p) for p in others]
    found.sort(key=lambda item: str(item[1]).lower())
    return found


def collect(
    dir: str | Path,
    *,
    slice_ms: float = DEFAULT_SLICE_MS,
    max_slices: int = DEFAULT_MAX_SLICES,
    fc_hz: float | None = None,
) -> tuple[list[dict], dict]:
    """发现录制并生成切片描述（不推理、不保留 IQ 数据）。

    Parameters
    ----------
    dir:
        录制目录（递归查找 ``.sigmf-meta`` 及 ``.mat`` / ``.npz`` / ``.npy``），
        也接受单个录制文件。
    slice_ms:
        切片长度（毫秒，> 0）；每片样本数 ``round(fs_hz * slice_ms / 1000)``（至少 1）。
    max_slices:
        总切片数上限（正整数），按录制顺序截断。
    fc_hz:
        当录制本身缺少中心频率时统一假定的中心频率（Hz，> 0）；录制自带 fc 时
        优先用录制的。既无录制 fc 又未给 ``fc_hz`` 的切片 ``fc_hz=None``。

    Returns
    -------
    (slices, meta)
        ``slices``：切片描述列表，每条含 ``file``、``rel``、``format``、
        ``meta_path``（仅 SigMF）、``slice_index``、``offset_samples``、
        ``n_samples``、``t0_s``、``dur_ms``、``short``、``whole_recording``、
        ``fs_hz``、``fc_hz``、``fc_source``（recording/assumed/none）。
        ``meta``：录制级元信息（``dir``、``recordings``、``errors``、统计与
        截断标记等）。

    Raises
    ------
    FileNotFoundError
        目录不存在。
    ValueError
        参数非法、目录下没有可评测录制，或全部录制读取失败。
    """
    root = Path(dir)
    if not root.exists():
        raise FileNotFoundError(f"录制目录不存在：{root}")
    if not np.isfinite(float(slice_ms)) or float(slice_ms) <= 0:
        raise ValueError(f"slice_ms 必须为正数（毫秒），实际：{slice_ms!r}")
    slice_ms = float(slice_ms)
    if isinstance(max_slices, bool) or not isinstance(max_slices, (int, np.integer)) or int(max_slices) <= 0:
        raise ValueError(f"max_slices 必须为正整数，实际：{max_slices!r}")
    max_slices = int(max_slices)
    fc_assumed: float | None = None
    if fc_hz is not None:
        fc_assumed = float(fc_hz)
        if not np.isfinite(fc_assumed) or fc_assumed <= 0:
            raise ValueError(f"fc_hz 必须为正数（Hz），实际：{fc_hz!r}")

    root_abs = root.resolve()
    found = _discover(root)
    if not found:
        raise ValueError(
            f"目录下未找到可评测录制：{root_abs}（支持 SigMF：.sigmf-meta/.sigmf-data，"
            f"或 {' / '.join(sigmf.OTHER_SUFFIXES)}）"
        )

    slices: list[dict] = []
    recordings: list[dict] = []
    errors: list[dict] = []
    remaining = max_slices
    total_available = 0
    truncated = False

    for kind, path in found:
        if remaining <= 0:
            truncated = True
            break
        abs_path = path.resolve()
        rel = _rel(abs_path, root_abs)
        try:
            if kind == "sigmf":
                info = sigmf.probe_sigmf(abs_path)
                fs = float(info["sample_rate"])
                rec_fc: float | None = info["frequency"]
                n_total = int(info["total_samples"])
                fmt = "sigmf"
                meta_path: str | None = str(abs_path)
            else:
                iq, fs_raw, rec_fc = sigmf.load_recording(abs_path)
                n_total = int(iq.size)
                del iq  # 只为探测长度；实际切片在 run() 中惰性加载
                if fs_raw is None or not np.isfinite(float(fs_raw)) or float(fs_raw) <= 0:
                    raise ValueError(
                        "录制缺少有效采样率 fs_hz（.npy 不携带 fs；请改用 SigMF 或携带 fs 的 .mat/.npz）"
                    )
                fs = float(fs_raw)
                fmt = path.suffix.lower().lstrip(".")
                meta_path = None
        except Exception as exc:  # noqa: BLE001 - 单个录制失败不中断整体探测，记入 errors
            errors.append({"file": str(abs_path), "rel": rel, "error": f"{type(exc).__name__}: {exc}"})
            continue

        n_per = max(1, int(round(fs * slice_ms / 1000.0)))
        n_avail = int(np.ceil(n_total / n_per))
        total_available += n_avail
        take = min(n_avail, remaining)
        if take < n_avail:
            truncated = True

        # 中心频率：录制自带优先；缺失时用 --fc-hz 假定值；都没有则按 fc=None 评估
        if rec_fc is not None:
            fc_eff: float | None = float(rec_fc)
            fc_source = "recording"
        elif fc_assumed is not None:
            fc_eff = fc_assumed
            fc_source = "assumed"
        else:
            fc_eff = None
            fc_source = "none"

        for k in range(take):
            off = k * n_per
            n = min(n_per, n_total - off)
            short = n < n_per
            slices.append(
                {
                    "file": str(abs_path),
                    "rel": rel,
                    "format": fmt,
                    "meta_path": meta_path,
                    "slice_index": k,
                    "offset_samples": int(off),
                    "n_samples": int(n),
                    "t0_s": float(off) / fs,
                    "dur_ms": float(n) / fs * 1000.0,
                    "short": bool(short),
                    "whole_recording": bool(short and k == 0 and n_avail == 1),
                    "fs_hz": fs,
                    "fc_hz": fc_eff,
                    "fc_source": fc_source,
                }
            )
        remaining -= take
        recordings.append(
            {
                "file": str(abs_path),
                "rel": rel,
                "format": fmt,
                "fs_hz": fs,
                "fc_hz": (float(rec_fc) if rec_fc is not None else None),
                "fc_effective_hz": fc_eff,
                "fc_source": fc_source,
                "total_samples": int(n_total),
                "total_ms": float(n_total) / fs * 1000.0,
                "n_slices": int(take),
                "n_slices_available": int(n_avail),
                "truncated": bool(take < n_avail),
                "short_recording": bool(n_total < n_per),
            }
        )

    if not slices:
        detail = "；".join(f"{e['rel']}：{e['error']}" for e in errors[:5])
        raise ValueError(
            f"没有可用切片：{len(found)} 个录制全部读取失败"
            + (f"（{detail}{' 等' if len(errors) > 5 else ''}）" if detail else "")
        )

    n_no_fc = int(sum(1 for s in slices if s["fc_hz"] is None))
    meta: dict[str, Any] = {
        "dir": str(root_abs),
        "slice_ms": slice_ms,
        "max_slices": max_slices,
        "fc_hz_assumed": fc_assumed,
        "recordings": recordings,
        "errors": errors,
        "n_recordings_found": len(found),
        "n_recordings": len(recordings),
        "n_recordings_failed": len(errors),
        "n_recordings_skipped": max(0, len(found) - len(recordings) - len(errors)),
        "n_slices": len(slices),
        "n_slices_available": int(total_available),
        "truncated": bool(truncated or total_available > len(slices)),
        "n_no_fc": n_no_fc,
        "n_short_slices": int(sum(1 for s in slices if s["short"])),
        "n_whole_recording_slices": int(sum(1 for s in slices if s["whole_recording"])),
    }
    return slices, meta


# --------------------------------------------------------------------------- #
# 切片惰性加载（SigMF 分片读；其他格式整文件单条缓存）
# --------------------------------------------------------------------------- #
def _load_slice(slice_desc: dict, cache: dict[str, tuple[np.ndarray, float | None, float | None]]) -> np.ndarray:
    """按切片描述加载 IQ（SigMF 走 offset/count 分片；其他格式单条缓存后切片）。"""
    if slice_desc["format"] == "sigmf":
        iq, _fs, _fc, _info = sigmf.read_sigmf(
            slice_desc["meta_path"],
            offset=int(slice_desc["offset_samples"]),
            count=int(slice_desc["n_samples"]),
        )
        return iq
    key = slice_desc["file"]
    if key not in cache:
        cache.clear()  # 只保留当前非 SigMF 录制的整段 IQ，控制内存峰值
        cache[key] = sigmf.load_recording(key)
    iq, _fs, _fc = cache[key]
    off = int(slice_desc["offset_samples"])
    n = int(slice_desc["n_samples"])
    return np.asarray(iq[off : off + n], dtype=np.complex128)


# --------------------------------------------------------------------------- #
# 报告渲染
# --------------------------------------------------------------------------- #
def _render_md(result: dict, name: str) -> str:
    """把 ``run`` 的结果渲染为 Markdown 报告。"""
    lines: list[str] = []
    lines.append(f"# 真实录制疑似误收评测：{name}")
    lines.append("")
    lines.append(
        "> **口径**：无真值实测录制 → 本报告只统计「疑似高价值 / 疑似误收」比例，**不是**真实误报率；"
        "录制默认视为非高价值/负样本，若录制中含真实高价值信号会被保守计入误收。"
    )
    lines.append(
        f"> **请求 profile**：`{result['profile']}`；**切片**：{result['slice_ms']:g} ms × {result['n_slices']} 片"
        f"（计划 {result['n_slices_planned']}，失败 {result['n_slice_errors']}）；"
        f"**验收线**：max_fa_rate={result['max_fa_rate']:.2%}；**生成时间**：{result['generated_at']}"
    )
    lines.append(f"> **录制目录**：`{result['dir']}`")
    lines.append("")

    warnings = result.get("warnings") or []
    if warnings:
        lines.append("## ⚠ 注意")
        lines.append("")
        lines.extend(f"- {w}" for w in warnings)
        lines.append("")

    # ---- 总览 ----
    ci = result["fa_rate_ci95"]
    meta = result["meta"]
    lines.append("## 总览")
    lines.append("")
    overview = [
        ["录制数（成功 / 失败 / 因预算跳过）", f"{meta['n_recordings']} / {meta['n_recordings_failed']} / {meta['n_recordings_skipped']}"],
        ["切片数（计划 / 实际评估 / 读取或推理失败）", f"{result['n_slices_planned']} / {result['n_slices']} / {result['n_slice_errors']}"],
        ["切片长度", f"{result['slice_ms']:g} ms（短切片 {result['n_short_slices']}，整段兜底 {result['n_whole_recording_slices']}）"],
        ["疑似高价值（疑似误收）切片", f"{result['n_high_value']}"],
        ["疑似误收率（Wilson 95% CI）", f"{_pct(result['fa_rate'])} [{_pct(ci['low'])}, {_pct(ci['high'])}]"],
        ["验收线 max_fa_rate", f"{result['max_fa_rate']:.2%}"],
        ["结论", ("**FAIL：疑似误收率超过验收线**" if result["exceeded"] else "**PASS：疑似误收率未超验收线**")],
        ["无信号（no_signal）", f"{result['n_no_signal']}"],
        ["普通信号（ordinary）", f"{result['n_ordinary']}"],
        ["未知/拒判（unknown）", f"{result['n_unknown']}"],
        ["证据不足（evidence_insufficient）", f"{result['n_evidence_insufficient']}"],
        ["无 fc 切片（实评 / 计划）", f"{result['n_no_fc']} / {result['n_no_fc_planned']}（其中疑似高价值 {result['no_fc_stats']['n_high_value']}）"],
        ["profile 一致性", ("一致" if result["profile_mismatch"]["n"] == 0 else f"**不一致 {result['profile_mismatch']['n']} 片**；result_profile 分布：{result['profile_mismatch']['result_profiles']}")],
        ["执行方式", f"串行（workers={result['workers']}）"],
    ]
    lines.append(_md_table(["项", "值"], overview))
    lines.append("")

    # ---- 按录制 ----
    lines.append("## 按录制")
    lines.append("")
    rec_rows: list[list[Any]] = []
    for rec in result["by_recording"]:
        if rec.get("error"):
            rec_rows.append([rec["rel"], "—", 0, 0, "—", "—", "—", "—", "—", "—", f"读取失败：{rec['error']}"])
            continue
        vc = rec.get("verdicts") or {}
        notes = "；".join(rec.get("notes") or []) or "—"
        rec_rows.append(
            [
                rec["rel"],
                rec.get("format", "—"),
                rec["n_slices"],
                rec["n_high_value"],
                _pct(rec["fa_rate"]),
                vc.get("no_signal", 0),
                vc.get("ordinary", 0),
                vc.get("unknown", 0),
                vc.get("evidence_insufficient", 0),
                rec["n_no_fc"],
                notes,
            ]
        )
    lines.append(
        _md_table(
            ["录制", "格式", "切片", "疑似高价值", "误收率", "no_signal", "ordinary", "unknown", "evidence", "无 fc", "备注"],
            rec_rows,
        )
    )
    lines.append("")

    # ---- 误收明细 ----
    hv_rows = result.get("high_value_slices") or []
    lines.append("## 误收明细（疑似高价值切片，前 30）")
    lines.append("")
    if not hv_rows:
        lines.append(f"未发现疑似高价值切片（共评估 {result['n_slices']} 片）。")
    else:
        detail_rows: list[list[Any]] = []
        for i, row in enumerate(hv_rows[:30], start=1):
            detail_rows.append(
                [
                    i,
                    f"{row['t0_s']:.3f}",
                    row["rel"],
                    row["slice_index"],
                    row["family"] or "—",
                    row["pred_class"] or "—",
                    "—" if row["confidence"] is None else f"{row['confidence']:.3f}",
                    row["reason"] or "—",
                    "—" if row["fc_hz"] is None else f"{row['fc_hz'] / 1e6:.1f}",
                ]
            )
        lines.append(
            _md_table(
                ["#", "t0 (s)", "录制", "切片#", "判定族", "pred_class", "confidence", "reason", "fc (MHz)"],
                detail_rows,
            )
        )
        if len(hv_rows) > 30:
            lines.append("")
            lines.append(f"（仅列前 30 条，共 {len(hv_rows)} 条；完整列表见 JSON 的 `high_value_slices`。）")
    lines.append("")

    # ---- 原因分布 ----
    lines.append("## 原因分布")
    lines.append("")
    reason_rows: list[list[Any]] = []
    n = result["n_slices"]
    for reason, cnt in (result["reason_counts"] or {}).items():
        reason_rows.append([reason or "（空）", cnt, _pct(cnt / n if n else None)])
    lines.append(_md_table(["reason", "次数", "占比"], reason_rows))
    lines.append("")

    # ---- 判定与族分布 ----
    lines.append("## 判定分布与被判族分布")
    lines.append("")
    verdict_rows: list[list[Any]] = []
    vc_all = dict(result["verdict_counts"])
    vc_all.update(result.get("verdict_other") or {})
    for verdict, cnt in sorted(vc_all.items(), key=lambda kv: (-kv[1], kv[0])):
        verdict_rows.append([verdict, _VERDICT_ZH.get(verdict, "其他"), cnt, _pct(cnt / n if n else None)])
    lines.append(_md_table(["verdict", "含义", "次数", "占比"], verdict_rows))
    lines.append("")
    fam = result.get("family_counts") or {}
    if fam:
        fam_rows = [[k, v, _pct(v / result["n_high_value"] if result["n_high_value"] else None)] for k, v in fam.items()]
        lines.append("被判为高价值的族分布：")
        lines.append("")
        lines.append(_md_table(["族", "次数", "占疑似高价值比例"], fam_rows))
    else:
        lines.append("被判为高价值的族分布：无（没有疑似高价值切片）。")
    lines.append("")

    # ---- 口径与限制 ----
    lines.append("## 口径与限制")
    lines.append("")
    lines.extend(f"- {item}" for item in result.get("limitations") or [])
    lines.append("")
    lines.append("## 结论")
    lines.append("")
    lines.append(result["conclusion"])
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def _default_prefix(dir_path: Path) -> Path:
    if dir_path.is_file():
        name = dir_path.name
        for suf in (sigmf.SIGMF_META_SUFFIX, sigmf.SIGMF_DATA_SUFFIX, *sigmf.OTHER_SUFFIXES):
            if name.lower().endswith(suf):
                name = name[: -len(suf)]
                break
        else:
            name = dir_path.stem
    else:
        name = dir_path.resolve().name or "real"
    return config.REPORTS / f"real_{name}"


def run(
    dir: str | Path,
    out_prefix: str | Path | None = None,
    *,
    profile: str = DEFAULT_PROFILE,
    slice_ms: float = DEFAULT_SLICE_MS,
    max_slices: int = DEFAULT_MAX_SLICES,
    fc_hz: float | None = None,
    max_fa_rate: float = DEFAULT_MAX_FA_RATE,
    analyze_fn: Callable[..., dict] | None = None,
    workers: int = 1,
) -> dict:
    """对无标签真实录制执行「疑似误收」评测并写出 JSON/Markdown 报告。

    Parameters
    ----------
    dir:
        录制目录或单个录制文件（见 :func:`collect`）。
    out_prefix:
        输出前缀；自动追加 ``.json`` / ``.md``。``None`` 时默认
        ``reports/real_<目录名>``（见 ``newsig.config.REPORTS``）。
    profile:
        原样传给 ``pipeline.analyze(..., profile=profile)``；可选
        ``civil`` / ``hv9`` / ``hv9_proto``。
    slice_ms, max_slices, fc_hz:
        见 :func:`collect`。
    max_fa_rate:
        疑似误收率验收线（0~1）；``fa_rate > max_fa_rate`` 时 ``exceeded=True``。
    analyze_fn:
        推理函数，默认 ``pipeline.analyze``；签名需兼容
        ``analyze_fn(iq, fs_hz, fc_hz, profile=profile)``（测试注入用）。
    workers:
        并发读盘线程数（保留参数）；当前实现始终串行，仅校验并记录。

    Returns
    -------
    dict
        报告内容（与写入的 JSON 一致）；关键字段：``n_slices``、
        ``n_high_value``、``fa_rate``、``fa_rate_ci95``、``exceeded``、
        ``counts`` 类字段（``n_no_signal`` / ``n_ordinary`` / ``n_unknown`` /
        ``n_evidence_insufficient``）、``n_no_fc``、``by_recording``、
        ``high_value_slices``、``reason_counts``、``family_counts``、
        ``warnings``、``json_path``、``md_path``。

    Raises
    ------
    ValueError
        参数非法、目录为空/无可用录制、全部切片评测失败或 ``max_fa_rate`` 越界。
    FileNotFoundError
        目录不存在。
    """
    t_start = time.perf_counter()
    if profile not in PROFILES:
        raise ValueError(f"不支持的 profile={profile!r}（可选：{', '.join(PROFILES)}）")
    try:
        max_fa_rate = float(max_fa_rate)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"max_fa_rate 必须为 0~1 之间的数值，实际：{max_fa_rate!r}") from exc
    if not np.isfinite(max_fa_rate) or max_fa_rate < 0.0 or max_fa_rate > 1.0:
        raise ValueError(f"max_fa_rate 必须为 0~1 之间的数值，实际：{max_fa_rate!r}")
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or int(workers) < 1:
        raise ValueError(f"workers 必须为正整数，实际：{workers!r}")
    workers = int(workers)
    analyze = analyze_fn or pipeline.analyze

    slices, meta = collect(dir, slice_ms=slice_ms, max_slices=max_slices, fc_hz=fc_hz)

    prefix = _default_prefix(Path(dir)) if out_prefix is None else Path(out_prefix)
    if prefix.suffix.lower() in (".json", ".md"):
        prefix = prefix.with_suffix("")
    json_path = Path(str(prefix) + ".json")
    md_path = Path(str(prefix) + ".md")

    rows: list[dict] = []
    slice_errors: list[dict] = []
    cache: dict[str, tuple[np.ndarray, float | None, float | None]] = {}
    for sl in slices:
        try:
            iq = _load_slice(sl, cache)
            res = analyze(iq, float(sl["fs_hz"]), sl["fc_hz"], profile=profile)
            if not isinstance(res, dict):
                raise TypeError(f"analyze 返回类型应为 dict，实际为 {type(res).__name__}")
        except Exception as exc:  # noqa: BLE001 - 单切片失败不中断整体评测，记入 slice_errors
            slice_errors.append(
                {
                    "file": sl["file"],
                    "rel": sl["rel"],
                    "slice_index": int(sl["slice_index"]),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        res_meta = res.get("meta") if isinstance(res.get("meta"), dict) else {}
        res_profile = res_meta.get("profile")
        row: dict[str, Any] = {
            "file": sl["file"],
            "rel": sl["rel"],
            "slice_index": int(sl["slice_index"]),
            "t0_s": round(float(sl["t0_s"]), 6),
            "dur_ms": round(float(sl["dur_ms"]), 3),
            "short": bool(sl["short"]),
            "whole_recording": bool(sl["whole_recording"]),
            "fs_hz": float(sl["fs_hz"]),
            "fc_hz": (float(sl["fc_hz"]) if sl["fc_hz"] is not None else None),
            "fc_source": sl["fc_source"],
            "is_high_value": bool(res.get("is_high_value", False)),
            "verdict": _verdict_of(res),
            "family": res.get("family"),
            "pred_class": res.get("pred_class"),
            "reason": str(res.get("reason", "")),
            "confidence": _float_or_none(res.get("confidence")),
            "evidence": res.get("evidence"),
            "result_profile": (str(res_profile) if res_profile is not None else None),
        }
        row["profile_mismatch"] = bool(row["result_profile"] is not None and row["result_profile"] != profile)
        rows.append(row)

    n = len(rows)
    if n == 0:
        detail = "；".join(f"{e['rel']}#{e['slice_index']}：{e['error']}" for e in slice_errors[:5])
        raise ValueError(f"全部 {len(slices)} 片评测失败：{detail}{' 等' if len(slice_errors) > 5 else ''}")

    n_hv = int(sum(1 for r in rows if r["is_high_value"]))
    fa_rate = n_hv / n
    exceeded = bool(fa_rate > max_fa_rate)
    _rate, ci_lo, ci_hi = wilson_ci(n_hv, n)

    verdicts = Counter(r["verdict"] for r in rows)
    verdict_counts: dict[str, int] = {k: int(verdicts.get(k, 0)) for k in _VERDICT_ORDER}
    verdict_other: dict[str, int] = {str(k): int(v) for k, v in verdicts.items() if k not in _VERDICT_ORDER}

    reasons = Counter(r["reason"] for r in rows)
    reason_counts = {str(k): int(v) for k, v in sorted(reasons.items(), key=lambda kv: (-kv[1], str(kv[0])))}
    families = Counter(r["family"] for r in rows if r["is_high_value"] and r["family"] is not None)
    family_counts = {str(k): int(v) for k, v in sorted(families.items(), key=lambda kv: (-kv[1], str(kv[0])))}
    preds = Counter(r["pred_class"] for r in rows if r["pred_class"] is not None)
    pred_class_counts = {str(k): int(v) for k, v in sorted(preds.items(), key=lambda kv: (-kv[1], str(kv[0])))}

    no_fc_rows = [r for r in rows if r["fc_hz"] is None]
    no_fc_stats = {
        "n": len(no_fc_rows),
        "n_high_value": int(sum(1 for r in no_fc_rows if r["is_high_value"])),
        "verdicts": {str(k): int(v) for k, v in Counter(r["verdict"] for r in no_fc_rows).items()},
        "families": {str(k): int(v) for k, v in Counter(r["family"] for r in no_fc_rows if r["is_high_value"]).items()},
        "reasons": {str(k): int(v) for k, v in Counter(r["reason"] for r in no_fc_rows).items()},
    }

    result_profiles = Counter(r["result_profile"] for r in rows if r["result_profile"] is not None)
    mismatch_n = int(sum(1 for r in rows if r["profile_mismatch"]))
    mismatch_warning: str | None = None
    if mismatch_n:
        mismatch_warning = (
            f"结果 meta.profile 与请求 profile={profile!r} 不一致：{mismatch_n}/{n} 片"
            f"（result_profile 分布：{dict(result_profiles)}）。pipeline 可能尚未分发该 profile，"
            f"报告不能按“请求 profile 已生效”解读，请先确认 pipeline.analyze 支持 {profile!r}。"
        )

    # ---- 汇聚按录制统计 ----
    err_by_rel = Counter(e["rel"] for e in slice_errors)
    rec_stats: dict[str, dict] = {}
    for rm in meta["recordings"]:
        rec_stats[rm["rel"]] = {
            "file": rm["file"],
            "rel": rm["rel"],
            "format": rm["format"],
            "fs_hz": rm["fs_hz"],
            "fc_hz": rm["fc_hz"],
            "fc_effective_hz": rm["fc_effective_hz"],
            "fc_source": rm["fc_source"],
            "total_ms": round(float(rm["total_ms"]), 3),
            "n_slices_available": rm["n_slices_available"],
            "n_slices_planned": rm["n_slices"],
            "n_slices": 0,
            "n_high_value": 0,
            "fa_rate": 0.0,
            "n_no_fc": 0,
            "verdicts": {},
            "families": {},
            "n_slice_errors": int(err_by_rel.get(rm["rel"], 0)),
            "notes": [],
        }
    for r in rows:
        st = rec_stats.get(r["rel"])
        if st is None:  # 理论上不会发生；保持健壮
            st = {
                "file": r["file"],
                "rel": r["rel"],
                "format": "—",
                "n_slices_available": 0,
                "n_slices_planned": 0,
                "n_slices": 0,
                "n_high_value": 0,
                "fa_rate": 0.0,
                "n_no_fc": 0,
                "verdicts": {},
                "families": {},
                "n_slice_errors": 0,
                "notes": [],
            }
            rec_stats[r["rel"]] = st
        st["n_slices"] += 1
        if r["is_high_value"]:
            st["n_high_value"] += 1
            if r["family"]:
                st["families"][str(r["family"])] = int(st["families"].get(str(r["family"]), 0)) + 1
        st["verdicts"][r["verdict"]] = int(st["verdicts"].get(r["verdict"], 0)) + 1
        if r["fc_hz"] is None:
            st["n_no_fc"] += 1

    by_recording: list[dict] = []
    for rm in meta["recordings"]:
        st = rec_stats[rm["rel"]]
        st["fa_rate"] = round(st["n_high_value"] / st["n_slices"], 6) if st["n_slices"] else 0.0
        notes: list[str] = []
        if rm["short_recording"]:
            notes.append("总时长不足 1 片：按整段评估")
        elif rm["n_slices"] < rm["n_slices_available"]:
            notes.append(f"切片截断（可用 {rm['n_slices_available']} 片，计划 {rm['n_slices']} 片）")
        if st["n_no_fc"]:
            notes.append(f"{st['n_no_fc']} 片无 fc（按 fc=None 评估）")
        if st["n_slice_errors"]:
            notes.append(f"{st['n_slice_errors']} 片读取/推理失败")
        st["notes"] = notes
        by_recording.append(st)
    for e in meta["errors"]:
        by_recording.append(
            {
                "file": e["file"],
                "rel": e["rel"],
                "format": "—",
                "n_slices": 0,
                "n_high_value": 0,
                "fa_rate": 0.0,
                "n_no_fc": 0,
                "verdicts": {},
                "families": {},
                "n_slice_errors": 0,
                "notes": [f"读取失败：{e['error']}"],
                "error": e["error"],
            }
        )

    # ---- 告警 ----
    warnings: list[str] = []
    if meta["truncated"]:
        warnings.append(
            f"切片数受 --max-slices={max_slices} 限制：可用 {meta['n_slices_available']} 片，"
            f"计划 {len(slices)} 片（实际评估 {n} 片）；按录制顺序截断，未覆盖的录制/时段不计入本报告。"
        )
    if slice_errors:
        warnings.append(
            f"{len(slice_errors)} 片读取/推理失败，已从分母剔除（实际评估 {n}/{len(slices)} 片；详见 JSON 的 slice_errors）。"
        )
    if meta["errors"]:
        warnings.append(
            f"{len(meta['errors'])} 个录制读取失败并被跳过："
            + "；".join(f"{e['rel']}（{e['error']}）" for e in meta["errors"][:5])
            + (" 等" if len(meta["errors"]) > 5 else "")
        )
    if no_fc_stats["n"]:
        warnings.append(
            f"{no_fc_stats['n']} 片缺少中心频率（按 fc=None 评估）：规则不做频段否定，可能落到 "
            f"unknown/evidence_insufficient，不应直接解读为带内误收（其中疑似高价值 {no_fc_stats['n_high_value']} 片，详见 no_fc_stats）。"
        )
    if meta["n_short_slices"]:
        warnings.append(
            f"{meta['n_short_slices']} 片为短切片（总时长不足 1 片或长录制尾部不足 1 片），特征可信度下降。"
        )
    if mismatch_warning:
        warnings.append(mismatch_warning)
    if workers != 1:
        warnings.append(f"--workers={workers} 当前不改变执行方式：本实现为单进程串行（保留参数，结果不受影响）。")
    if exceeded:
        warnings.append(
            f"疑似误收率 {fa_rate:.2%}（{n_hv}/{n}）超过验收线 {max_fa_rate:.2%}：请复查规则/阈值，"
            "或确认录制中是否含真实高价值信号（无真值，结论仅为疑似）。"
        )

    generated_at = _iso_now()
    conclusion = (
        f"FAIL：疑似误收率 {fa_rate:.2%}（{n_hv}/{n}，95% CI [{_pct(ci_lo)}, {_pct(ci_hi)}]）"
        f"超过验收线 {max_fa_rate:.2%}；无真值，结论为「疑似误收率超线」，需人工复核误收明细与录制内容。"
        if exceeded
        else f"PASS：疑似误收率 {fa_rate:.2%}（{n_hv}/{n}，95% CI [{_pct(ci_lo)}, {_pct(ci_hi)}]）"
        f"未超过验收线 {max_fa_rate:.2%}；无真值，仅表示疑似误收率未超线"
        + ("（但 CI 上限已超线，样本量偏小，建议扩大样本后复评）。" if (ci_hi is not None and ci_hi > max_fa_rate) else "。")
    )

    hv_slices = [r for r in rows if r["is_high_value"]]
    result: dict[str, Any] = {
        "schema": "newsig-real-eval-v1",
        "tool": "newsig.scripts.eval_real",
        "generated_at": generated_at,
        "profile": profile,
        "dir": meta["dir"],
        "out_prefix": str(prefix),
        "json_path": str(json_path),
        "md_path": str(md_path),
        "elapsed_s": None,  # 写盘前回填
        "slice_ms": float(slice_ms),
        "max_slices": int(max_slices),
        "max_fa_rate": max_fa_rate,
        "fc_hz_assumed": meta["fc_hz_assumed"],
        "workers": workers,
        "n_slices_planned": len(slices),
        "n_slices": n,
        "n_slice_errors": len(slice_errors),
        "slice_errors": slice_errors,
        "n_high_value": n_hv,
        "fa_rate": fa_rate,
        "fa_rate_ci95": {"rate": round(fa_rate, 4), "low": ci_lo, "high": ci_hi, "z": 1.96, "method": "wilson"},
        "exceeded": exceeded,
        "verdict": "FAIL" if exceeded else "PASS",
        "verdict_counts": verdict_counts,
        "verdict_other": verdict_other,
        "n_no_signal": verdict_counts["no_signal"],
        "n_ordinary": verdict_counts["ordinary"],
        "n_unknown": verdict_counts["unknown"],
        "n_evidence_insufficient": verdict_counts["evidence_insufficient"],
        "n_no_fc": no_fc_stats["n"],
        "n_no_fc_planned": meta["n_no_fc"],
        "no_fc_stats": no_fc_stats,
        "n_short_slices": int(sum(1 for r in rows if r["short"])),
        "n_whole_recording_slices": int(sum(1 for r in rows if r["whole_recording"])),
        "reason_counts": reason_counts,
        "family_counts": family_counts,
        "pred_class_counts": pred_class_counts,
        "profile_mismatch": {
            "n": mismatch_n,
            "result_profiles": {str(k): int(v) for k, v in result_profiles.items()},
            "warning": mismatch_warning,
        },
        "meta": meta,
        "by_recording": by_recording,
        "high_value_slices": hv_slices,
        "rows": rows,
        "warnings": warnings,
        "limitations": list(LIMITATIONS),
        "conclusion": conclusion,
    }
    result["elapsed_s"] = round(time.perf_counter() - t_start, 3)

    name = Path(meta["dir"]).name or "real"
    md_text = _render_md(result, name)

    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    return result


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m newsig.scripts.eval_real",
        description="无标签真实录制「疑似误收」评测：切 20 ms 片 → pipeline.analyze → 疑似高价值比例/原因/族分布（无真值，仅疑似误收）。",
    )
    parser.add_argument("--dir", required=True, help="录制目录（递归含 .sigmf-meta 或 .mat/.npz/.npy），也接受单个录制文件")
    parser.add_argument("--out", default=None, help="输出前缀（默认 reports/real_<目录名>）；自动追加 .json/.md")
    parser.add_argument("--profile", choices=PROFILES, default=DEFAULT_PROFILE, help=f"分析口径，原样传给 pipeline.analyze（默认 {DEFAULT_PROFILE}）")
    parser.add_argument("--slice-ms", type=float, default=DEFAULT_SLICE_MS, help=f"切片长度 ms（默认 {DEFAULT_SLICE_MS:g}）")
    parser.add_argument("--max-slices", type=int, default=DEFAULT_MAX_SLICES, help=f"总切片数上限（默认 {DEFAULT_MAX_SLICES}）")
    parser.add_argument("--fc-hz", type=float, default=None, help="录制缺少中心频率时统一假定的 fc（Hz）；录制自带 fc 优先")
    parser.add_argument("--max-fa-rate", type=float, default=DEFAULT_MAX_FA_RATE, help=f"疑似误收率验收线（默认 {DEFAULT_MAX_FA_RATE}）；超线退出码 1")
    parser.add_argument("--workers", type=int, default=1, help="并发读盘线程数（保留参数：当前实现为单进程串行）")
    return parser


def main(argv: list[str] | None = None, *, analyze_fn: Callable[..., dict] | None = None) -> int:
    """CLI 入口；返回退出码：0 未超线，1 疑似误收率超线，2 输入/读取错误。

    ``analyze_fn`` 仅供测试注入（CLI 调用时为 None，即使用 ``pipeline.analyze``）。
    """
    args = _build_parser().parse_args(argv)
    try:
        result = run(
            args.dir,
            args.out,
            profile=args.profile,
            slice_ms=args.slice_ms,
            max_slices=args.max_slices,
            fc_hz=args.fc_hz,
            max_fa_rate=args.max_fa_rate,
            analyze_fn=analyze_fn,
            workers=args.workers,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[eval_real] 错误：{exc}", file=sys.stderr)
        return 2

    for w in result["warnings"]:
        print(f"[eval_real] 警告：{w}", file=sys.stderr)
    ci = result["fa_rate_ci95"]
    print(
        f"[eval_real] 录制 {result['meta']['n_recordings']} 个（失败 {result['meta']['n_recordings_failed']}），"
        f"切片 {result['n_slices']}（计划 {result['n_slices_planned']}，失败 {result['n_slice_errors']}）；"
        f"疑似高价值 {result['n_high_value']}，误收率 {result['fa_rate']:.2%}"
        f"（Wilson 95% CI [{_pct(ci['low'])}, {_pct(ci['high'])}]）；"
        f"验收线 {result['max_fa_rate']:.2%} → {result['verdict']}"
    )
    print(f"[eval_real] 报告：{result['json_path']} / {result['md_path']}")
    return 1 if result["exceeded"] else 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["collect", "run", "main", "DEFAULT_PROFILE", "PROFILES", "LIMITATIONS"]
