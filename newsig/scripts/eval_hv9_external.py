"""带标签外部数据集评测（eval_hv9_external，validation / test / development 角色）。

用途：当带标签的真实/外部数据集（SigMF 或 ``.mat/.npz/.npy`` + 清单）到位后，
按 hv9 口径逐条推理并汇总六项验收指标（检测率、误收率、型号准确率、证据不足
占比等），输出 JSON + Markdown 报告。**本脚本只评不调**：不做任何模型拟合、
温度标定或阈值调整；重标请使用 ``calibrate_hv9 --role validation``，并在新数据
上复验。

输入（二选一，:func:`collect` 统一为记录列表）：

1. 目录：含 ``dataset.json``（schema ``memsad-dataset-v1``），``records`` 每项含
   ``file`` / ``family`` / ``label`` / ``snr_db`` / ``fc_hz`` / ``fs_hz``；
2. CSV：列 ``path, family, label, snr_db, fc_hz``（``fs_hz``、``identifiable``
   可选）；``label`` 允许 ``high_value`` / ``ordinary`` / ``noise`` / ``unseen``
   或留空（由 ``family`` 推断）；``path`` 相对 CSV 所在目录或 ``--root`` 解析。

角色护栏（写入报告并影响告警）：

* ``validation``：验证集，可作调参参考（本脚本仍只评不调）；
* ``test``：测试集，锁定、只评不调；禁止用于拟合温度/阈值/模型选择；
* ``development``：开发集，报告显著警告「开发集数字不得作认证结论」。

已实现口径（见 ``newsig.hv9.metrics`` 与 ``newsig.hv9.rules``）：

* ``truth = family``（记录中的 ``family`` 即真值族）；``label`` 仅作为元信息保留；
* 记录中的 ``fc_hz`` / ``fs_hz`` 优先，缺失时取录制文件携带的值；两者皆缺
  ``fs_hz`` 时报错（无法做时间/带宽相关特征）；
* ``profile="hv9_proto"``（协议仿真口径）时，所有命中样本视为“可分辨型号”
  （``identifiable=True``），使 ``type_acc_identifiable`` 与 ``type_acc`` 一致。

用法::

    python -m newsig.scripts.eval_hv9_external --src data/val --out reports/ext_val --role validation
    python -m newsig.scripts.eval_hv9_external --src data/test.csv --role test --root D:\\data\\test_iq
    # 退出码：0 成功；2 输入/角色/读取错误

模块导出 :func:`collect`、:func:`evaluate`、:func:`run`、:func:`confidence_intervals`。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from newsig import config, pipeline
from newsig.eval import contract_audit
from newsig.eval.protocol import wilson_ci
from newsig.hv9 import metrics as hv9_metrics
from newsig.hv9 import rules as hv9_rules
from newsig.hv9 import sigmf
from newsig.taxonomy import HV9_HV_CLASSES, HV9_ORDINARY_CLASSES

PROFILES: tuple[str, ...] = ("civil", "hv9", "hv9_proto", "hv9_clean", "hv9_fusion", "hv9_standard")
DEFAULT_PROFILE = "hv9"
ROLES: tuple[str, ...] = ("validation", "test", "development")
DEFAULT_ROLE = "validation"
LABELS: tuple[str, ...] = ("high_value", "ordinary", "noise", "unseen")
DATASET_SCHEMA = "memsad-dataset-v1"

ROLE_DESCRIPTIONS: dict[str, str] = {
    "validation": "验证集（可调参参考；本脚本只评不调）",
    "test": "测试集（锁定，只评不调）",
    "development": "开发集（开发调试用，数字不得作认证结论）",
}
ROLE_DECLARATIONS: dict[str, str] = {
    "validation": "验证集：可用于调参/重标参考（如 calibrate_hv9 --role validation），但调参后的数字必须在新数据上复验；本脚本只做评测，不做拟合。",
    "test": "测试集（锁定）只评不调。开发回归结果与验收核对结果分别报告。",
    "development": "开发集：仅用于开发调试与回归排查，允许反复迭代；不代表泛化性能，禁止用于对外验收/认证结论。",
}
ROLE_WARNINGS: dict[str, str | None] = {
    "validation": None,
    "test": "test 集锁定：本报告只评不调；禁止用该数据调参（calibrate_hv9 --role test 会被拒绝）。",
    "development": "⚠ 开发集数字不得作认证结论：开发集允许反复调参/迭代，结果仅作 in-sample 参考；对外验收必须使用独立验证集或锁定 test 集重新评测。",
}

_HV_SET = set(HV9_HV_CLASSES)
_ORD_SET = set(HV9_ORDINARY_CLASSES)
_LOWER_BETTER = set(getattr(hv9_metrics, "LOWER_BETTER", {"false_accept", "undetermined"}))
_RATE_KEYS: tuple[str, ...] = ("pd_0_5db", "pd_10_15db", "false_accept", "type_acc", "undetermined")

LIMITATIONS: list[str] = [
    "外部数据集评测结果只对数据分布/采集条件/样本量所覆盖的范围有效；公开采集数据与目标场景的失配（频段、带宽、信噪比、调制细节）会直接影响指标。",
    "样本量较小时比例不稳定：请结合 Wilson 95% CI 与每族样本数（per_family / ordinary_by_family）解读，CI 很宽时不得仅凭点估计下结论。",
    "角色护栏：validation 可作调参参考；test 集锁定、只评不调（禁止用 test 做温度/阈值拟合或模型选择）；development 为开发集，数字不得作认证结论。",
    "fc 未知的记录按 fc=None 评估：规则不做频段否定，可能落入 unknown/evidence_insufficient，进而抬高 undetermined 或漏检；请尽量在数据中提供 fc_hz（记录或文件）。",
    "本脚本不做任何模型拟合或阈值调整（只评不调）；重标请使用 calibrate_hv9 --role validation，并在新数据上复验。",
    "记录加载/推理失败时脚本直接报错退出（不静默跳过样本），以免指标失真；请先修正数据，或以 --root 指定正确的相对路径根目录。",
    "仓库不内置真实录制数据；需自行准备符合 dataset.json（memsad-dataset-v1）或 CSV 列约定、且 IQ 可被 newsig.io / SigMF 读取的数据。",
    "若请求 profile=hv9_proto 而 pipeline 尚未分发该 profile，结果 meta.profile 会与请求不一致并在报告中告警；该报告不能按请求 profile 解读。",
]


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _json_default(obj: Any) -> Any:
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
    out = ["| " + " | ".join(_esc(h) for h in headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        out.append("| " + " | ".join(_esc("" if c is None else c) for c in row) + " |")
    return "\n".join(out)


def _verdict_of(result: dict) -> str:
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


def _normalize_roots(roots: Any) -> list[Path]:
    """把 ``roots`` 归一化为 Path 列表（接受 str/Path 或可迭代对象）。"""
    if roots is None:
        return []
    if isinstance(roots, (str, Path)):
        return [Path(roots)]
    return [Path(r) for r in roots]


def _infer_label(family: str) -> str:
    """由真值族推断 ``label``（``taxonomy.hv9_label_of`` 对未知族抛 KeyError，这里兜底为 unseen）。"""
    if family in _HV_SET:
        return "high_value"
    if family == "ordinary_noise":
        return "noise"
    if family in _ORD_SET:
        return "ordinary"
    return "unseen"


def _normalize_label(raw: Any, family: str, where: str) -> str:
    if raw is None:
        return _infer_label(family)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return _infer_label(family)
        lab = text.lower()
    else:
        raise ValueError(f"{where}：label 必须为字符串或留空，实际：{raw!r}")
    if lab not in LABELS:
        raise ValueError(
            f"{where}：label={raw!r} 非法（允许 {'/'.join(LABELS)}，或留空由 family 推断；"
            f"family={family!r}）"
        )
    return lab


def _opt_float(value: Any, name: str, where: str) -> float | None:
    """解析可选数值字段：None/空串 → None；非数值/NaN/Inf 抛 ValueError。"""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            out = float(text)
        except ValueError as exc:
            raise ValueError(f"{where}：{name}={value!r} 不是数值") from exc
    elif isinstance(value, bool):
        raise ValueError(f"{where}：{name} 必须为数值，实际：{value!r}")
    else:
        try:
            out = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{where}：{name} 必须为数值，实际：{value!r}") from exc
    if not np.isfinite(out):
        raise ValueError(f"{where}：{name} 必须为有限数值，实际：{value!r}")
    if name == "fs_hz" and out <= 0.0:
        raise ValueError(f"{where}：fs_hz 必须为正数，实际：{value!r}")
    return out


def _parse_bool(value: Any, where: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "y", "是"):
        return True
    if text in ("0", "false", "no", "n", "否"):
        return False
    raise ValueError(f"{where}：无法解析布尔值 {value!r}（可用 1/0、true/false、yes/no）")


def _resolve_file(raw: str, bases: list[Path], where: str) -> Path:
    """解析记录文件路径：绝对路径直接校验；相对路径依次在 bases 下查找。"""
    p = Path(raw).expanduser()
    if p.is_absolute():
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f"{where}：文件不存在：{p}")
    tried: list[str] = []
    for base in bases:
        cand = base / p
        tried.append(str(cand))
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(f"{where}：文件不存在：{raw}（已尝试：{'；'.join(tried[:4])}{' …' if len(tried) > 4 else ''}）")


# --------------------------------------------------------------------------- #
# 数据收集
# --------------------------------------------------------------------------- #
def _collect_csv(path: Path, roots: list[Path]) -> list[dict]:
    bases = [path.parent, *roots]
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise ValueError(f"CSV 为空或缺少表头：{path}")
            fieldmap: dict[str, str] = {}
            for name in reader.fieldnames:
                if name is not None and str(name).strip():
                    fieldmap[str(name).strip()] = name
            if "path" not in fieldmap and "file" not in fieldmap:
                raise ValueError(f"CSV 缺少 path 列：{path}（当前列：{list(fieldmap)}）")
            if "family" not in fieldmap and "truth" not in fieldmap:
                raise ValueError(f"CSV 缺少 family 列：{path}（当前列：{list(fieldmap)}）")

            def get(row: dict, names: tuple[str, ...]) -> Any:
                for nm in names:
                    if nm in fieldmap:
                        value = row.get(fieldmap[nm])
                        return "" if value is None else value
                return None

            records: list[dict] = []
            for row in reader:
                where = f"{path.name} 第 {reader.line_num} 行"
                file_raw = str(get(row, ("path", "file")) or "").strip()
                family_raw = str(get(row, ("family", "truth")) or "").strip()
                values = [row.get(fieldmap[k]) for k in fieldmap]
                if not file_raw and not family_raw and all(not str(v or "").strip() for v in values):
                    continue  # 跳过空行
                if not file_raw:
                    raise ValueError(f"{where}：缺少 path")
                if not family_raw:
                    raise ValueError(f"{where}：缺少 family")
                label = _normalize_label(get(row, ("label",)), family_raw, where)
                rec: dict[str, Any] = {
                    "file": str(_resolve_file(file_raw, bases, where)),
                    "raw_file": file_raw,
                    "family": family_raw,
                    "truth": family_raw,
                    "label": label,
                    "snr_db": _opt_float(get(row, ("snr_db",)), "snr_db", where),
                    "fc_hz": _opt_float(get(row, ("fc_hz",)), "fc_hz", where),
                    "fs_hz": _opt_float(get(row, ("fs_hz",)), "fs_hz", where),
                    "source": "csv",
                    "business_type": contract_audit.business(get(row, ("business_type", "businessType", "purpose"))),
                    "src": str(path.resolve()),
                }
                ident_raw = get(row, ("identifiable",))
                if ident_raw is not None and str(ident_raw).strip() != "":
                    rec["identifiable"] = _parse_bool(ident_raw, where)
                records.append(rec)
    except OSError as exc:
        raise FileNotFoundError(f"CSV 读取失败：{path}：{exc}") from exc
    if not records:
        raise ValueError(f"CSV 没有数据行：{path}")
    return records


def _collect_dataset_json(dataset_dir: Path, roots: list[Path]) -> list[dict]:
    dj = dataset_dir / "dataset.json"
    if not dj.is_file():
        raise ValueError(
            f"目录缺少 dataset.json：{dataset_dir}（带标签外部评测支持含 dataset.json 的目录，"
            f"或 CSV 文件；dataset schema：{DATASET_SCHEMA}）"
        )
    try:
        data = json.loads(dj.read_text(encoding="utf-8"))
    except OSError as exc:
        raise FileNotFoundError(f"dataset.json 读取失败：{dj}：{exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"dataset.json 不是合法 JSON：{dj}：{exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"dataset.json 顶层必须为 JSON 对象：{dj}")
    schema = data.get("schema")
    if schema is not None and str(schema).strip() != DATASET_SCHEMA:
        raise ValueError(f"{dj}：不支持的 schema={schema!r}（期望 {DATASET_SCHEMA}）")
    recs = data.get("records")
    if not isinstance(recs, list) or not recs:
        raise ValueError(f"{dj}：缺少非空 records 列表")
    bases = [dataset_dir, *roots]
    records: list[dict] = []
    for i, r in enumerate(recs):
        where = f"dataset.json records[{i}]"
        if not isinstance(r, dict):
            raise ValueError(f"{where} 不是 JSON 对象")
        file_raw = str(r.get("file", r.get("path", "")) or "").strip()
        family_raw = str(r.get("family", r.get("truth", "")) or "").strip()
        if not file_raw:
            raise ValueError(f"{where}：缺少 file")
        if not family_raw:
            raise ValueError(f"{where}：缺少 family")
        label = _normalize_label(r.get("label"), family_raw, where)
        rec: dict[str, Any] = {
            "file": str(_resolve_file(file_raw, bases, where)),
            "raw_file": file_raw,
            "family": family_raw,
            "truth": family_raw,
            "label": label,
            "snr_db": _opt_float(r.get("snr_db"), "snr_db", where),
            "fc_hz": _opt_float(r.get("fc_hz"), "fc_hz", where),
            "fs_hz": _opt_float(r.get("fs_hz"), "fs_hz", where),
            "source": "dataset.json",
            "business_type": contract_audit.business(r.get("business_type") or r.get("businessType") or r.get("purpose")),
            "src": str(dj.resolve()),
        }
        if r.get("identifiable") is not None:
            rec["identifiable"] = _parse_bool(r.get("identifiable"), where)
        records.append(rec)
    return records


def collect(src: str | Path, roots: Any = ()) -> list[dict]:
    """收集带标签外部数据集的记录列表。

    Parameters
    ----------
    src:
        含 ``dataset.json`` 的目录，或 CSV 文件（列：``path, family, label,
        snr_db, fc_hz``，可选 ``fs_hz`` / ``identifiable``）。
    roots:
        额外的相对路径解析根目录（可迭代或单个路径）；解析顺序为
        “清单所在目录 → roots”。

    Returns
    -------
    list[dict]
        统一记录：``file``（解析后的绝对路径）、``raw_file``、``family``、
        ``truth``（== family）、``label``、``snr_db``、``fc_hz``、``fs_hz``、
        ``source``（csv / dataset.json）、``src``；若清单给出 ``identifiable``
        则保留。

    Raises
    ------
    FileNotFoundError
        ``src`` 或某条记录指向的 IQ 文件不存在。
    ValueError
        不支持的 src 类型、清单/CSV 缺列或字段非法、空数据集。
    """
    src_path = Path(src)
    root_paths = _normalize_roots(roots)
    if not src_path.exists():
        raise FileNotFoundError(f"数据源不存在：{src_path}")
    if src_path.is_dir():
        return _collect_dataset_json(src_path, root_paths)
    if src_path.suffix.lower() == ".csv":
        return _collect_csv(src_path, root_paths)
    raise ValueError(
        f"不支持的 src：{src_path}（需为含 dataset.json 的目录，或 CSV 文件；"
        f"dataset schema：{DATASET_SCHEMA}）"
    )


# --------------------------------------------------------------------------- #
# 推理与指标
# --------------------------------------------------------------------------- #
def evaluate(
    records: list[dict],
    *,
    profile: str = DEFAULT_PROFILE,
    analyze_fn: Callable[..., dict] | None = None,
) -> list[dict]:
    """逐条加载 IQ 并推理，返回 ``hv9.metrics.summarize`` 所需的 rows。

    Parameters
    ----------
    records:
        :func:`collect` 返回的记录（或同构 dict：至少含 ``file``、``truth``）。
    profile:
        原样传给 ``pipeline.analyze(..., profile=profile)``。
    analyze_fn:
        推理函数，默认 ``pipeline.analyze``；签名需兼容
        ``analyze_fn(iq, fs_hz, fc_hz, profile=profile)``（测试注入用）。

    Returns
    -------
    list[dict]
        每条形如 ``{file, truth, family, pred_class, label, snr_db, fc_hz,
        fs_hz, is_high_value, reason, confidence, verdict, evidence,
        result_profile, identifiable?}``；其中 ``family`` 为**预测族**（与
        ``hv9.metrics`` 约定一致），``truth`` 为真值族。

    Raises
    ------
    ValueError
        ``profile`` 非法、记录格式非法、加载/推理失败或缺少有效 ``fs_hz``。
    """
    if profile not in PROFILES:
        raise ValueError(f"不支持的 profile={profile!r}（可选：{', '.join(PROFILES)}）")
    analyze = analyze_fn or pipeline.analyze
    rows: list[dict] = []
    for rec in records:
        if not isinstance(rec, dict) or not rec.get("file") or not rec.get("truth"):
            raise ValueError(f"记录格式非法（需含 file 与 truth）：{rec!r}")
        file_path = str(rec["file"])
        try:
            iq, fs_file, fc_file = sigmf.load_recording(file_path)
        except (FileNotFoundError, ValueError) as exc:
            raise ValueError(f"记录加载失败（{file_path}）：{exc}") from exc
        fs_raw = rec.get("fs_hz") if rec.get("fs_hz") is not None else fs_file
        if fs_raw is None or not np.isfinite(float(fs_raw)) or float(fs_raw) <= 0:
            raise ValueError(f"记录缺少有效采样率 fs_hz（记录与文件均未提供）：{file_path}")
        fs = float(fs_raw)
        fc_raw = rec.get("fc_hz") if rec.get("fc_hz") is not None else fc_file
        fc: float | None = None
        if fc_raw is not None and np.isfinite(float(fc_raw)):
            fc = float(fc_raw)
        try:
            res = analyze(np.asarray(iq, dtype=np.complex128), fs, fc, profile=profile)
        except Exception as exc:  # noqa: BLE001 - 统一包装为带文件名的错误
            raise ValueError(f"记录推理失败（{file_path}）：{type(exc).__name__}: {exc}") from exc
        if not isinstance(res, dict):
            raise ValueError(f"analyze 返回类型应为 dict，实际为 {type(res).__name__}（{file_path}）")

        res_meta = res.get("meta") if isinstance(res.get("meta"), dict) else {}
        res_profile = res_meta.get("profile")
        row: dict[str, Any] = {
            "file": file_path,
            "truth": rec["truth"],
            "business_type": rec.get("business_type", ""),
            "decision_present": isinstance(res.get("is_high_value"), (bool, np.bool_)),
            "family": res.get("family"),  # 预测族（metrics 约定）
            "pred_class": res.get("pred_class"),
            "label": rec.get("label"),
            "snr_db": rec.get("snr_db"),
            "fc_hz": fc,
            "fs_hz": fs,
            "is_high_value": bool(res.get("is_high_value", False)),
            "reason": str(res.get("reason", "")),
            "quality_flags": res.get("quality_flags", []),
            "confidence": _float_or_none(res.get("confidence")),
            "verdict": _verdict_of(res),
            "evidence": res.get("evidence"),
            "result_profile": (str(res_profile) if res_profile is not None else None),
        }
        if profile == "hv9_proto":
            row["identifiable"] = True
        elif rec.get("identifiable") is not None:
            row["identifiable"] = bool(rec["identifiable"])
        rows.append(row)
    return rows


def _row_confusable(row: dict) -> bool:
    """与 ``metrics._is_confusable`` 同口径：行内 identifiable 优先，否则用规则判断。"""
    if "identifiable" in row and row["identifiable"] is not None:
        return not bool(row["identifiable"])
    return bool(hv9_rules.is_confusable_truth(row.get("truth"), row.get("fc_hz")))


def _ci_item(k: int, n: int, name: str) -> dict[str, Any]:
    rate, low, high = wilson_ci(int(k), int(n))
    return {
        "name": name,
        "k": int(k),
        "n": int(n),
        "value": (round(k / n, 4) if n else None),
        "low": low,
        "high": high,
    }


def confidence_intervals(rows: list[dict]) -> dict[str, dict]:
    """按 hv9 验收口径从 rows 计算关键指标及 Wilson 95% 置信区间。

    与 ``newsig.hv9.metrics.summarize`` 的定义保持一致（检测率按 snr 分组、
    误收率按 ordinary 行、型号准确率按命中行、证据不足按全部行）。样本数 n=0
    时点估计与 CI 为 ``None``。
    """
    hv_rows = [r for r in rows if r.get("truth") in _HV_SET]
    ord_rows = [r for r in rows if r.get("truth") not in _HV_SET]
    sub05 = [r for r in hv_rows if r.get("snr_db") in (0, -5, 0.0, -5.0)]
    sub1015 = [r for r in hv_rows if r.get("snr_db") in (-10, -15, -10.0, -15.0)]
    hit05 = sum(1 for r in sub05 if r.get("is_high_value"))
    hit1015 = sum(1 for r in sub1015 if r.get("is_high_value"))
    hit_rows = [r for r in hv_rows if r.get("is_high_value")]
    type_ok = sum(1 for r in hit_rows if r.get("family") == r.get("truth"))
    ident_hit = [r for r in hit_rows if not _row_confusable(r)]
    ident_ok = sum(1 for r in ident_hit if r.get("family") == r.get("truth"))
    n_fa = sum(1 for r in ord_rows if r.get("is_high_value"))
    n_undet = sum(1 for r in rows if str(r.get("reason", "")).startswith(("no_fc", "too_short")))
    return {
        "pd_0_5db": _ci_item(hit05, len(sub05), "检测率 pd_0_5db（snr ∈ {0,-5} dB 的 HV 样本）"),
        "pd_10_15db": _ci_item(hit1015, len(sub1015), "检测率 pd_10_15db（snr ∈ {-10,-15} dB 的 HV 样本）"),
        "false_accept": _ci_item(n_fa, len(ord_rows), "普通类误收率 false_accept（ordinary 样本）"),
        "type_acc": _ci_item(type_ok, len(hit_rows), "型号识别准确率 type_acc（命中 HV 样本）"),
        "type_acc_identifiable": _ci_item(ident_ok, len(ident_hit), "可分辨型号识别准确率 type_acc_identifiable"),
        "undetermined": _ci_item(n_undet, len(rows), "证据不足占比 undetermined（全部样本）"),
    }


# --------------------------------------------------------------------------- #
# 报告
# --------------------------------------------------------------------------- #
def _source_desc(src_path: Path) -> tuple[str, str]:
    """返回 (kind, 中文说明)。"""
    if src_path.is_dir():
        return "dataset.json", "含 dataset.json（memsad-dataset-v1）的目录"
    if src_path.suffix.lower() == ".csv":
        return "csv", "CSV 文件（列：path, family, label, snr_db, fc_hz）"
    return "unknown", "未知来源"


def _default_prefix(src_path: Path) -> Path:
    name = src_path.resolve().name if src_path.is_dir() else src_path.stem
    return config.REPORTS / f"external_{name}"


def _build_md(result: dict, name: str) -> str:
    summary = result["summary"]
    role = result["role"]
    title = f"hv9 外部数据评测：{name}（{role}）"
    body = hv9_metrics.format_md(summary, title=title)

    header: list[str] = [""]
    header.append(
        f"> **数据源**：`{result['source']['src']}`（{result['source']['kind']}）；"
        f"**样本数**：{result['n_evaluated']}（记录 {result['n_records']}）；"
        f"**角色**：`{role}`（{ROLE_DESCRIPTIONS[role]}）；**profile**：`{result['profile']}`；"
        f"**生成时间**：{result['generated_at']}"
    )
    header.append(">")
    header.append(f"> **角色声明**：{ROLE_DECLARATIONS[role]}")
    role_warning = result.get("role_warning")
    if role_warning:
        header.append(">")
        header.append(f"> **{role_warning}**")
    header.append("")

    header.extend(contract_audit.render(result["contract_audit"]))
    body_lines = body.splitlines()
    if body_lines and body_lines[0].startswith("# "):
        md_lines = [body_lines[0], *header, *body_lines[1:]]
    else:  # 理论上 format_md 以 H1 开头；兜底
        md_lines = [f"# {title}", *header, *body_lines]
    md_lines.append("")

    if result["warnings"]:
        md_lines.append("## ⚠ 注意")
        md_lines.append("")
        md_lines.extend(f"- {w}" for w in result["warnings"])
        md_lines.append("")

    # 置信区间
    md_lines.append("## 置信区间（Wilson 95%）")
    md_lines.append("")
    ci_rows: list[list[Any]] = []
    for key, item in result["ci95"].items():
        ci_rows.append(
            [
                key,
                item["name"],
                f"{item['k']} / {item['n']}",
                _pct(item["value"]),
                ("—" if item["low"] is None else f"[{_pct(item['low'])}, {_pct(item['high'])}]"),
            ]
        )
    md_lines.append(_md_table(["指标", "口径", "k / n", "点估计", "95% CI"], ci_rows))
    md_lines.append("")

    # 来源、角色与限制
    md_lines.append("## 来源、角色与限制")
    md_lines.append("")
    md_lines.append(f"- 数据源：`{result['source']['src']}`（{result['source']['kind']}）；解析根目录：{result['source']['roots'] or '无（仅清单所在目录）'}。")
    md_lines.append(f"- 角色：`{role}` —— {ROLE_DECLARATIONS[role]}")
    md_lines.append(f"- 口径参数：profile=`{result['profile']}`；truth=family；label 仅作元信息保留；记录 fc/fs 优先于文件。")
    if result["profile_mismatch"]["n"]:
        md_lines.append(f"- **profile 不一致**：{result['profile_mismatch']['n']} 条结果 meta.profile 与请求不一致（{result['profile_mismatch']['result_profiles']}）。")
    if result["n_no_fc"]:
        md_lines.append(f"- **无 fc 记录**：{result['n_no_fc']} 条记录按 fc=None 评估（规则不做频段否定）。")
    md_lines.extend(f"- {item}" for item in result["limitations"])
    md_lines.append("")
    md_lines.append("## 结论")
    md_lines.append("")
    n_pass = sum(1 for c in summary["checks"].values() if c["pass"])
    n_ck = len(summary["checks"])
    md_lines.append(
        f"验收核对结果为{result['contract_audit']['status']}。开发回归项通过 {n_pass}/{n_ck}。"
        + f" 角色=`{role}`"
        + ("；**开发集数字不得作认证结论**。" if role == "development" else "。")
    )
    md_lines.append("")
    return "\n".join(md_lines)


def run(
    src: str | Path,
    out_prefix: str | Path | None = None,
    *,
    profile: str = DEFAULT_PROFILE,
    role: str = DEFAULT_ROLE,
    roots: Any = (),
    analyze_fn: Callable[..., dict] | None = None,
) -> dict:
    """评测带标签外部数据集并写出 JSON/Markdown 报告（只评不调）。

    Parameters
    ----------
    src:
        含 ``dataset.json`` 的目录或 CSV 文件（见 :func:`collect`）。
    out_prefix:
        输出前缀；自动追加 ``.json`` / ``.md``。``None`` 时默认
        ``reports/external_<名称>``。
    profile:
        原样传给 ``pipeline.analyze(..., profile=profile)``。
    role:
        ``validation``（可调参参考）/ ``test``（锁定，只评不调）/
        ``development``（开发集；报告显著警告，不得作认证结论）。
    roots:
        额外的相对路径解析根目录。
    analyze_fn:
        推理函数，默认 ``pipeline.analyze``（测试注入用）。

    Returns
    -------
    dict
        报告内容（与 JSON 一致）：``summary``（``metrics.summarize`` 结果）、
        ``ci95``、``role``、``role_warning``、``source``、``records``、
        ``warnings``、``json_path``、``md_path`` 等。

    Raises
    ------
    ValueError
        ``profile`` / ``role`` 非法、数据集为空或记录加载/推理失败。
    FileNotFoundError
        数据源或记录文件不存在。
    """
    t_start = time.perf_counter()
    if profile not in PROFILES:
        raise ValueError(f"不支持的 profile={profile!r}（可选：{', '.join(PROFILES)}）")
    role = str(role or DEFAULT_ROLE).strip().lower()
    if role not in ROLES:
        raise ValueError(f"不支持的 role={role!r}（可选：{', '.join(ROLES)}）")
    src_path = Path(src)
    root_paths = _normalize_roots(roots)

    records = collect(src_path, roots=root_paths)
    if not records:
        raise ValueError(f"数据集为空：{src_path}")
    rows = evaluate(records, profile=profile, analyze_fn=analyze_fn)
    if not rows:
        raise ValueError(f"评测结果为空：{src_path}")

    summary = hv9_metrics.summarize(rows)
    ci = confidence_intervals(rows)

    kind, _kind_desc = _source_desc(src_path)
    name = src_path.resolve().name if src_path.is_dir() else src_path.stem
    if out_prefix is None:
        prefix = _default_prefix(src_path)
    else:
        prefix = Path(out_prefix)
        if prefix.suffix.lower() in (".json", ".md"):
            prefix = prefix.with_suffix("")
    json_path = Path(str(prefix) + ".json")
    md_path = Path(str(prefix) + ".md")

    result_profiles = Counter(r["result_profile"] for r in rows if r["result_profile"] is not None)
    mismatch_n = int(sum(1 for r in rows if r["result_profile"] is not None and r["result_profile"] != profile))
    mismatch_warning: str | None = None
    if mismatch_n:
        mismatch_warning = (
            f"结果 meta.profile 与请求 profile={profile!r} 不一致：{mismatch_n}/{len(rows)} 条"
            f"（result_profile 分布：{dict(result_profiles)}）。pipeline 可能尚未分发该 profile，"
            f"本报告不能按“请求 profile 已生效”解读，请先确认 pipeline.analyze 支持 {profile!r}。"
        )
    n_no_fc = int(sum(1 for r in rows if r["fc_hz"] is None))

    warnings: list[str] = []
    role_warning = ROLE_WARNINGS[role]
    if role_warning:
        warnings.append(role_warning)
    if mismatch_warning:
        warnings.append(mismatch_warning)
    if n_no_fc:
        warnings.append(
            f"{n_no_fc}/{len(rows)} 条记录缺少 fc（按 fc=None 评估）：规则不做频段否定，可能抬高 undetermined 或漏检；"
            "请确认数据是否应提供 fc_hz（记录或文件）。"
        )
    failed_checks = [
        f"{k}: {c['value']}（目标 {'≤' if k in _LOWER_BETTER else '≥'} {c['target']}）"
        for k, c in summary.get("checks", {}).items()
        if not c.get("pass")
    ]
    if failed_checks:
        warnings.append("开发回归项未全部通过：" + "；".join(failed_checks))

    generated_at = _iso_now()
    result: dict[str, Any] = {
        "schema": "newsig-hv9-external-eval-v1",
        "tool": "newsig.scripts.eval_hv9_external",
        "generated_at": generated_at,
        "profile": profile,
        "role": role,
        "role_description": ROLE_DESCRIPTIONS[role],
        "role_declaration": ROLE_DECLARATIONS[role],
        "role_warning": role_warning,
        "source": {
            "src": str(src_path.resolve()),
            "kind": kind,
            "roots": [str(r.resolve()) for r in root_paths],
            "n_records": len(records),
        },
        "n_records": len(records),
        "n_evaluated": len(rows),
        "n_no_fc": n_no_fc,
        "profile_mismatch": {
            "n": mismatch_n,
            "result_profiles": {str(k): int(v) for k, v in result_profiles.items()},
            "warning": mismatch_warning,
        },
        "summary": summary,
        "contract_audit": contract_audit.audit(rows, role, mismatch=bool(mismatch_n)),
        "ci95": ci,
        "records": records,
        "warnings": warnings,
        "limitations": list(LIMITATIONS),
        "out_prefix": str(prefix),
        "json_path": str(json_path),
        "md_path": str(md_path),
        "elapsed_s": None,
    }
    md_text = _build_md(result, name)
    result["elapsed_s"] = round(time.perf_counter() - t_start, 3)
    # 重新渲染以纳入最终 elapsed（若未来 md 引用）；当前 md 不引用 elapsed，无需二次渲染
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    return result


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m newsig.scripts.eval_hv9_external",
        description="带标签外部数据集评测（只评不调）：dataset.json 目录或 CSV → hv9 指标 + 角色护栏 + 置信区间。",
    )
    parser.add_argument("--src", required=True, help="数据源：含 dataset.json（memsad-dataset-v1）的目录，或 CSV 文件")
    parser.add_argument("--out", default=None, help="输出前缀（默认 reports/external_<名称>）；自动追加 .json/.md")
    parser.add_argument("--profile", choices=PROFILES, default=DEFAULT_PROFILE, help=f"分析口径，原样传给 pipeline.analyze（默认 {DEFAULT_PROFILE}）")
    parser.add_argument("--role", choices=ROLES, default=DEFAULT_ROLE, help="数据角色：validation（可调参参考）/ test（锁定，只评不调）/ development（开发集，警告）")
    parser.add_argument("--root", action="append", default=[], help="相对路径解析根目录（可多次；先查清单所在目录，再查 roots）")
    return parser


def main(argv: list[str] | None = None, *, analyze_fn: Callable[..., dict] | None = None) -> int:
    """CLI 入口；成功返回 0，输入/读取/推理错误返回 2。

    ``analyze_fn`` 仅供测试注入（CLI 调用时为 None，即使用 ``pipeline.analyze``）。
    """
    args = _build_parser().parse_args(argv)
    try:
        result = run(
            args.src,
            args.out,
            profile=args.profile,
            role=args.role,
            roots=args.root or (),
            analyze_fn=analyze_fn,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[eval_hv9_external] 错误：{exc}", file=sys.stderr)
        return 2

    for w in result["warnings"]:
        print(f"[eval_hv9_external] 警告：{w}", file=sys.stderr)
    summary = result["summary"]
    measured = summary["measured"]
    n_pass = sum(1 for c in summary["checks"].values() if c["pass"])
    n_ck = len(summary["checks"])
    print(
        f"[eval_hv9_external] 角色={result['role']}；profile={result['profile']}；样本 {result['n_evaluated']}；"
        f"开发回归项 {n_pass}/{n_ck}，验收核对结果为{result['contract_audit']['status']}"
    )
    print("[eval_hv9_external] " + " ".join(f"{k}={v * 100:.1f}%" for k, v in measured.items()))
    print(f"[eval_hv9_external] 报告：{result['json_path']} / {result['md_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "collect",
    "evaluate",
    "run",
    "main",
    "confidence_intervals",
    "PROFILES",
    "ROLES",
    "DEFAULT_PROFILE",
    "DEFAULT_ROLE",
    "ROLE_DESCRIPTIONS",
    "ROLE_DECLARATIONS",
    "ROLE_WARNINGS",
    "LIMITATIONS",
]
