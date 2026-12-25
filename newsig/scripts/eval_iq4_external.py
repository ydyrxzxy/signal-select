"""第四轮 IQ 数据清洗仿真实验外部评测（跨生成器 / 跨采样率 / 无 fc）。

数据来源：``hq-liu123/iq-cleaning-simulation`` 发布包
``三项清洗工作台/01_IQ数据清洗/方案三_神经网络自适应门限/第四轮IQ数据清洗仿真实验/输入数据``
（发布 zip 解压到 ``data/iq4/raw``，不随 git 提交）。每个 MAT 为 25 个等长块，
``labels`` 1 = 含高价值信号（link4a / link11 / link16 / link22 / starlink），
0 = 纯噪声；MAT 只含 ``iq / fs / blockSamples / snrDb / labels``，**没有 fc 字段**。

评测口径：对每个块调用 ``newsig.pipeline.analyze(block, fs, fc=None, profile=...)``，
以 ``is_high_value`` 作为清洗保留/剔除判决；指标与官方 V2.0 清洗口径（同数据同块）
对齐：准确率、信号保留率、噪声剔除率、误删、误留、F1、保留集信号占比；
另给按族/按 SNR/按批次、命中型号正确率与判定依据分布。

用法::

    python -m newsig.scripts.eval_iq4_external --workers 8
    python -m newsig.scripts.eval_iq4_external --profiles hv9,hv9_fusion --batches 1

与官方统计的差异提示：官方 V2.0 是二进制「信号/噪声」判决（单任务），
newsig 的高价值口径同时判 9 族型号；在缺 fc 时 Link22 会被高带类型先验归并为
Link4A，因此型号表同时给「严格型号正确率」与「先验归并后正确率」。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from newsig import __version__
from newsig import pipeline

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data" / "iq4" / "raw"
DEFAULT_OUT = ROOT / "reports" / "iq4_external"
DEFAULT_PROFILES = "civil,hv9,hv9_proto,hv9_clean,hv9_fusion,hv9_standard"
PROFILE_ZH = {
    "civil": "旧民用口径（entel_fm+starlink）",
    "hv9": "9 族口径（v0.3.1）",
    "hv9_proto": "9 族协议仿真口径（v0.4.0）",
    "hv9_clean": "清洗数据增强口径 hv9_clean（v0.4.0 实验）",
    "hv9_fusion": "融合实验口径 hv9_fusion（v0.5.0 实验）",
    "hv9_standard": "标准筛选口径 hv9_standard（SNR≥5 dB 二分类）",
}
FAMILIES = ("link4a", "link11", "link16", "link22", "starlink")
FAMILY_ZH = {
    "link4a": "Link4A",
    "link11": "Link11",
    "link16": "Link16",
    "link22": "Link22",
    "starlink": "Starlink",
}
SNRS = (-16, -8, 0, 8)

# 官方统计（第 4 轮仓库 统计/总体对照.csv、分类别.csv、分信噪比.csv 的 V2.0 / V1.0 列）。
# 保留/剔除口径与这里一致：标签 1=含信号 → 应保留；0=纯噪声 → 应剔除。
REFERENCE = {
    "source": (
        "hq-liu123/iq-cleaning-simulation · 第四轮IQ数据清洗仿真实验 · 统计/总体对照.csv、"
        "分类别.csv、分信噪比.csv（V2.0 神经网络自适应门限 / V1.0 循环谱动态门限）"
    ),
    "v2": {
        "overall": {
            "n": 3000, "n_signal": 797, "n_noise": 2203, "kept": 801, "dropped": 2199,
            "correct_keep": 793, "correct_drop": 2195, "false_drop": 4, "false_keep": 8,
            "accuracy": 0.996, "signal_retention": 0.99498, "noise_rejection": 0.99637,
            "kept_signal_ratio": 0.99001, "signal_false_drop_rate": 0.00502,
            "noise_false_keep_rate": 0.00363, "f1": 0.99249,
        },
        "by_family": {
            "link4a": {"n": 600, "n_signal": 161, "n_noise": 439, "accuracy": 0.99333,
                       "false_drop": 2, "false_keep": 2, "signal_retention": 0.98758,
                       "noise_rejection": 0.99544},
            "link11": {"n": 600, "n_signal": 150, "n_noise": 450, "accuracy": 0.99667,
                       "false_drop": 0, "false_keep": 2, "signal_retention": 1.0,
                       "noise_rejection": 0.99556},
            "link16": {"n": 600, "n_signal": 158, "n_noise": 442, "accuracy": 0.99,
                       "false_drop": 2, "false_keep": 4, "signal_retention": 0.98734,
                       "noise_rejection": 0.99095},
            "link22": {"n": 600, "n_signal": 179, "n_noise": 421, "accuracy": 1.0,
                       "false_drop": 0, "false_keep": 0, "signal_retention": 1.0,
                       "noise_rejection": 1.0},
            "starlink": {"n": 600, "n_signal": 149, "n_noise": 451, "accuracy": 1.0,
                         "false_drop": 0, "false_keep": 0, "signal_retention": 1.0,
                         "noise_rejection": 1.0},
        },
        "by_snr": {
            "-16": {"n": 750, "n_signal": 198, "n_noise": 552, "accuracy": 0.99067,
                    "false_drop": 4, "false_keep": 3},
            "-8": {"n": 750, "n_signal": 205, "n_noise": 545, "accuracy": 0.99867,
                   "false_drop": 0, "false_keep": 1},
            "0": {"n": 750, "n_signal": 179, "n_noise": 571, "accuracy": 0.99867,
                  "false_drop": 0, "false_keep": 1},
            "8": {"n": 750, "n_signal": 215, "n_noise": 535, "accuracy": 0.996,
                  "false_drop": 0, "false_keep": 3},
        },
    },
    "v1": {
        "overall": {
            "n": 3000, "n_signal": 797, "n_noise": 2203, "kept": 799, "dropped": 2201,
            "correct_keep": 733, "correct_drop": 2137, "false_drop": 64, "false_keep": 66,
            "accuracy": 0.95667, "signal_retention": 0.91970, "noise_rejection": 0.97004,
            "kept_signal_ratio": 0.91740, "signal_false_drop_rate": 0.08030,
            "noise_false_keep_rate": 0.02996, "f1": 0.91855,
        },
    },
}

_RE_BATCH = re.compile(r"批次(\d+)")
_RE_SEED = re.compile(r"_seed(\d+)")
_RE_REP = re.compile(r"_(\d+)_seed\d+\.mat$")


# ------------------------------------------------------------------------------- 数据发现

def find_records(data_root: Path, batches: Iterable[int] | None = None) -> list[dict[str, Any]]:
    """扫描 ``data_root`` 下的第四轮原始 MAT（``.../批次K/原始IQ/<family>/.../*.mat``）。"""
    out: list[dict[str, Any]] = []
    for path in sorted(data_root.rglob("*.mat")):
        parts = path.parts
        if "原始IQ" not in parts:
            continue
        fam = parts[parts.index("原始IQ") + 1].lower()
        if fam not in FAMILIES:
            continue
        m = _RE_BATCH.search(str(path))
        if not m:
            continue
        batch = int(m.group(1))
        if batches and batch not in batches:
            continue
        seed = int(_RE_SEED.search(path.name).group(1)) if _RE_SEED.search(path.name) else -1
        rep = int(_RE_REP.search(path.name).group(1)) if _RE_REP.search(path.name) else 0
        out.append({"path": str(path), "batch": batch, "family": fam, "rep": rep, "seed": seed})
    return out


def _load_mat(path: str) -> dict[str, Any]:
    """读取第四轮 MAT，返回 iq（块数组）、fs、块长、snr_db、labels。"""
    import scipy.io as sio

    mat = sio.loadmat(path, variable_names=["iq", "fs", "blockSamples", "snrDb", "labels"])
    n_blocks = int(np.asarray(mat["labels"]).size)
    n = int(np.asarray(mat["blockSamples"]).ravel()[0])
    iq = np.asarray(mat["iq"]).ravel().reshape(n_blocks, n)
    labels = np.asarray(mat["labels"]).ravel().astype(int)
    snr_raw = float(np.asarray(mat["snrDb"]).ravel()[0])
    return {
        "iq": iq,
        "fs": float(np.asarray(mat["fs"]).ravel()[0]),
        "n_blocks": n_blocks,
        "block_len": n,
        "snr_db": snr_raw,
        "labels": labels,
    }


# ------------------------------------------------------------------------------- 并行评测

def _eval_one_file(job: dict[str, Any]) -> dict[str, Any]:
    """评测一个 MAT 文件（25 块 × 各 profile）；返回紧凑行列表。"""
    profiles: list[str] = job["profiles"]
    path = job["path"]
    data = _load_mat(path)
    rows: list[dict[str, Any]] = []
    for k in range(data["n_blocks"]):
        block = data["iq"][k]
        y = int(data["labels"][k])
        for prof in profiles:
            try:
                r = pipeline.analyze(block, data["fs"], None, profile=prof)
                row = {
                    "profile": prof,
                    "hv": bool(r.get("is_high_value", False)),
                    "family": (r.get("family") or ""),
                    "confidence": round(float(r.get("confidence") or 0.0), 4),
                    "reason": str(r.get("reason") or ""),
                    "pred_class": str(r.get("pred_class") or ""),
                }
            except Exception as exc:  # noqa: BLE001 - 评测需记录失败而非中断
                row = {"profile": prof, "hv": False, "family": "", "confidence": 0.0,
                       "reason": f"ERROR: {type(exc).__name__}: {exc}", "pred_class": ""}
            rows.append({
                "batch": job["batch"], "file": Path(path).name, "block": k + 1,
                "truth_family": job["family"], "snr_db": data["snr_db"], "label": y,
                **row,
            })
    return {"rows": rows, "snr_db": data["snr_db"], "n_blocks": data["n_blocks"],
            "family": job["family"], "batch": job["batch"], "file": Path(path).name,
            "fs": data["fs"], "block_len": data["block_len"]}


# ------------------------------------------------------------------------------- 指标汇总

def _binary_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """以 is_high_value 作保留判决，按 labels 计算清洗二分类指标。"""
    y = np.array([r["label"] for r in rows], dtype=int)
    keep = np.array([r["hv"] for r in rows], dtype=bool)
    tp = int(np.sum((y == 1) & keep))
    fn = int(np.sum((y == 1) & ~keep))
    fp = int(np.sum((y == 0) & keep))
    tn = int(np.sum((y == 0) & ~keep))
    n = len(rows)
    n_sig = int(np.sum(y == 1))
    n_noi = int(np.sum(y == 0))
    acc = (tp + tn) / n if n else 0.0
    sret = tp / n_sig if n_sig else 0.0
    nrej = tn / n_noi if n_noi else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * sret / (prec + sret) if (prec + sret) else 0.0
    return {
        "n": n, "n_signal": n_sig, "n_noise": n_noi, "kept": tp + fp, "dropped": fn + tn,
        "true_keep": tp, "true_drop": tn, "false_drop": fn, "false_keep": fp,
        "accuracy": round(acc, 5), "signal_retention": round(sret, 5),
        "noise_rejection": round(nrej, 5),
        "kept_signal_ratio": round(tp / (tp + fp), 5) if (tp + fp) else 0.0,
        "signal_false_drop_rate": round(fn / n_sig, 5) if n_sig else 0.0,
        "noise_false_keep_rate": round(fp / n_noi, 5) if n_noi else 0.0,
        "f1": round(f1, 5),
    }


def _type_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """信号块被判为高价值时的型号正确率（严格 + 高带先验归并后）。"""
    hit = [r for r in rows if r["label"] == 1 and r["hv"]]
    strict = sum(1 for r in hit if r["family"] == r["truth_family"])
    prior_ok = sum(
        1 for r in hit
        if r["family"] == r["truth_family"]
        or (r["truth_family"] == "link22" and r["family"] == "link4a")
    )
    merged = sum(1 for r in hit if r["truth_family"] == "link22" and r["family"] == "link4a")
    return {
        "n_kept_signal": len(hit),
        "type_correct": strict,
        "type_acc": round(strict / len(hit), 5) if hit else 0.0,
        "type_correct_with_prior": prior_ok,
        "type_acc_with_prior": round(prior_ok / len(hit), 5) if hit else 0.0,
        "link22_to_link4a_merged": merged,
    }


def _group(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(str(r[key]), []).append(r)
    return out


def summarize(rows: list[dict[str, Any]], profiles: list[str]) -> dict[str, Any]:
    """按 profile 汇总总体 / 按族 / 按 SNR / 按批次 / 型号 / 原因。"""
    out: dict[str, Any] = {}
    for prof in profiles:
        pr = [r for r in rows if r["profile"] == prof]
        if not pr:
            continue
        entry: dict[str, Any] = {"overall": _binary_metrics(pr)}
        entry["overall"].update(_type_metrics(pr))
        entry["by_family"] = {}
        for fam in FAMILIES:
            fr = [r for r in pr if r["truth_family"] == fam]
            if fr:
                m = _binary_metrics(fr)
                m.update(_type_metrics(fr))
                entry["by_family"][fam] = m
        entry["by_snr"] = {}
        for snr in SNRS:
            sr = [r for r in pr if int(round(r["snr_db"])) == snr]
            if sr:
                entry["by_snr"][str(snr)] = _binary_metrics(sr)
        entry["by_batch"] = {}
        for b in sorted({r["batch"] for r in pr}):
            br = [r for r in pr if r["batch"] == b]
            entry["by_batch"][str(b)] = _binary_metrics(br)
        reasons: dict[str, int] = {}
        for r in pr:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        entry["reasons"] = dict(sorted(reasons.items(), key=lambda kv: -kv[1]))
        fam_counts: dict[str, int] = {}
        for r in pr:
            if r["hv"]:
                fam_counts[r["family"] or "?"] = fam_counts.get(r["family"] or "?", 0) + 1
        entry["pred_family_counts"] = dict(sorted(fam_counts.items(), key=lambda kv: -kv[1]))
        out[prof] = entry
    return out


# ------------------------------------------------------------------------------- 报告

def _pct(x: float) -> str:
    return f"{100.0 * x:.2f}%"


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def _overall_rows(summary: dict[str, Any], profiles: list[str]) -> list[list[str]]:
    rows: list[list[str]] = []
    for label, ref, note in (
        ("官方 V2.0（参考）", REFERENCE["v2"]["overall"], "官方统计（同数据同块）"),
        ("官方 V1.0（参考）", REFERENCE["v1"]["overall"], "旧门限基线"),
    ):
        rows.append([
            label, _pct(ref["accuracy"]), _pct(ref["signal_retention"]),
            _pct(ref["noise_rejection"]), str(ref["false_drop"]), str(ref["false_keep"]),
            f"{ref['f1']:.4f}", _pct(ref["kept_signal_ratio"]), note,
        ])
    for prof in profiles:
        s = summary[prof]["overall"]
        rows.append([
            f"newsig `{prof}`", _pct(s["accuracy"]), _pct(s["signal_retention"]),
            _pct(s["noise_rejection"]), str(s["false_drop"]), str(s["false_keep"]),
            f"{s['f1']:.4f}", _pct(s["kept_signal_ratio"]), PROFILE_ZH.get(prof, prof),
        ])
    return rows


def _family_rows(summary: dict[str, Any], profiles: list[str]) -> list[list[str]]:
    rows: list[list[str]] = []
    ref_fam = REFERENCE["v2"]["by_family"]
    for fam in FAMILIES:
        r = ref_fam[fam]
        rows.append([
            f"**{FAMILY_ZH[fam]}** 官方 V2.0", str(r["n"]), f"{r['n_signal']}/{r['n_noise']}",
            _pct(r["accuracy"]), _pct(r["signal_retention"]), _pct(r["noise_rejection"]),
            str(r["false_drop"]), str(r["false_keep"]), "—",
        ])
        for prof in profiles:
            m = summary[prof]["by_family"].get(fam)
            if not m:
                continue
            rows.append([
                f"newsig `{prof}`", str(m["n"]), f"{m['n_signal']}/{m['n_noise']}",
                _pct(m["accuracy"]), _pct(m["signal_retention"]), _pct(m["noise_rejection"]),
                str(m["false_drop"]), str(m["false_keep"]),
                f"{_pct(m['type_acc'])} / {_pct(m['type_acc_with_prior'])}",
            ])
    return rows


def _snr_rows(summary: dict[str, Any], profiles: list[str]) -> list[list[str]]:
    rows: list[list[str]] = []
    for snr in SNRS:
        r = REFERENCE["v2"]["by_snr"][str(snr)]
        rows.append([
            f"**{snr:+d} dB** 官方 V2.0", str(r["n"]), f"{r['n_signal']}/{r['n_noise']}",
            _pct(r["accuracy"]), str(r["false_drop"]), str(r["false_keep"]),
        ])
        for prof in profiles:
            m = summary[prof]["by_snr"].get(str(snr))
            if not m:
                continue
            rows.append([
                f"newsig `{prof}`", str(m["n"]), f"{m['n_signal']}/{m['n_noise']}",
                _pct(m["accuracy"]), str(m["false_drop"]), str(m["false_keep"]),
            ])
    return rows


def _batch_rows(summary: dict[str, Any], profiles: list[str]) -> list[list[str]]:
    rows: list[list[str]] = []
    for b in ("1", "2", "3"):
        for prof in profiles:
            m = summary[prof]["by_batch"].get(b)
            if not m:
                continue
            rows.append([
                f"批次 {b} · `{prof}`", str(m["n"]), _pct(m["accuracy"]),
                _pct(m["signal_retention"]), _pct(m["noise_rejection"]),
                str(m["false_drop"]), str(m["false_keep"]),
            ])
    return rows


def _type_rows(summary: dict[str, Any], profiles: list[str]) -> list[list[str]]:
    rows: list[list[str]] = []
    for prof in profiles:
        s = summary[prof]["overall"]
        rows.append([
            f"`{prof}`", str(s["n_kept_signal"]), _pct(s["type_acc"]),
            _pct(s["type_acc_with_prior"]), str(s["link22_to_link4a_merged"]),
        ])
    return rows


def build_report(summary: dict[str, Any], profiles: list[str], meta: dict[str, Any]) -> str:
    lines: list[str] = []
    a = lines.append
    a("# 第四轮 IQ 数据清洗仿真实验 · newsig 外部评测")
    a("")
    a(f"- 生成时间：{meta['generated']}；版本：newsig v{__version__}；口径数：{len(profiles)}；"
      f"样本：{meta['n_files']} 个 MAT / {meta['n_blocks']} 块；耗时 {meta['elapsed_s']:.1f} s（{meta['workers']} 进程）。")
    a("- 数据：`hq-liu123/iq-cleaning-simulation` 第四轮 IQ 数据清洗仿真实验（Java 生成器，"
      "5 族 link4a/link11/link16/link22/starlink × 4 SNR × 2 主种子 × 25 块 × 3 批；"
      "MAT 内 `labels` 1=含信号应保留、0=纯噪声应剔除；**无 fc 字段**；块长随 fs 为 "
      "7.8125 ms ~ 188.67 ms、fs 12 kHz ~ 240 MHz，与本项目 `gen_hv9` 的 20 ms 波形不同源）。")
    a("- 评测：`newsig.pipeline.analyze(block, fs, fc=None, profile=...)`，以 `is_high_value` 作保留/剔除判决；"
      "参考列为官方 V2.0/V1.0 清洗口径在同一 3000 块上的统计（来自数据仓库 `统计/`）。")
    a("")
    a("## 1. 总览（与官方清洗口径对比）")
    a("")
    a(_md_table(
        ["方法", "准确率", "信号保留率", "噪声剔除率", "误删", "误留", "F1", "保留集信号占比", "说明"],
        _overall_rows(summary, profiles),
    ))
    a("")
    a("> 误删 = 真值含信号但未判高价值（被清洗剔除）；误留 = 真值纯噪声但被判高价值（被保留）。"
      "保留集信号占比 = 保留块中真值含信号的占比（越低说明误留越多）。")
    a("")
    a("## 2. 按真实族")
    a("")
    a(_md_table(
        ["方法", "块数", "信号/噪声", "准确率", "信号保留率", "噪声剔除率", "误删", "误留",
         "型号正确率（严格 / 高带先验归并）"],
        _family_rows(summary, profiles),
    ))
    a("")
    a("## 3. 按 SNR")
    a("")
    a(_md_table(
        ["方法", "块数", "信号/噪声", "准确率", "误删", "误留"],
        _snr_rows(summary, profiles),
    ))
    a("")
    a("## 4. 按批次")
    a("")
    a(_md_table(
        ["方法", "块数", "准确率", "信号保留率", "噪声剔除率", "误删", "误留"],
        _batch_rows(summary, profiles),
    ))
    a("")
    a("## 5. 命中型号正确率（全部信号块中未误删部分）")
    a("")
    a(_md_table(
        ["口径", "命中信号块", "严格型号正确率", "先验归并后正确率", "Link22→Link4A 归并数"],
        _type_rows(summary, profiles),
    ))
    a("")
    a("> 高带类型先验：`rules.resolve_type` 在 Link4A 与 Link22 同时可行时归并为 Link4A；"
      "第四轮 MAT 没有 fc，无法按频段区分高带两族，因此严格口径下 Link22 的命中会记到 Link4A，"
      "「先验归并后正确率」把 Link22→Link4A 视为一致。")
    a("")
    a("## 6. 判定依据分布（原因 Top 8）")
    a("")
    for prof in profiles:
        reasons = summary[prof]["reasons"]
        top = ", ".join(f"`{k}` {v}" for k, v in list(reasons.items())[:8])
        a(f"- `{prof}`：{top}")
    a("")
    a("## 7. 结论与边界")
    a("")
    a("- 上述参考为官方 V2.0 网络在**同一份数据**上的清洗口径（单任务二分类）；"
      "newsig 是 9 族高价值识别口径（多分类 + 规则/一致性/门控），本轮未在第四轮数据上训练或调参。")
    a("- 第四轮为**跨生成器**数据：Java 生成器（Link 模拟器）与项目 `gen_hv9` Python 生成器在调制、"
      "带宽、帧长、fs、fc 缺失等方面均不同；当前结果反映零样本迁移表现，不能直接与同源 20 ms 数据指标横比。")
    a("- 若要把第四轮数据纳入训练/验证，建议按批划分（如批次 1–2 训练、批次 3 盲测），"
      "并把无 fc 的可行集处理、块长归一（20 ms 还是整块）与型号先验作为独立实验记录。")
    a("")
    a("## 8. 复现命令")
    a("")
    a("```powershell")
    a("python -m newsig.scripts.eval_iq4_external --workers 8 --profiles " + ",".join(profiles))
    a("```")
    a("")
    return "\n".join(lines)


# ------------------------------------------------------------------------------- 入口

def run(
    data_root: Path,
    out_prefix: Path,
    *,
    profiles: list[str],
    workers: int = 8,
    batches: list[int] | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    t = time.strftime("%Y-%m-%d %H:%M:%S")
    records = find_records(data_root, batches)
    if not records:
        raise SystemExit(f"未找到第四轮原始 MAT（{data_root}；需含 .../批次K/原始IQ/<family>/*.mat）")
    jobs = [{**r, "profiles": profiles} for r in records]
    rows: list[dict[str, Any]] = []
    files_meta: list[dict[str, Any]] = []
    n_blocks = 0
    saw_b = {r["batch"] for r in records}
    families = sorted({r["family"] for r in records})
    print(f"[iq4] {len(records)} MAT / batches={sorted(saw_b)} / families={families} / profiles={profiles}")
    if workers <= 1:
        results = (_eval_one_file(j) for j in jobs)
        for i, res in enumerate(results, 1):
            rows.extend(res["rows"])
            n_blocks += res["n_blocks"]
            files_meta.append({k: res[k] for k in ("batch", "family", "file", "fs", "block_len", "n_blocks", "snr_db")})
            if i % 10 == 0 or i == len(jobs):
                print(f"[iq4] {i}/{len(jobs)} files, blocks={n_blocks}, {time.time() - t0:.1f}s")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, res in enumerate(ex.map(_eval_one_file, jobs, chunksize=1), 1):
                rows.extend(res["rows"])
                n_blocks += res["n_blocks"]
                files_meta.append({k: res[k] for k in ("batch", "family", "file", "fs", "block_len", "n_blocks", "snr_db")})
                if i % 10 == 0 or i == len(jobs):
                    print(f"[iq4] {i}/{len(jobs)} files, blocks={n_blocks}, {time.time() - t0:.1f}s")
    summary = summarize(rows, profiles)
    meta = {
        "generated": t, "version": __version__, "data_root": str(data_root),
        "n_files": len(records), "n_blocks": n_blocks, "profiles": profiles,
        "workers": workers, "elapsed_s": round(time.time() - t0, 1),
        "batches": sorted(saw_b), "families": families,
    }
    payload = {
        "meta": meta,
        "reference": REFERENCE,
        "profiles": summary,
        "files": files_meta,
        "rows": rows,
    }
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    md_path = out_prefix.with_suffix(".md")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    md_path.write_text(build_report(summary, profiles, meta), encoding="utf-8")
    print(f"[iq4] written: {json_path} ({json_path.stat().st_size / 1024:.0f} KB), {md_path}")
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="第四轮 IQ 数据清洗仿真实验 · newsig 外部评测")
    ap.add_argument("--data", default=str(DEFAULT_DATA), help="解压后的 data/iq4/raw 根目录")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="输出前缀（写 .json 与 .md）")
    ap.add_argument("--profiles", default=DEFAULT_PROFILES, help="逗号分隔口径列表")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--batches", default="", help="只评哪些批次，如 1 或 1,2；默认全部")
    args = ap.parse_args(argv)
    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    batches = [int(x) for x in args.batches.split(",") if x.strip()] if args.batches else None
    run(Path(args.data), Path(args.out), profiles=profiles, workers=args.workers, batches=batches)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
