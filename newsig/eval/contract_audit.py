"""Offline evidence accounting. Never changes a prediction or trains a model."""
from collections import Counter
from math import isfinite

from ..taxonomy import HV9_HV_CLASSES, HV9_ORDINARY_CLASSES

BUSINESSES = ("通信", "探测", "干扰", "侦察", "监测")


def business(value):
    name = str(value or "").strip()
    return "侦察" if name == "侦查" else name


def audit(rows, role, *, mismatch=False):
    """One observation per row. Pending outcomes count against automatic accuracy."""
    counts = Counter()
    families, types, seen = set(), set(), set()
    for row in rows:
        counts["input"] += 1
        snr = row.get("snr_db")
        if isinstance(snr, bool) or not isinstance(snr, (int, float)) or not isfinite(snr):
            counts["missing_snr"] += 1
            continue
        if snr < 5:
            counts["below_5"] += 1
            continue
        counts["eligible"] += 1
        source = row.get("file")
        if source and source in seen:
            counts["duplicate"] += 1
            continue
        if source:
            seen.add(source)
        truth, label = row.get("truth"), row.get("label")
        positive = truth in HV9_HV_CLASSES
        negative = truth in HV9_ORDINARY_CLASSES or label in ("ordinary", "noise")
        if positive == negative or (label == "high_value" and not positive):
            counts["invalid_truth"] += 1
            continue
        if positive:
            families.add(truth)
        kind = business(row.get("business_type"))
        if kind in BUSINESSES:
            types.add(kind)
        else:
            counts["unknown_business"] += 1
        counts["positive" if positive else "negative"] += 1
        flag = row.get("is_high_value")
        reason = str(row.get("reason", ""))
        if (not row.get("decision_present", True) or not isinstance(flag, bool) or row.get("verdict") in
                ("unknown", "undetermined", "evidence_insufficient", "review", "error")
                or reason.startswith(("unknown", "evidence_insufficient", "undetermined",
                                      "no_fc", "too_short", "error"))):
            counts["review_positive" if positive else "review_negative"] += 1
        elif positive:
            counts["tp" if flag else "fn"] += 1
        else:
            counts["fp" if flag else "tn"] += 1

    n = counts["positive"] + counts["negative"]
    correct = counts["tp"] + counts["tn"]
    paired = bool(counts["positive"] and counts["negative"])
    blocks = []
    if role != "test":
        blocks.append("非锁定测试集")
    if mismatch:
        blocks.append("执行模型与请求不一致")
    if not paired:
        blocks.append("缺少同条件正例或负例")
    for key, message in (("missing_snr", "信噪比缺失"), ("invalid_truth", "真值冲突或未核实"),
                         ("duplicate", "记录重复"), ("unknown_business", "业务标签缺失或不规范")):
        if counts[key]:
            blocks.append(message)
    missing_targets = sorted(set(HV9_HV_CLASSES) - families)
    missing_business = sorted(set(BUSINESSES) - types)
    if missing_targets:
        blocks.append("九类覆盖不全")
    if missing_business:
        blocks.append("五业务覆盖不全")
    return {
        "counts": dict(counts), "n": n, "correct": correct,
        "missing_targets": missing_targets, "missing_business": missing_business,
        "reference_accuracy": correct / n if paired else None,
        "reference_meets_96": 100 * correct >= 96 * n if paired and not blocks else None,
        "blockers": blocks,
        "status": "证据不足" if blocks else "待按正式测试大纲核定",
        "contract_pass": None,
    }


def render(result):
    c = Counter(result["counts"])
    value = result["reference_accuracy"]
    display = "不可评估" if value is None else f"{value:.2%}"
    return [
        "## 合同成果 2 第⑤项 · 高价值筛选证据核对", "",
        f"**{result['status']}**。SNR ≥ 5 dB，目标 ≥ 96%。",
        f"输入 {c['input']} 条，达到信噪比要求 {c['eligible']} 条，低于要求 {c['below_5']} 条，"
        f"缺信噪比 {c['missing_snr']} 条。重复 {c['duplicate']} 条，真值不明或冲突 {c['invalid_truth']} 条。",
        f"计入正例 {c['positive']} 条、负例 {c['negative']} 条。待复核正例 {c['review_positive']} 条、"
        f"待复核负例 {c['review_negative']} 条。业务标注缺失或不规范 {c['unknown_business']} 条。",
        f"参考准确率 **{display}**。暂按每条记录一次二分类统计，正确自动判决数除以全部有效记录，"
        "待复核保留在分母中。未同时提供正负例时不报告准确率。",
        "缺少的目标类别为 " + ("、".join(result["missing_targets"]) or "无") + "。",
        "缺少的业务类型为 " + ("、".join(result["missing_business"]) or "无") + "。",
        "核对事项包括 " + ("、".join(result["blockers"]) or "确认计分单位、分母及复核规则") + "。",
        "本项不评定上游清洗准确率、误删率或清洗与筛选综合准确率。", "",
    ]
