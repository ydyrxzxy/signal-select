"""评测指标：高价值召回 / 普通误报 / 未见拒识 / 分层统计。"""
from __future__ import annotations

from collections import Counter, defaultdict

from ..taxonomy import HV_CLASSES

HV_FAMILIES = HV_CLASSES


def summarize(rows: list[dict]) -> dict:
    """rows: [{truth, truth_label, snr_db, is_high_value, family, reason, confidence, pred_class}]"""
    n = len(rows)
    hv = [r for r in rows if r["truth_label"] == "high_value"]
    ordinary = [r for r in rows if r["truth_label"] in ("ordinary", "noise")]
    unseen = [r for r in rows if r["truth_label"] == "unseen"]

    hv_hit = sum(1 for r in hv if r["is_high_value"] and r.get("family") == r["truth"])
    hv_any = sum(1 for r in hv if r["is_high_value"])
    ord_fa = sum(1 for r in ordinary if r["is_high_value"])
    unseen_reject = sum(1 for r in unseen if not r["is_high_value"])

    by_snr: dict = defaultdict(lambda: dict(hv_n=0, hv_hit=0, ord_n=0, ord_fa=0, unseen_n=0, unseen_reject=0))
    by_class: dict = defaultdict(lambda: dict(n=0, hit=0, hv_hit=0, fa=0, reject=0))
    reasons = Counter()
    for r in rows:
        b = by_snr[r["snr_db"]]
        c = by_class[r["truth"]]
        c["n"] += 1
        reasons[str(r.get("reason", "")).split(":")[0]] += 1
        if r["truth_label"] == "high_value":
            b["hv_n"] += 1
            b["hv_hit"] += int(r["is_high_value"] and r.get("family") == r["truth"])
            c["hit"] += int(r["is_high_value"] and r.get("family") == r["truth"])
        elif r["truth_label"] in ("ordinary", "noise"):
            b["ord_n"] += 1
            b["ord_fa"] += int(r["is_high_value"])
            c["fa"] += int(r["is_high_value"])
        else:
            b["unseen_n"] += 1
            b["unseen_reject"] += int(not r["is_high_value"])
            c["reject"] += int(not r["is_high_value"])

    def _rate(a, b):
        return round(a / b, 4) if b else None

    out = {
        "n": n,
        "hv": {"n": len(hv), "hit_exact": hv_hit, "hit_exact_rate": _rate(hv_hit, len(hv)),
               "hit_any": hv_any, "hit_any_rate": _rate(hv_any, len(hv))},
        "ordinary": {"n": len(ordinary), "false_accept": ord_fa,
                     "false_accept_rate": _rate(ord_fa, len(ordinary))},
        "unseen": {"n": len(unseen), "rejected": unseen_reject,
                   "reject_rate": _rate(unseen_reject, len(unseen))},
        "by_snr": {str(k): dict(v) for k, v in sorted(by_snr.items())},
        "by_class": {k: dict(v) for k, v in sorted(by_class.items())},
        "reasons": dict(reasons.most_common()),
        "undetermined": sum(1 for r in rows if str(r.get("reason", "")).startswith(("undetermined", "evidence_insufficient"))),
    }
    return out


def format_md(m: dict, title: str = "") -> str:
    lines = [f"## {title}" if title else "## 评测结果", ""]
    lines.append(f"- 样本数：{m['n']}")
    hv = m["hv"]
    lines.append(f"- 高价值召回（族精确命中）：{hv['hit_exact']}/{hv['n']} = {hv['hit_exact_rate']}")
    lines.append(f"- 高价值召回（任一高价值声明）：{hv['hit_any']}/{hv['n']} = {hv['hit_any_rate']}")
    o = m["ordinary"]
    lines.append(f"- 普通信号误报：{o['false_accept']}/{o['n']} = {o['false_accept_rate']}")
    u = m["unseen"]
    lines.append(f"- 未见信号拒识：{u['rejected']}/{u['n']} = {u['reject_rate']}")
    lines.append(f"- 证据不足/不确定：{m['undetermined']}")
    lines.append("")
    lines.append("| SNR | 高价值命中 | 普通误报 | 未见拒识 |")
    lines.append("|---|---|---|---|")
    for snr, v in m["by_snr"].items():
        lines.append(f"| {snr} | {v['hv_hit']}/{v['hv_n']} | {v['ord_fa']}/{v['ord_n']} | {v['unseen_reject']}/{v['unseen_n']} |")
    lines.append("")
    lines.append("| 真值族 | n | 命中 | 误报 | 拒识 |")
    lines.append("|---|---|---|---|---|")
    for k, v in m["by_class"].items():
        lines.append(f"| {k} | {v['n']} | {v['hit']} | {v['fa']} | {v['reject']} |")
    return "\n".join(lines)
