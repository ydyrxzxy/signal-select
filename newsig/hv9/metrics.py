"""hv9 口径评测指标（与 MenSAD eval_dataset.py 的验收口径对齐）。

口径定义（《数据生成要求》/MenSAD eval）：
  * 高价值 9 族：Pd = 判为高价值条数 / 该族条数；型号正确率 = 命中且族正确的条数 / 命中条数。
  * Pd@0/−5 与 Pd@−10/−15：按 SNR 分组统计高价值族命中率。
  * 普通误收率：普通/噪声类被判为高价值的条数 / 普通类总条数。
  * 无法判定率：no_fc / too_short（缺中心频率或过短）占比；hv9 输入均带 fc/fs 且 ≥20 ms → 0。
   * 可分辨型号正确率（type_acc_identifiable）：Link4A/Link22 在高带 225–400 MHz 的
     数据生成参数完全相同（同波形），只能靠先验把高带这两类归并为 Link4A；因此把
     高带 Link22 真值记作"同波形不可分辨"样本，单独给出剔除后的型号正确率，避免
     把物理不可分误读为算法缺陷（原 type_acc 口径保留并照常参与验收）。
     行里带 ``identifiable`` 字段时以它为准（协议仿真口径 hv9_proto 下 Link4A=2FSK、
     Link22=QPSK 可区分，全部样本 identifiable=True）。
  * 验收线：Pd@0/−5 ≥ 95%、Pd@−10/−15 ≥ 80%、普通误收率 ≤ 1%、型号正确率 ≥ 90%、无法判定 ≤ 5%。
"""
from __future__ import annotations

from collections import Counter, defaultdict

from ..taxonomy import HV9_FAMILY_ZH, HV9_HV_CLASSES, HV9_ORDINARY_CLASSES
from . import rules

TARGETS: dict[str, float] = {
    "pd_0_5db": 0.95,
    "pd_10_15db": 0.80,
    "false_accept": 0.01,
    "type_acc": 0.90,
    "undetermined": 0.05,
}
CHECK_NAMES: dict[str, str] = {
    "pd_0_5db": "Pd@0/−5 dB",
    "pd_10_15db": "Pd@−10/−15 dB",
    "false_accept": "普通误收率",
    "type_acc": "型号正确率",
    "undetermined": "无法判定率",
}
# "越小越好"的指标
LOWER_BETTER = {"false_accept", "undetermined"}


def _rate(num: int, den: int) -> float:
    return float(num) / float(den) if den else 0.0


def _is_confusable(row: dict) -> bool:
    """该样本是否"同波形不可分辨"：优先用行内 identifiable 字段，否则按真值+fc 推断。"""
    if "identifiable" in row:
        return not bool(row.get("identifiable"))
    return rules.is_confusable_truth(row.get("truth"), row.get("fc_hz"))


def summarize(rows: list[dict], *, targets: dict[str, float] | None = None) -> dict:
    """rows: 每条形如 {truth, snr_db, is_high_value, family, pred_class, reason, confidence}。"""
    tg = dict(TARGETS if targets is None else targets)
    hv_fams = list(HV9_HV_CLASSES)
    ord_fams = list(HV9_ORDINARY_CLASSES)
    hv_rows = [r for r in rows if r.get("truth") in hv_fams]
    ord_rows = [r for r in rows if r.get("truth") not in hv_fams]

    per_family: dict[str, dict] = {}
    for fam in hv_fams:
        sub = [r for r in hv_rows if r.get("truth") == fam]
        if not sub:
            continue
        hit = [r for r in sub if r.get("is_high_value")]
        ok = [r for r in hit if r.get("family") == fam]
        ident_hit = [r for r in hit if not _is_confusable(r)]
        ident_ok = [r for r in ident_hit if r.get("family") == fam]
        per_family[fam] = {
            "zh": HV9_FAMILY_ZH.get(fam, fam),
            "n": len(sub),
            "hit": len(hit),
            "correct": len(ok),
            "pd": round(_rate(len(hit), len(sub)), 4),
            "type_acc": round(_rate(len(ok), len(hit)), 4) if hit else None,
            "n_confusable": len(hit) - len(ident_hit),
            "type_acc_identifiable": (round(_rate(len(ident_ok), len(ident_hit)), 4)
                                      if ident_hit else None),
            "by_snr": {
                str(s): {"n": len(ss), "hit": sum(1 for r in ss if r.get("is_high_value"))}
                for s in sorted({r.get("snr_db") for r in sub if r.get("snr_db") is not None}, reverse=True)
                for ss in [[r for r in sub if r.get("snr_db") == s]]
            },
        }

    ord_by_family: dict[str, dict] = {}
    for fam in ord_fams:
        sub = [r for r in ord_rows if r.get("truth") == fam]
        if not sub:
            continue
        fa = [r for r in sub if r.get("is_high_value")]
        ord_by_family[fam] = {
            "zh": HV9_FAMILY_ZH.get(fam, fam),
            "n": len(sub),
            "false_accept": len(fa),
            "rate": round(_rate(len(fa), len(sub)), 4),
            "preds": dict(Counter(r.get("pred_class") for r in fa)),
        }

    n_hv = len(hv_rows)
    n_hit = sum(1 for r in hv_rows if r.get("is_high_value"))
    n_type_ok = sum(1 for r in hv_rows if r.get("is_high_value") and r.get("family") == r.get("truth"))
    ident_hit = [r for r in hv_rows if r.get("is_high_value") and not _is_confusable(r)]
    n_ident = len(ident_hit)
    n_ident_ok = sum(1 for r in ident_hit if r.get("family") == r.get("truth"))
    n_ord = len(ord_rows)
    n_fa = sum(1 for r in ord_rows if r.get("is_high_value"))
    n_undet = sum(1 for r in rows if str(r.get("reason", "")).startswith(("no_fc", "too_short")))

    snrs = sorted({r.get("snr_db") for r in hv_rows if r.get("snr_db") is not None}, reverse=True)
    by_snr: dict[str, dict] = {}
    for s in snrs:
        sub = [r for r in hv_rows if r.get("snr_db") == s]
        by_snr[str(s)] = {"n": len(sub), "hit": sum(1 for r in sub if r.get("is_high_value")),
                          "pd": round(_rate(sum(1 for r in sub if r.get("is_high_value")), len(sub)), 4)}

    sub05 = [r for r in hv_rows if r.get("snr_db") in (0.0, -5.0, 0, -5)]
    sub1015 = [r for r in hv_rows if r.get("snr_db") in (-10.0, -15.0, -10, -15)]
    pd_0_5 = _rate(sum(1 for r in sub05 if r.get("is_high_value")), len(sub05))
    pd_10_15 = _rate(sum(1 for r in sub1015 if r.get("is_high_value")), len(sub1015))
    false_accept = _rate(n_fa, n_ord)
    type_acc = _rate(n_type_ok, n_hit)
    type_acc_ident = _rate(n_ident_ok, n_ident)
    undetermined = _rate(n_undet, len(rows))

    measured = {
        "pd_0_5db": round(pd_0_5, 4),
        "pd_10_15db": round(pd_10_15, 4),
        "false_accept": round(false_accept, 4),
        "type_acc": round(type_acc, 4),
        "undetermined": round(undetermined, 4),
    }
    checks: dict[str, dict] = {}
    denominators = dict(pd_0_5db=len(sub05), pd_10_15db=len(sub1015),
                        false_accept=n_ord, type_acc=n_hit, undetermined=len(rows))
    exact = dict(pd_0_5db=pd_0_5, pd_10_15db=pd_10_15, false_accept=false_accept,
                 type_acc=type_acc, undetermined=undetermined)
    for k, tgt in tg.items():
        v = exact[k]
        ok = denominators[k] > 0 and (v <= tgt if k in LOWER_BETTER else v >= tgt)
        checks[k] = {"value": measured[k], "target": tgt, "denominator": denominators[k],
                     "pass": bool(ok), "name": CHECK_NAMES.get(k, k)}

    reasons = Counter(r.get("reason") for r in rows)
    confusion = {fam: dict(Counter(r.get("pred_class") for r in hv_rows if r.get("truth") == fam))
                 for fam in hv_fams}
    wrong = [
        {"file": r.get("file"), "truth": r.get("truth"), "snr_db": r.get("snr_db"),
         "pred": r.get("pred_class"), "is_hv": bool(r.get("is_high_value")),
         "reason": r.get("reason"), "conf": r.get("confidence")}
        for r in hv_rows if not (r.get("is_high_value") and r.get("family") == r.get("truth"))
    ]
    fa_rows = [
        {"file": r.get("file"), "truth": r.get("truth"), "snr_db": r.get("snr_db"),
         "pred": r.get("pred_class"), "family": r.get("family"), "reason": r.get("reason"),
         "conf": r.get("confidence")}
        for r in ord_rows if r.get("is_high_value")
    ]
    return {
        "n": len(rows), "n_hv": n_hv, "n_ordinary": n_ord,
        "n_hit": n_hit, "n_type_ok": n_type_ok, "n_false_accept": n_fa, "n_undetermined": n_undet,
        "n_review": sum(r.get("reason") in ("unknown_signal", "evidence_insufficient") for r in rows),
        "n_no_fc": sum(("fc_hz" in r and r["fc_hz"] is None) or
                       "no_fc" in r.get("quality_flags", []) for r in rows),
        "n_short": sum("short" in r.get("quality_flags", []) for r in rows),
        "end_to_end": n_type_ok / n_hv if n_hv else None,
        "type_acc_identifiable": {
            "value": round(type_acc_ident, 4), "n_hit": n_ident, "n_correct": n_ident_ok,
            "n_confusable": n_hit - n_ident,
        },
        "measured": measured, "targets": tg, "checks": checks,
        "total_pass": bool(all(c["pass"] for c in checks.values())),
        "per_family": per_family, "ordinary_by_family": ord_by_family, "by_snr": by_snr,
        "reasons": dict(reasons), "confusion": confusion,
        "wrong_hv": wrong[:60], "false_accept_rows": fa_rows[:60],
    }


def format_md(summary: dict, *, title: str = "hv9 评测") -> str:
    m = summary["measured"]
    lines = [
        f"# {title}",
        "",
        f"- 记录数：{summary['n']}（高价值 {summary['n_hv']} / 普通+噪声 {summary['n_ordinary']}）",
        f"- 开发回归检查：**{'PASS' if summary['total_pass'] else 'FAIL'}**（不代表合同验收）",
        "",
        "## 开发回归指标",
        "",
        "| 指标 | 实测 | 回归线 | 结果 |",
        "| --- | --- | --- | --- |",
    ]
    for k, c in summary["checks"].items():
        if c.get("denominator") == 0:
            lines.append(f"| {c['name']} | N/A | — | 样本不足 |")
            continue
        lines.append(f"| {c['name']} | {c['value']*100:.1f}% | {'≤' if k in LOWER_BETTER else '≥'} {c['target']*100:g}% | {'PASS' if c['pass'] else 'FAIL'} |")
    if "n_review" in summary:
        lines += ["", f"待复核 {summary['n_review']} 条，缺中心频率 {summary['n_no_fc']} 条，"
                     f"短片标记 {summary['n_short']} 条。质量标记可重叠。"]
    ident = summary.get("type_acc_identifiable")
    if ident:
        if ident["n_confusable"] > 0:
            lines += ["", (f"- 可分辨型号正确率（剔除高带同波形 Link22 真值样本 {ident['n_confusable']} 条后）："
                           f"{ident['value']*100:.1f}%（{ident['n_correct']}/{ident['n_hit']}）；"
                           "Link4A/Link22 高带波形相同，按高带窄带数据链先验归并为 Link4A")]
        else:
            lines += ["", (f"- 可分辨型号正确率：{ident['value']*100:.1f}%（{ident['n_correct']}/{ident['n_hit']}）；"
                           "全部样本可分辨（协议仿真口径：Link4A=2FSK、Link22=QPSK）")]
    lines += ["", "## 各高价值族 Pd / 型号正确率", "",
              "| 族 | 中文 | 样本 | 命中 | Pd | 型号正确率 | 可分辨型号 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for fam, d in summary["per_family"].items():
        ta = f"{d['type_acc']*100:.1f}%" if d["type_acc"] is not None else "—"
        tia = f"{d['type_acc_identifiable']*100:.1f}%" if d.get("type_acc_identifiable") is not None else "—"
        lines.append(f"| {fam} | {d['zh']} | {d['n']} | {d['hit']}/{d['n']} | {d['pd']*100:.1f}% | {ta} | {tia} |")
    lines += ["", "## 普通类误收", "", "| 类 | 中文 | 样本 | 误收 | 误收率 | 误判去向 |", "| --- | --- | --- | --- | --- | --- |"]
    for fam, d in summary["ordinary_by_family"].items():
        lines.append(f"| {fam} | {d['zh']} | {d['n']} | {d['false_accept']} | {d['rate']*100:.1f}% | {d['preds'] or '—'} |")
    lines += ["", "## 按 SNR", "", "| SNR | 样本 | 命中 | Pd |", "| --- | --- | --- | --- |"]
    for s, d in summary["by_snr"].items():
        lines.append(f"| {s} dB | {d['n']} | {d['hit']} | {d['pd']*100:.1f}% |")
    if summary.get("wrong_hv"):
        lines += ["", "## 漏检 / 族错样本（前 30）", ""]
        for w in summary["wrong_hv"][:30]:
            lines.append(f"- `{w['file']}` 真值 {w['truth']} @ {w['snr_db']} dB → 判 {w['pred']}（hit={w['is_hv']}, {w['reason']}, conf={w['conf']}）")
    if summary.get("false_accept_rows"):
        lines += ["", "## 误收样本（前 30）", ""]
        for w in summary["false_accept_rows"][:30]:
            lines.append(f"- `{w['file']}` 真值 {w['truth']} @ {w['snr_db']} dB → 判 {w['family']}（{w['reason']}, conf={w['conf']}）")
    lines.append("")
    return "\n".join(lines)
