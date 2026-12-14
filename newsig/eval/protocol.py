"""评测协议（设计 §11）：Wilson 置信区间、按角色（开发/验证/真实）标注、分层统计。

* dev 420：开发集，允许调参；报告必须带 CI，避免小样本误读。
* validation 103：一次性验证，不参与任何调参。
* 真实数据：最终验收，单独角色 real_holdout。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROLES = {
    "development": "开发集（允许调参；MenSAD 开发与测试 420 + 仅开集 96）",
    "validation": "一次性验证集（不调参；Java-Starlink / MenSAD 验证）",
    "real_holdout": "真实采集数据（最终验收，不调参）",
}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None, float | None]:
    """二项比例 Wilson 置信区间；返回 (rate, lo, hi)。"""
    if n <= 0:
        return None, None, None
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(p, 4), round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def add_confidence_intervals(m: dict) -> dict:
    """为 summarize() 的结果增加 Wilson CI 字段（原地/返回）。"""
    hv = m.get("hv", {})
    if hv.get("n"):
        _, lo, hi = wilson_ci(hv["hit_exact"], hv["n"])
        hv["hit_exact_ci"] = [lo, hi]
    o = m.get("ordinary", {})
    if o.get("n"):
        _, lo, hi = wilson_ci(o["false_accept"], o["n"])
        o["false_accept_ci"] = [lo, hi]
        # 上界作为“最坏情况误报率”提示
        o["false_accept_upper95"] = hi
    u = m.get("unseen", {})
    if u.get("n"):
        _, lo, hi = wilson_ci(u["rejected"], u["n"])
        u["reject_ci"] = [lo, hi]
    for snr, v in (m.get("by_snr") or {}).items():
        if v.get("hv_n"):
            _, lo, hi = wilson_ci(v["hv_hit"], v["hv_n"])
            v["hv_hit_ci"] = [lo, hi]
        if v.get("ord_n"):
            _, lo, hi = wilson_ci(v["ord_fa"], v["ord_n"])
            v["ord_fa_ci"] = [lo, hi]
    m["ci_note"] = "Wilson 95% CI；小样本（n<50）请以 CI 上界评估最坏风险"
    return m


def annotate_role(path: str | Path, role: str) -> dict:
    """给评测报告 json 写入角色标注（并返回元数据）。"""
    p = Path(path)
    if not p.exists():
        return {"role": role, "desc": ROLES.get(role, role), "file": str(p), "missing": True}
    d = json.loads(p.read_text(encoding="utf-8"))
    meta = d.setdefault("protocol", {})
    meta["role"] = role
    meta["role_desc"] = ROLES.get(role, role)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"role": role, "desc": ROLES.get(role, role), "file": str(p)}


def ci_markdown(m: dict) -> str:
    """把 CI 字段渲染成表格补充段。"""
    lines = ["", "### 置信区间（Wilson 95%）", "| 指标 | 值 | CI |", "|---|---|---|"]
    hv = m.get("hv", {})
    o = m.get("ordinary", {})
    u = m.get("unseen", {})
    lines.append(f"| 高价值召回 | {hv.get('hit_exact')}/{hv.get('n')} = {hv.get('hit_exact_rate')} | {hv.get('hit_exact_ci')} |")
    lines.append(f"| 普通误报 | {o.get('false_accept')}/{o.get('n')} = {o.get('false_accept_rate')} | {o.get('false_accept_ci')} |")
    lines.append(f"| 未见拒识 | {u.get('rejected')}/{u.get('n')} = {u.get('reject_rate')} | {u.get('reject_ci')} |")
    for snr, v in (m.get("by_snr") or {}).items():
        lines.append(f"| SNR {snr} 高价值 | {v.get('hv_hit')}/{v.get('hv_n')} | {v.get('hv_hit_ci')} |")
    lines.append(f"| SNR 普通误报 | 见 by_snr | — |")
    return "\n".join(lines)
