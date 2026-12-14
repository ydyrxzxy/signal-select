"""拒判审计与偏差告警（设计 §7.4）。

* 无法判定率：unknown_signal / evidence_insufficient / undetermined* 占总量的比例，
  设计约束 ≤ 20%。
* 偏差告警：按组（SNR 层、族、数据来源）比较接受率，用双比例 z 检验告警显著偏移；
  同时支持与基线接受率比较，用于 ACI 周报。
* AuditTracker：把每次判定追加写入 JSONL，供离线统计与审计。
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

from ..utils import atomic_write_text

UNDETERMINED_PREFIXES = ("undetermined", "evidence_insufficient", "unknown_signal")


def is_undetermined(reason: str) -> bool:
    return str(reason or "").startswith(UNDETERMINED_PREFIXES)


def undetermined_rate(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    return sum(1 for r in rows if is_undetermined(r.get("reason", ""))) / len(rows)


def reason_histogram(rows: list[dict]) -> dict[str, int]:
    c = Counter(str(r.get("reason", "")).split(":")[0] for r in rows)
    return dict(c.most_common())


def _z_two_prop(p1: float, n1: int, p2: float, n2: int) -> float:
    if n1 <= 0 or n2 <= 0:
        return 0.0
    p = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = math.sqrt(max(p * (1 - p) * (1 / n1 + 1 / n2), 1e-12))
    return (p1 - p2) / se


def group_rates(rows: list[dict], key_fn) -> dict[str, dict]:
    g = defaultdict(lambda: {"n": 0, "hit": 0, "accept": 0, "undetermined": 0})
    for r in rows:
        k = str(key_fn(r))
        g[k]["n"] += 1
        g[k]["accept"] += int(bool(r.get("is_high_value")))
        g[k]["undetermined"] += int(is_undetermined(r.get("reason", "")))
        g[k]["hit"] += int(bool(r.get("is_high_value")) and r.get("family") == r.get("truth"))
    return {k: dict(v) for k, v in g.items()}


def drift_alert(rows: list[dict], key_fn, *, baseline: dict[str, float] | None = None,
                z_thr: float = 2.0) -> dict:
    """组间接受率偏差告警。baseline: {group: 接受率} 可选；未给出时用整体接受率作参照。"""
    gr = group_rates(rows, key_fn)
    total_n = sum(v["n"] for v in gr.values())
    total_acc = sum(v["accept"] for v in gr.values())
    overall = total_acc / total_n if total_n else 0.0
    alerts = []
    for k, v in gr.items():
        ref = baseline.get(k, overall) if baseline else overall
        z = _z_two_prop(v["accept"] / max(v["n"], 1), v["n"], ref, max(total_n - v["n"], 1))
        if abs(z) > z_thr:
            alerts.append({"group": k, "n": v["n"], "accept_rate": round(v["accept"] / max(v["n"], 1), 4),
                           "ref_rate": round(ref, 4), "z": round(z, 2)})
    return {"overall_accept_rate": round(overall, 4), "groups": gr, "alerts": alerts}


def bias_report(rows: list[dict], *, z_thr: float = 2.0) -> dict:
    """按 SNR 层与真值族分别做偏差告警（拒绝原因分布 + 无法判定率）。"""
    out = {
        "n": len(rows),
        "undetermined_rate": round(undetermined_rate(rows), 4),
        "reasons": reason_histogram(rows),
        "by_snr": drift_alert(rows, lambda r: str(r.get("snr_db")), z_thr=z_thr),
        "by_truth": drift_alert(rows, lambda r: str(r.get("truth")), z_thr=z_thr),
        "audit_ok": undetermined_rate(rows) <= 0.20,
    }
    return out


class AuditTracker:
    """判定审计日志（JSONL 追加 + 原子写备份）。"""

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else None

    def record(self, entry: dict) -> dict:
        row = dict(entry)
        row.setdefault("ts", time.strftime("%Y-%m-%d %H:%M:%S"))
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def load(self, limit: int | None = None) -> list[dict]:
        if self.path is None or not self.path.exists():
            return []
        rows = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return rows[-limit:] if limit else rows

    def summary(self, limit: int | None = None) -> dict:
        rows = self.load(limit)
        return {"n": len(rows), "undetermined_rate": round(undetermined_rate(rows), 4),
                "reasons": reason_histogram(rows), "audit_ok": undetermined_rate(rows) <= 0.20}

    def rewrite(self, rows: list[dict]) -> None:
        if self.path is None:
            return
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        atomic_write_text(self.path, text)
