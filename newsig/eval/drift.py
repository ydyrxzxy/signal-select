"""漂移监控（设计 §11.4）：ACI 自适应共形 + 周报（分组接受率/双比例 z 检验）。

* AdaptiveConformal：online 调整 gamma，使误覆盖率逼近 alpha（Gibbs & Candès ACI）。
  使用时把 gamma 加到共形 q_hat 上（保守方向，避免漂移后覆盖不足）。
* weekly_report(rows)：按批次/周聚合接受率与不确定率，标出显著漂移组，输出 json/md。
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

from ..decision import audit


class AdaptiveConformal:
    """ACI：gamma_{t+1} = gamma_t + eta * (err_t - alpha)，裁剪到 [0, gamma_max]。"""

    def __init__(self, alpha: float = 0.05, eta: float = 0.02, gamma_max: float = 0.5):
        self.alpha = float(alpha)
        self.eta = float(eta)
        self.gamma_max = float(gamma_max)
        self.gamma = 0.0
        self.history: list[dict] = []

    def update(self, covered: bool) -> float:
        err = 0.0 if covered else 1.0
        self.gamma = float(min(self.gamma_max, max(0.0, self.gamma + self.eta * (err - self.alpha))))
        self.history.append({"covered": bool(covered), "gamma": self.gamma})
        return self.gamma

    @property
    def q_multiplier(self) -> float:
        """把 gamma 映射成 q_hat 的乘性放宽系数（>1 更保守）。"""
        return 1.0 + self.gamma


def weekly_report(rows: list[dict], *, alpha: float = 0.05, path: str | Path | None = None) -> dict:
    """按行序分批（默认每 50 条一批）生成接受率/不确定率周报 + ACI 覆盖轨迹。"""
    n = len(rows)
    batch = max(20, int(n / 8)) if n >= 160 else max(10, n // 4 or 1)
    aci = AdaptiveConformal(alpha=alpha)
    covs = []
    # 用 truth 是否落在 prediction_set（有 prediction_set 时）；否则用"未判证据不足"作为覆盖代理
    for r in rows:
        pset = r.get("prediction_set")
        if pset is not None and r.get("truth") is not None:
            covered = r["truth"] in pset or (r.get("truth") in ("unseen", "chirp", "ppm_burst", "gfsk_hop") and not r.get("is_high_value"))
        else:
            covered = not str(r.get("reason", "")).startswith(("undetermined", "evidence_insufficient"))
        aci.update(bool(covered))
        covs.append(bool(covered))
    batches = []
    for i in range(0, n, batch):
        seg = rows[i:i + batch]
        bs = {"start": i, "n": len(seg),
              "accept_rate": round(sum(1 for r in seg if r.get("is_high_value")) / len(seg), 4),
              "undetermined_rate": round(audit.undetermined_rate(seg), 4),
              "coverage": round(sum(covs[i:i + batch]) / len(seg), 4)}
        batches.append(bs)
    # 漂移告警：按 reason 分组（缺省）
    drift = {}
    if rows and all("reason" in r for r in rows):
        keyfn = lambda r: str(r.get("reason", "")).split(":")[0]  # noqa: E731
        drift = audit.drift_alert(rows, keyfn)
    out = {"n": n, "alpha": alpha, "batches": batches, "aci_final_gamma": round(aci.gamma, 4),
           "aci_mean_coverage": round(float(sum(covs) / max(len(covs), 1)), 4),
           "drift": drift, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    if path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        lines = [f"# 周报/漂移报告（n={n}，alpha={alpha}）", "",
                 f"- ACI 最终 gamma={out['aci_final_gamma']}，平均覆盖={out['aci_mean_coverage']}", "",
                 "| 批次 | n | 接受率 | 不确定率 | 覆盖 |", "|---|---|---|---|---|"]
        for b in batches:
            lines.append(f"| {b['start']} | {b['n']} | {b['accept_rate']} | {b['undetermined_rate']} | {b['coverage']} |")
        if drift:
            lines += ["", "## 漂移告警", "```json", json.dumps(drift, ensure_ascii=False, indent=1), "```"]
        p.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True, help="eval_mensad 输出的 json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    a = ap.parse_args()
    d = json.loads(Path(a.report).read_text(encoding="utf-8"))
    rows = d.get("rows") or []
    print(json.dumps(weekly_report(rows, alpha=a.alpha, path=a.out), ensure_ascii=False, indent=1))
