"""带置信区间与角色标注的 MenSAD 评测（设计 §11）。

用法：
    python -m newsig.scripts.eval_protocol --dev-dir "<开发与测试>" --unseen-dir "<仅开集测试>" \
        --out reports/dev_v2 --role development
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..eval import protocol
from . import eval_mensad


def run(dev_dir: str, unseen_dir: str | None, out_prefix: str, *, role: str = "development",
        workers: int = 12) -> dict:
    m = eval_mensad.run(dev_dir, unseen_dir, out_prefix, workers=workers)
    m_ci = protocol.add_confidence_intervals(m)
    # 回写 json（保留 rows/errors）
    p = Path(out_prefix)
    data = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
    data["summary"] = m_ci
    data.setdefault("protocol", {}).update({"role": role,
                                            "role_desc": protocol.ROLES.get(role, role)})
    p.with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    md = p.with_suffix(".md").read_text(encoding="utf-8")
    md += "\n\n" + protocol.ci_markdown(m_ci) + f"\n\n角色：{role} —— {protocol.ROLES.get(role, role)}\n"
    p.with_suffix(".md").write_text(md, encoding="utf-8")
    return m_ci


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-dir", required=True)
    ap.add_argument("--unseen-dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--role", default="development")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    print(json.dumps(run(a.dev_dir, a.unseen_dir, a.out, role=a.role, workers=a.workers),
                     ensure_ascii=False, indent=1))
