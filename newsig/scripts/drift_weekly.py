"""薄封装：从评测 json 生成周报/漂移报告。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..eval import drift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    a = ap.parse_args()
    d = json.loads(Path(a.report).read_text(encoding="utf-8"))
    print(json.dumps(drift.weekly_report(d.get("rows") or [], alpha=a.alpha, path=a.out),
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
