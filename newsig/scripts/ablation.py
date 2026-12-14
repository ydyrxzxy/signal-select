"""薄封装：特征组消融（调用 newsig.eval.ablation）。"""
from __future__ import annotations

import argparse
import json

from ..eval import ablation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-iter", type=int, default=120)
    a = ap.parse_args()
    print(json.dumps(ablation.run(a.data, a.out, max_iter=a.max_iter), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
