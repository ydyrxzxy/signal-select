"""单文件推理 CLI：读 .mat/.npz/.npy 的 IQ，输出 analyze() 结论（JSON）。

用法：
    python -m newsig.scripts.analyze_one <file.mat> [--fs HZ] [--fc HZ] [--multi]
        [--no-detector] [--thr 0.3]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..io import load_iq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--fs", type=float, default=None)
    ap.add_argument("--fc", type=float, default=None)
    ap.add_argument("--multi", action="store_true", help="多信号模式（检测器优先，回退能量分割）")
    ap.add_argument("--no-detector", action="store_true", help="多信号模式下禁用学习式检测器")
    ap.add_argument("--thr", type=float, default=0.3)
    a = ap.parse_args()
    iq, fs, fc = load_iq(a.path)
    fs = a.fs if a.fs is not None else fs
    fc = a.fc if a.fc is not None else fc
    if fs is None:
        raise SystemExit("需要 --fs（文件里没有 fs_hz）")
    from ..pipeline import analyze, analyze_multi

    if a.multi:
        out = analyze_multi(iq, fs, fc, detector=(False if a.no_detector else None), thr=a.thr)
    else:
        out = analyze(iq, fs, fc)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
