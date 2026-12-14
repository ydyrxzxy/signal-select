"""统一 CLI：python -m newsig <子命令>。

子命令：
  detect        对单个 IQ 文件（.mat/.npz/.npy）跑 analyze 并打印结果
  multi         对单个 IQ 文件跑 analyze_multi（学习式检测器或能量分割）
  bench         短基准：各典型族单条延迟
  eval          对 MenSAD 数据集跑评测（带 CI 与角色）
  train         训练族模型 + 策略 v2 + 开集打分器
  version       打印版本与默认 artifact 信息
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import __version__


def _load_iq(path: str, fs: float | None = None, fc: float | None = None):
    from .io import load_iq

    iq, fs_f, fc_f = load_iq(path)
    fs = fs if fs is not None else fs_f
    fc = fc if fc is not None else fc_f
    if fs is None:
        raise ValueError("需要 --fs（采样率）或文件内含 fs_hz")
    return iq, float(fs), (float(fc) if fc is not None else None)


def cmd_detect(args) -> int:
    from .pipeline import analyze

    iq, fs, fc = _load_iq(args.file, args.fs, args.fc)
    res = analyze(iq, fs, fc, policy_path=args.policy, model_path=args.model)
    keep = {k: res.get(k) for k in ("is_high_value", "family", "type_zh", "confidence", "reason",
                                    "pred_class", "prediction_set", "verdict", "top3")}
    keep["evidence"] = res.get("evidence")
    print(json.dumps(keep, ensure_ascii=False, indent=1))
    return 0


def cmd_multi(args) -> int:
    from .pipeline import analyze_multi

    iq, fs, fc = _load_iq(args.file, args.fs, args.fc)
    res = analyze_multi(iq, fs, fc,
                        detector=(False if args.no_detector else None),
                        thr=args.thr, policy_path=args.policy, model_path=args.model)
    keep = [{k: r.get(k) for k in ("t0", "t1", "f0", "f1", "det_score", "is_high_value",
                                    "family", "type_zh", "confidence", "reason", "verdict")}
            for r in res]
    print(json.dumps(keep, ensure_ascii=False, indent=1))
    return 0


def cmd_bench(args) -> int:
    from .scripts.bench import bench

    print(json.dumps(bench(args.n, snr=args.snr), ensure_ascii=False, indent=1))
    return 0


def cmd_eval(args) -> int:
    from .scripts import eval_protocol

    m = eval_protocol.run(args.dev_dir, args.unseen_dir, args.out, role=args.role, workers=args.workers)
    print(json.dumps(m, ensure_ascii=False, indent=1))
    return 0


def cmd_train(args) -> int:
    from .scripts import train as train_mod

    st = train_mod.train(args.data, args.out, max_iter=args.max_iter,
                         t_unknown=args.t_unknown, q_floor=args.q_floor,
                         alpha=args.alpha, fusion=not args.no_fusion,
                         stratified=not args.no_stratified)
    print(json.dumps({k: v for k, v in st.items() if k not in ("n_class_train", "q_hat", "q_strata")},
                     ensure_ascii=False, indent=1))
    return 0


def cmd_version(_args) -> int:
    from . import pipeline

    arts = sorted(p.name for p in pipeline.ARTIFACTS.glob("*")) if pipeline.ARTIFACTS.exists() else []
    print(json.dumps({"version": __version__, "artifacts": arts,
                      "policy": str(pipeline.DEFAULT_POLICY.name)}, ensure_ascii=False, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m newsig")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_d = sub.add_parser("detect", help="单文件识别")
    p_d.add_argument("file")
    p_d.add_argument("--fs", type=float, default=None)
    p_d.add_argument("--fc", type=float, default=None)
    p_d.add_argument("--policy", default=None)
    p_d.add_argument("--model", default=None)
    p_d.set_defaults(func=cmd_detect)

    p_m = sub.add_parser("multi", help="多信号识别（单文件）")
    p_m.add_argument("file")
    p_m.add_argument("--fs", type=float, default=None)
    p_m.add_argument("--fc", type=float, default=None)
    p_m.add_argument("--thr", type=float, default=0.3)
    p_m.add_argument("--no-detector", action="store_true", help="禁用学习式检测器，仅能量分割")
    p_m.add_argument("--policy", default=None)
    p_m.add_argument("--model", default=None)
    p_m.set_defaults(func=cmd_multi)

    p_b = sub.add_parser("bench", help="延迟基准")
    p_b.add_argument("--n", type=int, default=4)
    p_b.add_argument("--snr", type=float, default=-5.0)
    p_b.set_defaults(func=cmd_bench)

    p_e = sub.add_parser("eval", help="MenSAD 数据集评测")
    p_e.add_argument("--dev-dir", required=True)
    p_e.add_argument("--unseen-dir", default=None)
    p_e.add_argument("--out", required=True)
    p_e.add_argument("--role", default="development")
    p_e.add_argument("--workers", type=int, default=12)
    p_e.set_defaults(func=cmd_eval)

    p_t = sub.add_parser("train", help="训练模型与策略")
    p_t.add_argument("--data", nargs="+", default=None)
    p_t.add_argument("--out", default=None)
    p_t.add_argument("--max-iter", type=int, default=300)
    p_t.add_argument("--t-unknown", type=float, default=0.5)
    p_t.add_argument("--q-floor", type=float, default=0.01)
    p_t.add_argument("--alpha", type=float, default=0.05)
    p_t.add_argument("--no-fusion", action="store_true")
    p_t.add_argument("--no-stratified", action="store_true")
    p_t.set_defaults(func=cmd_train)

    p_v = sub.add_parser("version", help="版本信息")
    p_v.set_defaults(func=cmd_version)

    a = ap.parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    raise SystemExit(main())
