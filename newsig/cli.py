"""统一 CLI：python -m newsig <子命令>。

子命令：
  detect        对单个 IQ 文件（.mat/.npz/.npy）跑 analyze 并打印结果
  multi         对单个 IQ 文件跑 analyze_multi（学习式检测器或能量分割）
  bench         短基准：各典型族单条延迟
  eval          对 MenSAD 数据集跑评测（带 CI 与角色）
  train         训练族模型 + 策略 v2 + 开集打分器
  aci           在线 ACI 漂移状态查看/反馈更新
  serve         启动本机分析服务（交付工作台「自选数据」实时推理）
  version       打印版本与默认 artifact 信息
"""
from __future__ import annotations

import argparse
import json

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
    from .decision.online import load_online
    from .pipeline import analyze

    iq, fs, fc = _load_iq(args.file, args.fs, args.fc)
    aci = load_online(args.aci_state) if args.aci_state else None
    profile = getattr(args, "profile", "civil")
    res = analyze(iq, fs, fc, policy_path=args.policy, model_path=args.model,
                  aci=aci, truth=args.truth, profile=profile)
    keep = {k: res.get(k) for k in ("is_high_value", "family", "type_zh", "confidence", "reason",
                                    "pred_class", "prediction_set", "verdict", "top3")}
    keep["evidence"] = res.get("evidence")
    if profile in ("hv9_clean", "hv9_fusion"):
        keep["quality_flags"] = res["quality_flags"]
        keep["route"] = res["route"]
        keep["type_score"] = res["type_score"]
    if aci is not None:
        keep["aci"] = aci.to_dict()
    print(json.dumps(keep, ensure_ascii=False, indent=1))
    return 0


def cmd_multi(args) -> int:
    from .decision.online import load_online
    from .pipeline import analyze_multi

    iq, fs, fc = _load_iq(args.file, args.fs, args.fc)
    aci = load_online(args.aci_state) if args.aci_state else None
    profile = getattr(args, "profile", "civil")
    res = analyze_multi(iq, fs, fc,
                        detector=(False if args.no_detector else None),
                        thr=args.thr, policy_path=args.policy, model_path=args.model,
                        aci=aci, profile=profile)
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


def cmd_aci(args) -> int:
    """在线 ACI 状态查看/反馈更新（漂移闭环）。"""
    from pathlib import Path

    from .config import ARTIFACTS
    from .decision.online import OnlineACI, load_online

    state = Path(args.state) if args.state else ARTIFACTS / "aci_state.json"
    if args.reset and state.exists():
        state.unlink()
    if state.exists():
        aci = load_online(state)
    else:
        aci = OnlineACI(state, alpha=args.alpha, eta=args.eta, gamma_max=args.gamma_max)
    if args.covered is not None:
        aci.update(args.covered.lower() == "true")
    if args.report:
        d = json.loads(Path(args.report).read_text(encoding="utf-8"))
        rows = d.get("rows") or []
        aci.observe_report(rows)
    out = aci.to_dict()
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


def cmd_serve(args) -> int:
    """启动本机分析服务（交付工作台「自选数据」实时推理）。"""
    from .serve import serve

    serve(args.host, args.port, open_browser=args.open, build=not args.no_build)
    return 0


def cmd_app(args) -> int:
    """启动桌面版交付工作台（原生窗口，不打开浏览器）。"""
    from .app import main as app_main

    return app_main(["--no-gui"] if getattr(args, "no_gui", False) else [])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m newsig")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_d = sub.add_parser("detect", help="单文件识别")
    p_d.add_argument("file")
    p_d.add_argument("--fs", type=float, default=None)
    p_d.add_argument("--fc", type=float, default=None)
    p_d.add_argument("--policy", default=None)
    p_d.add_argument("--model", default=None)
    p_d.add_argument("--aci-state", default=None, help="在线 ACI 状态文件（存在则按 gamma 放宽共形阈值并更新）")
    p_d.add_argument("--truth", default=None, help="已知真值族（仅用于 ACI 反馈）")
    p_d.add_argument("--profile", choices=["civil", "hv9", "hv9_proto", "hv9_clean", "hv9_fusion", "hv9_standard"], default="civil",
                     help="识别口径：civil=旧 MenSAD 民用（默认）；hv9=9 族高价值；hv9_standard=标准筛选（SNR ≥5 dB）；"
                          "hv9_proto=9 族协议仿真（Link4A=2FSK、Link22=QPSK 可区分）")
    p_d.set_defaults(func=cmd_detect)

    p_m = sub.add_parser("multi", help="多信号识别（单文件）")
    p_m.add_argument("file")
    p_m.add_argument("--fs", type=float, default=None)
    p_m.add_argument("--fc", type=float, default=None)
    p_m.add_argument("--thr", type=float, default=0.3)
    p_m.add_argument("--no-detector", action="store_true", help="禁用学习式检测器，仅能量分割")
    p_m.add_argument("--policy", default=None)
    p_m.add_argument("--model", default=None)
    p_m.add_argument("--aci-state", default=None, help="在线 ACI 状态文件（只读使用 gamma）")
    p_m.add_argument("--profile", choices=["civil", "hv9", "hv9_proto", "hv9_clean", "hv9_fusion", "hv9_standard"], default="civil",
                     help="识别口径：civil=旧 MenSAD 民用（默认）；hv9=9 族高价值；hv9_standard=标准筛选（SNR ≥5 dB）；"
                          "hv9_proto=9 族协议仿真（Link4A=2FSK、Link22=QPSK 可区分）")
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

    p_s = sub.add_parser("serve", help="启动本机分析服务（交付工作台「自选数据」）")
    p_s.add_argument("--host", default="127.0.0.1")
    p_s.add_argument("--port", type=int, default=8765)
    p_s.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    p_s.add_argument("--no-build", action="store_true", help="不重建交付页，直接服务现有页面")
    p_s.set_defaults(func=cmd_serve)

    p_g = sub.add_parser("app", help="启动桌面版交付工作台（原生窗口，不打开浏览器）")
    p_g.add_argument("--no-gui", action="store_true", help="只启动内嵌本机服务（调试/自动化用）")
    p_g.set_defaults(func=cmd_app)

    p_a = sub.add_parser("aci", help="在线 ACI 漂移状态查看/反馈更新")
    p_a.add_argument("--state", default=None, help="状态文件（默认 artifacts/aci_state.json）")
    p_a.add_argument("--alpha", type=float, default=0.05)
    p_a.add_argument("--eta", type=float, default=0.02)
    p_a.add_argument("--gamma-max", dest="gamma_max", type=float, default=0.5)
    p_a.add_argument("--covered", default=None, choices=["true", "false", "True", "False"],
                     help="单条反馈：是否覆盖")
    p_a.add_argument("--report", default=None, help="评测 json 报告（按行内 truth 回放反馈）")
    p_a.add_argument("--reset", action="store_true", help="重置状态文件后再应用反馈")
    p_a.set_defaults(func=cmd_aci)

    a = ap.parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    raise SystemExit(main())
