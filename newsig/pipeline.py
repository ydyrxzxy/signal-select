"""端到端流水线：IQ → 特征 → 族概率 → 开集/共形/一致性 → 结论。

    from newsig.pipeline import analyze
    res = analyze(iq, fs_hz, fc_hz)

v2：默认读取 policy_v2.json（若存在）与 openset_v1.npz（若存在且策略启用开集）；
支持 looks（多帧 AC 累积）与 audit 记录。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import ARTIFACTS
from .decision import audit
from .decision.policy import Policy
from .features import base as feat_base
from .models import conformal, openset
from .models.family import FamilyModel
from .taxonomy import FAMILY_ZH

DEFAULT_MODEL = ARTIFACTS / "family_v1.pkl"
DEFAULT_POLICY = ARTIFACTS / "policy_v2.json"
LEGACY_POLICY = ARTIFACTS / "policy_v1.json"
DEFAULT_OPENSET = ARTIFACTS / "openset_v1.npz"


def _compat_fields(res: dict, probs: dict, policy: Policy) -> None:
    """设计 §10：analyze() 与 MenSAD 工作台兼容的键（is_high_value/family/type_zh/
    confidence/reason/features 已有 + signals[]/open_set/top3/evidence/verdict/need）。"""
    reason = res.get("reason", "")
    fam = res.get("family")
    res["type_zh"] = FAMILY_ZH.get(fam, fam) if fam else "未匹配"
    res["features"] = res["feats"]
    os_ev = (res.get("evidence") or {}).get("openset") or {}
    res["open_set"] = {
        "max_prob": round(openset.max_prob(probs), 4),
        "margin": round(openset.margin(probs), 4),
        "entropy": round(openset.entropy(probs), 4),
        "t_unknown": policy.t_unknown,
        "q_floor": policy.q_floor,
        "openset_alpha": policy.openset_alpha,
        "p_combined": os_ev.get("p_combined"),
        "is_unknown": os_ev.get("is_unknown"),
        "p_maxprob": os_ev.get("p_maxprob"),
        "score_maxprob": os_ev.get("score_maxprob"),
    }
    res["top3"] = [[k, round(float(v), 4)] for k, v in sorted(probs.items(), key=lambda kv: -kv[1])[:3]]
    if res["is_high_value"]:
        res["verdict"] = "high_value"
    elif reason == "no_signal":
        res["verdict"] = "no_signal"
    elif reason.startswith("ordinary_"):
        res["verdict"] = "ordinary"
    else:
        res["verdict"] = "undetermined"
    need = []
    if res["verdict"] == "undetermined":
        if "comb_sig" in reason:
            need.append("dwell>=80ms")  # 设计 §16.A：−15 dB/20 ms 的 CP 需更长驻留
        if reason == "unknown_signal":
            need.append("higher_snr_or_longer_dwell")
    res["need"] = need


_CACHE: dict = {}


def _resolve_policy_path(policy_path=None) -> Path:
    if policy_path is not None:
        return Path(policy_path)
    if DEFAULT_POLICY.exists():
        return DEFAULT_POLICY
    return LEGACY_POLICY


def load_defaults(model_path=None, policy_path=None):
    key = (str(model_path or DEFAULT_MODEL), str(_resolve_policy_path(policy_path)))
    if key not in _CACHE:
        _CACHE[key] = (FamilyModel.load(key[0]), Policy.load(key[1]))
    return _CACHE[key]


def load_openset(path=None):
    p = Path(path) if path is not None else DEFAULT_OPENSET
    key = ("openset", str(p))
    if key not in _CACHE:
        _CACHE[key] = openset.OpenSetScorer.load(p) if p.exists() else None
    return _CACHE[key]


DEFAULT_DETECTOR = ARTIFACTS / "detector_v1.pt"


def _resolve_detector(detector=None, detector_path=None):
    """解析多信号检测器：None 时自动加载默认检测器（若存在）；False/无模型返回 None。"""
    if detector is not None and detector is not True and not isinstance(detector, (str, Path)):
        return detector
    p = (Path(detector_path) if detector_path is not None
         else (Path(detector) if isinstance(detector, (str, Path)) else DEFAULT_DETECTOR))
    if not p.exists():
        return None
    key = ("detector", str(p))
    if key not in _CACHE:
        try:
            from .models.detector import load_detector

            _CACHE[key] = load_detector(p)[0]
        except Exception:  # noqa: BLE001
            _CACHE[key] = None
    return _CACHE[key]


def analyze(iq, fs_hz: float, fc_hz: float | None = None, *,
            model=None, policy=None, model_path=None, policy_path=None,
            openset_path=None, openset_model=None, looks=None,
            use_openset: bool | None = None, aci=None, truth: str | None = None,
            q_multiplier: float = 1.0, profile: str | None = None) -> dict:
    """单信号分析入口。返回 {is_high_value, family, confidence, reason, pred_class,
    prediction_set, probs, evidence, feats, meta}。

    profile: 识别口径。``"hv9"`` → 9 族高价值口径（``newsig.hv9.analyzer``：
    Link4A/Link11/Link16/Link22/Starlink/HaveQuick/Entel FM/SPY-1D/SPY-6 + 5 普通类，
    88 维特征 + 规格可行集裁剪）；``"hv9_proto"`` → 9 族协议仿真口径（生成器
    ``--protocol-mod``：Link4A=2FSK、Link22=QPSK，type_prior 关闭，高带两族可区分，
    产物 hv9_family_proto.pkl / hv9_policy_proto.json）；``None``/``"civil"`` → 旧 MenSAD
    民用口径（默认，向后兼容）。

    aci: OnlineACI（decision.online）实例。提供时用其 gamma 放宽共形阈值
    （q_multiplier = 1 + gamma）；若同时给出 truth，则把这行判定作为 ACI 反馈更新状态。
    truth: 已知真值族名（仅用于 ACI 反馈，不参与判定）。
    """
    prof = str(profile or "").lower()
    if prof in ("hv9_clean", "hv9_fusion", "hv9_standard"):
        from .hv9.standard import load_standard
        from .hv9.fusion import load_fusion
        from .hv9.clean import load_clean
        if any(v is not None for v in (model, policy, model_path, policy_path)):
            raise ValueError(f"{prof} uses a versioned model bundle")
        loader = {"hv9_clean": load_clean, "hv9_fusion": load_fusion, "hv9_standard": load_standard}
        return loader[prof]().analyze(iq, fs_hz, fc_hz)
    if prof in ("hv9", "hv9_proto"):
        from .hv9.analyzer import analyze_hv9

        return analyze_hv9(iq, fs_hz, fc_hz, model=model, policy=policy,
                           model_path=model_path, policy_path=policy_path,
                           protocol=(prof == "hv9_proto"))
    if model is None or policy is None:
        m, pol = load_defaults(model_path, policy_path)
        model = model or m
        policy = policy or pol
    x = np.asarray(iq, np.complex128).reshape(-1)
    ex = feat_base.extract(x, float(fs_hz), fc_hz, looks=looks)
    vec = feat_base.vector(ex["feats"])
    probs = model.prob_dict(vec)
    dur_s = float(len(x)) / float(fs_hz) if fs_hz else 0.0
    stratum = conformal.stratum_key(float(ex["feats"].get("snr_est_db", 0.0)), dur_s)

    scorer = openset_model
    want_openset = (policy.openset_alpha is not None) if use_openset is None else bool(use_openset)
    if want_openset and scorer is None:
        scorer = load_openset(openset_path)
    openset_ev = None
    if want_openset and scorer is not None:
        p_arr = np.array([[float(probs.get(c, 0.0)) for c in scorer.classes]], np.float64)
        sc = scorer.score_one(p_arr, embedding=vec)
        openset_ev = {"p_combined": sc["p_combined"], "is_unknown": sc["is_unknown"],
                      "p_maxprob": sc["tail_probs"].get("maxprob"),
                      "score_maxprob": sc["scores"].get("maxprob")}

    qm = float(q_multiplier)
    if aci is not None:
        qm *= float(getattr(aci, "q_multiplier", 1.0))
    res = policy.decide(probs, ex["feats"], fc_hz, openset=openset_ev, stratum=stratum,
                        dur_s=dur_s, q_multiplier=qm)
    res["meta"] = {"n": int(len(x)), "fs_hz": float(fs_hz), "fc_hz": fc_hz,
                   "dur_s": round(dur_s, 6), "stratum": stratum,
                   "feature_version": ex["diag"].get("feature_version"),
                   "n_looks": ex["diag"].get("n_looks"),
                   "q_multiplier": round(qm, 6)}
    if aci is not None:
        res["meta"]["aci_gamma"] = round(float(getattr(getattr(aci, "aci", None), "gamma", 0.0)), 6)
    res["feats"] = {k: float(v) for k, v in ex["feats"].items()}
    _compat_fields(res, probs, policy)
    res["signals"] = [{"t0": 0.0, "t1": round(dur_s, 6),
                       "is_high_value": res["is_high_value"], "family": res["family"],
                       "confidence": res["confidence"], "reason": res["reason"]}]
    if aci is not None and truth is not None:
        aci.observe(res, truth)
    return res


def analyze_dwells(looks, fs_hz: float, fc_hz: float | None = None, **kw) -> dict:
    """多 look（多段驻留）分析：首段为主段，其余段作为额外 look 参与梳状 CP 累积。

    looks 为等采样率 IQ 段列表（至少 1 段）；返回与 analyze() 同构的结果，
    meta.n_looks 记录参与累积的段数。
    """
    arrs = [np.asarray(x, np.complex128).reshape(-1) for x in (looks or []) if x is not None]
    if not arrs:
        raise ValueError("looks 不能为空")
    return analyze(arrs[0], fs_hz, fc_hz, looks=arrs[1:] or None, **kw)


def analyze_multi(iq, fs_hz: float, fc_hz: float | None = None, *,
                  detector=None, detector_path=None, thr: float = 0.3,
                  topk: int = 8, **kw) -> list[dict]:
    """多信号入口（设计 §4/§8）。

    优先用学习式时频检测器（CenterNet-lite）给出 t0/t1 与频带 f0/f1：
      - detector=None：若 artifacts/detector_v1.pt 存在则自动加载（torch 缺失/加载失败回退能量分割）；
      - detector=False：强制只用能量滑窗分割；
      - detector=模型对象 / 路径 / True（配合 detector_path）指定检测器。
    每个事件送入 analyze()；若提供了 fc_hz，事件频带中心偏移会换算后传给一致性检查
    （fc_band_hz = fc_hz + ((f0+f1)/2 − fs/2)），并在结果里带 t0/t1/f0/f1/det_score。
    """
    from .detect.multi import energy_events

    x = np.asarray(iq, np.complex128).reshape(-1)
    n = len(x)
    dur = n / float(fs_hz)
    events = None
    if detector is not False:
        det_model = _resolve_detector(detector, detector_path)
        if det_model is not None:
            try:
                from .models.detector import detect_boxes

                boxes = detect_boxes(det_model, x, float(fs_hz), thr=float(thr), topk=int(topk))
                events = [{"t0": b["t0"], "t1": b["t1"], "f0": b["f0"], "f1": b["f1"],
                           "score": b.get("score")} for b in boxes]
            except Exception:  # noqa: BLE001
                events = None
    if not events:
        ev = energy_events(x, float(fs_hz))
        if len(ev) == 1 and ev[0][0] <= 1e-9 and ev[0][1] >= 0.8 * dur:
            r = analyze(x, fs_hz, fc_hz, **kw)
            r["t0"], r["t1"] = 0.0, dur
            return [r]
        events = [{"t0": t0, "t1": t1, "f0": None, "f1": None, "score": None} for t0, t1 in ev]
    out = []
    for evt in events:
        t0, t1 = float(evt["t0"]), float(evt["t1"])
        a = max(0, int(round(t0 * fs_hz)))
        b = min(n, int(round(t1 * fs_hz)))
        if b - a < 64:
            continue
        fc_ev = fc_hz
        f_mid = None
        has_band = evt.get("f0") is not None and evt.get("f1") is not None
        if has_band and fc_hz is not None:
            f_mid = 0.5 * (float(evt["f0"]) + float(evt["f1"])) - 0.5 * float(fs_hz)
            fc_ev = float(fc_hz) + f_mid
        r = analyze(x[a:b], fs_hz, fc_ev, **kw)
        r["t0"], r["t1"] = t0, t1
        if has_band:
            r["f0"], r["f1"] = float(evt["f0"]), float(evt["f1"])
            r["det_score"] = evt.get("score")
        if f_mid is not None:
            r["meta"]["fc_band_hz"] = fc_ev
        if isinstance(r.get("signals"), list) and r["signals"]:
            r["signals"][0]["t0"], r["signals"][0]["t1"] = t0, t1
        out.append(r)
    return out


def audit_decision(res: dict, tracker: audit.AuditTracker | None = None) -> dict:
    """把一次 analyze 结果写入审计日志（设计 §7.4）。"""
    entry = {"reason": res.get("reason"), "is_high_value": res.get("is_high_value"),
             "family": res.get("family"), "confidence": res.get("confidence"),
             "stratum": res.get("meta", {}).get("stratum")}
    return tracker.record(entry) if tracker is not None else entry
