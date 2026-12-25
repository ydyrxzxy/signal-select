"""hv9 口径推理器：特征 → 14 类 GBDT → 规格支持集裁剪 → 高价值聚合判定。

与 civil 口径（pipeline.analyze）的关系：
  * 两者共享特征/模型/校准基础设施（features/、models/family.py、decision/）。
  * hv9 独立成 `newsig.hv9.analyzer`，不改 civil 的 Policy 与 39 维特征，
    旧 civil 结果与旧测试保持可复现；pipeline/CLI/serve 通过 profile 选择口径。
  * 高价值集合 = 9 族（HV9_HV_CLASSES）；普通类 = 5 类（含噪声/单音/OFDM）。
  * 判定（v0.3.1 起）：
      1. 模型概率经"规格可行候选集"裁剪（fc/fs 频段规则）后归一化；
      2. 高价值接受看聚合概率 P(hv|可行) = Σ 可行高价值族概率：≥ t_hv 且 ≥ P(ordinary)
         即判高价值；型号取可行高价值族中概率最大者，再经"高带 Link4A/Link22 同波形"
         先验归并（rules.resolve_type，归并到 Link4A）；
      3. 不满足时：argmax 为 ordinary_noise 且 ≥ t_noise → no_signal（无信号）；
         普通类概率占优且最大普通类 ≥ t_low → ordinary_*（拒绝）；否则 unknown_signal
         （证据不足，不判高价值）。
    置信度：高价值/证据不足 = P(hv|可行)；ordinary/no_signal = 对应普通类概率；
    unknown = max(P(hv), P(ordinary))。

v0.4 起：
  * ``HV9Policy.temperature``：概率温度缩放（T>1 更保守/平滑；由 calibrate_hv9 在验证集上
    拟合，默认 1.0 不改变概率）；
  * ``HV9Policy.protocol``：协议仿真口径标志（``hv9_proto``：生成器打开 ``--protocol-mod``，
    Link4A=2FSK、Link22=QPSK，可区分高带两族；``type_prior`` 关闭，模型自行区分型号）；
    默认 canonical ``hv9`` 口径保持 ``protocol=False``，与 v0.3.1 结果同口径可比。
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .. import config
from ..features import hv9 as hv9_feat
from ..models.family import FamilyModel
from ..taxonomy import (
    HV9_ALL_CLASSES, HV9_FAMILY_ZH, HV9_HV_CLASSES, HV9_ORDINARY_CLASSES,
)
from . import rules

DEFAULT_MODEL = config.ARTIFACTS / "hv9_family.pkl"
DEFAULT_POLICY = config.ARTIFACTS / "hv9_policy.json"
PROTO_MODEL = config.ARTIFACTS / "hv9_family_proto.pkl"
PROTO_POLICY = config.ARTIFACTS / "hv9_policy_proto.json"


@dataclass
class HV9Policy:
    """hv9 判定策略（阈值是数据产物：由 train_hv9 在验证集上标定后写入 artifacts/hv9_policy.json）。"""

    version: str = "v0.4.0"
    t_hv: float = 0.60         # 高价值聚合概率门槛：P(hv|可行) ≥ t_hv 且 ≥ P(ordinary) 才判高价值
    t_low: float = 0.35        # 普通类接受门槛：最大普通类概率 ≥ t_low 且 ≥ P(hv) → ordinary_*
    t_noise: float = 0.60      # 判为 ordinary_noise 且 maxp≥此值 → no_signal（无信号）
    type_prior: bool = True    # 高带 Link4A/Link22 同波形先验归并（归并到 Link4A）
    mask_feasible: bool = True  # 用 fc/fs 规格频段裁剪候选集
    temperature: float = 1.0   # 概率温度缩放（T=1 不缩放；calibrate_hv9 在验证集上拟合）
    protocol: bool = False     # 协议仿真口径（hv9_proto：Link4A=2FSK、Link22=QPSK，可区分）
    classes: list[str] = field(default_factory=lambda: list(HV9_ALL_CLASSES))
    hv_classes: list[str] = field(default_factory=lambda: list(HV9_HV_CLASSES))
    ordinary_classes: list[str] = field(default_factory=lambda: list(HV9_ORDINARY_CLASSES))
    thresholds: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "HV9Policy":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})

    def save(self, path=None) -> str:
        p = Path(path or DEFAULT_POLICY)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return str(p)

    @classmethod
    def load(cls, path=None) -> "HV9Policy":
        p = Path(path or DEFAULT_POLICY)
        if not p.exists():
            return cls()
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))


class HV9Analyzer:
    def __init__(self, model: FamilyModel, policy: HV9Policy | None = None):
        self.model = model
        self.policy = policy or HV9Policy()
        self.classes = list(model.classes)
        missing = [c for c in HV9_ALL_CLASSES if c not in set(self.classes)]
        if missing:
            raise ValueError(f"模型缺少 hv9 类别: {missing}")

    # ---------------------------------------------------------------- 判定
    def raw_probs(self, feats: dict) -> dict[str, float]:
        x = hv9_feat.vector(feats)
        raw = self.model.prob_dict(x)
        probs = {c: float(raw.get(c, 0.0)) for c in HV9_ALL_CLASSES}
        temp = float(getattr(self.policy, "temperature", 1.0) or 1.0)
        if abs(temp - 1.0) > 1e-9:
            inv = 1.0 / temp
            scaled = {c: max(v, 0.0) ** inv for c, v in probs.items()}
            tot = sum(scaled.values())
            if tot > 1e-12:
                probs = {c: v / tot for c, v in scaled.items()}
        return probs

    def candidates(self, fc_hz, fs_hz):
        return rules.feasible(fc_hz, fs_hz, self.classes)

    def decide(self, raw: dict[str, float], *, fc_hz: float | None, fs_hz: float | None) -> dict:
        feas = self.candidates(fc_hz, fs_hz)
        use = list(feas) if (self.policy.mask_feasible and feas) else list(HV9_ALL_CLASSES)
        masked = {c: float(raw.get(c, 0.0)) if c in use else 0.0 for c in HV9_ALL_CLASSES}
        tot = float(sum(masked.values()))
        if tot <= 1e-12:
            masked = {c: float(raw.get(c, 0.0)) for c in HV9_ALL_CLASSES}
            tot = float(sum(masked.values())) or 1.0
        probs = {c: v / tot for c, v in masked.items()}

        # 聚合高价值概率 / 普通概率（都在裁剪后的支持集内）
        p_hv = float(sum(probs[c] for c in HV9_HV_CLASSES if c in use))
        p_ord = float(sum(probs[c] for c in HV9_ORDINARY_CLASSES if c in use))
        argmax_all = max(probs, key=lambda c: probs[c])
        hv_use = [c for c in HV9_HV_CLASSES if c in use]
        ord_use = [c for c in HV9_ORDINARY_CLASSES if c in use]
        best_hv = max(hv_use, key=lambda c: probs[c]) if hv_use else None
        best_ord = max(ord_use, key=lambda c: probs[c]) if ord_use else None

        # 高价值接受：聚合概率达门槛且不低于普通类总概率
        hv_accept = (best_hv is not None and p_hv >= self.policy.t_hv and p_hv >= p_ord)
        pred = best_hv if best_hv is not None else argmax_all
        prior_note = None
        if self.policy.type_prior:
            pred, prior_note = rules.resolve_type(pred, use)
        check_ok, check_bad = rules.check(pred, fc_hz, fs_hz)

        if hv_accept:
            if check_ok:
                reason, verdict = f"high_value_{pred}", "high_value"
            else:
                reason, verdict = "evidence_insufficient", "evidence_insufficient"
        elif argmax_all == "ordinary_noise" and probs["ordinary_noise"] >= self.policy.t_noise:
            reason, verdict = "no_signal", "no_signal"
        elif (best_ord is not None and p_ord > p_hv and best_ord.startswith("ordinary_")
              and probs[best_ord] >= self.policy.t_low):
            reason, verdict = f"ordinary_{best_ord}", "ordinary"
        else:
            reason, verdict = "unknown_signal", "unknown"

        is_hv = verdict == "high_value"
        # 展示用主类与置信度：高价值/证据不足 → 可行高价值族 argmax；其余 → 全局 argmax
        pred_class = pred if verdict in ("high_value", "evidence_insufficient") else argmax_all
        if verdict in ("high_value", "evidence_insufficient"):
            conf = p_hv
        elif verdict == "no_signal":
            conf = float(probs["ordinary_noise"])
        elif verdict == "ordinary" and best_ord is not None:
            conf = float(probs[best_ord])
        else:
            conf = float(max(p_hv, p_ord))
        return {
            "is_high_value": bool(is_hv),
            "family": pred if is_hv else None,
            "pred_class": pred_class,
            "confidence": round(conf, 4),
            "p_hv": round(p_hv, 5),
            "p_ord": round(p_ord, 5),
            "argmax_class": argmax_all,
            "type_prior_note": prior_note,
            "reason": reason,
            "verdict": verdict,
            "probs": {c: round(v, 5) for c, v in probs.items()},
            "prediction_set": list(feas) if feas else list(HV9_ALL_CLASSES),
            "feasible": list(feas),
            "consistency_ok": bool(check_ok),
            "consistency_bad": list(check_bad),
            "family_zh": HV9_FAMILY_ZH.get(pred_class, pred_class),
        }

    def classify(self, feats, fc, fs):
        raw = self.raw_probs(feats)
        return raw, self.decide(raw, fc_hz=fc, fs_hz=fs)

    def analyze(self, iq: np.ndarray, fs_hz: float, fc_hz: float | None = None) -> dict:
        t0 = time.perf_counter()
        x = np.asarray(iq, dtype=np.complex128).reshape(-1)
        fs = float(fs_hz)
        fc = float(fc_hz) if fc_hz is not None else None
        ext = hv9_feat.extract_hv9(x, fs, fc)
        f = ext["feats"]
        raw, dec = self.classify(f, fc, fs)
        ev = {
            "b95_khz": round(float(f.get("b95_hz", 0.0)) / 1e3, 1),
            "bw_band_khz": round(float(f.get("bw_band_hz", 0.0)) / 1e3, 1),
            "snr_est_db": round(float(f.get("snr_est_db", 0.0)), 2),
            "flatness": round(float(f.get("flatness", 0.0)), 3),
            "comb_sig": round(float(f.get("comb_sig", 0.0)), 2),
            "comb_sig1": round(float(f.get("comb_sig1", 0.0)), 2),
            "comb_sig_top3": round(float(f.get("comb_sig_top3", 0.0)), 2),
            "comb_kflat": round(float(f.get("comb_kflat", 0.0)), 3),
            "comb_ok": bool(f.get("comb_ok", 0.0)),
            "psd_excess_w_snr_db": round(float(f.get("psd_excess_w_snr_db", 0.0)), 2),
            "hop_rate_hz": round(float(f.get("hop_rate_hz", 0.0)), 1),
            "hop_n_chan": round(float(f.get("hop_n_chan", 0.0)), 1),
            "pulse_n": round(float(f.get("pulse_n", 0.0)), 1),
            "pulse_w_med_ms": round(float(f.get("pulse_w_med_ms", 0.0)), 4),
            "p_hv": round(dec["p_hv"], 4),
            "p_ord": round(dec["p_ord"], 4),
            "stratum": f"fs={fs / 1e6:g}MHz",
        }
        dur_ms = 1e3 * len(x) / fs if fs > 0 else 0.0
        out = {
            **dec,
            "probs_raw": {c: round(v, 5) for c, v in raw.items()},
            "feats": {k: float(v) for k, v in f.items()},
            "evidence": ev,
            "meta": {
                "profile": "hv9_proto" if self.policy.protocol else "hv9",
                "n": int(len(x)),
                "fs_hz": fs,
                "fc_hz": fc,
                "dur_ms": round(dur_ms, 3),
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "policy_version": self.policy.version,
                "protocol": bool(self.policy.protocol),
                "temperature": float(getattr(self.policy, "temperature", 1.0) or 1.0),
            },
        }
        # 与 civil 结果对齐的便捷字段（页面/报告/旧调用方按需读取）
        out["features"] = out["feats"]
        out["type_zh"] = HV9_FAMILY_ZH.get(dec["pred_class"], dec["pred_class"])
        out["open_set"] = {}
        out["need"] = []
        if dec["reason"] == "unknown_signal":
            out["need"] = ["higher_snr_or_more_dwell"]
        elif dec["reason"] == "evidence_insufficient":
            out["need"] = ["manual_review"]
        out["signals"] = [{
            "t0": 0.0, "t1": round(dur_ms / 1000.0, 6),
            "is_high_value": out["is_high_value"], "family": out["family"],
            "confidence": out["confidence"], "reason": out["reason"],
        }]
        out["top3"] = sorted(probs_items(dec["probs"]), key=lambda kv: -kv[1])[:3]
        out["meta"]["elapsed_s"] = round(time.perf_counter() - t0, 3)
        out["elapsed_s"] = out["meta"]["elapsed_s"]
        return out


def probs_items(d: dict) -> list[tuple[str, float]]:
    return [(k, v) for k, v in d.items()]


_CACHE: dict[str, HV9Analyzer] = {}


def load_hv9_defaults(model_path=None, policy_path=None, *, protocol: bool = False) -> HV9Analyzer:
    """加载 hv9 默认模型/策略；``protocol=True`` 且未显式给路径时用协议仿真产物。"""
    mp = Path(model_path or (PROTO_MODEL if protocol else DEFAULT_MODEL))
    pp = Path(policy_path or (PROTO_POLICY if protocol else DEFAULT_POLICY))
    key = f"{mp.resolve()}|{pp.resolve()}"
    if key not in _CACHE:
        if not mp.exists():
            raise FileNotFoundError(f"未找到 hv9 模型：{mp}（先运行 python -m newsig.scripts.train_hv9）")
        _CACHE[key] = HV9Analyzer(FamilyModel.load(mp), HV9Policy.load(pp))
    return _CACHE[key]


def analyze_hv9(iq, fs_hz, fc_hz=None, *, model=None, policy=None,
                model_path=None, policy_path=None, protocol: bool = False) -> dict:
    """单条 IQ → hv9 结果；model/policy 可注入（测试/训练用），默认加载 artifacts。"""
    if model is None and policy is None:
        an = load_hv9_defaults(model_path, policy_path, protocol=protocol)
    else:
        an = HV9Analyzer(model, policy)
    return an.analyze(np.asarray(iq, dtype=np.complex128), fs_hz, fc_hz)
