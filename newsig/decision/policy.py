"""判定层：由族概率 + 共形预测集 + 结构一致性/类型校验 + 开集分数给出结论。

v2 新增（均可选，缺省保持 v1 行为）：
  * fusion=True      —— 一致性 logit 融合（consistency.fuse_probs）
  * q_strata         —— 分层 Mondrian 共形表（{"global":..., "strata": {...}}）
  * openset          —— decide 时传入 {"p_combined": float, "is_unknown": bool} 等，
                        开集判定为未知时输出 unknown_signal 并在 evidence 记录 p 值
  * 一致性打分 0/0.5/1：0 拒绝（evidence_insufficient），0.5 置信度减半，1 正常
"""
from __future__ import annotations

import json
from pathlib import Path

from ..models import conformal
from ..models.family import CLASSES, HV_CLASSES
from . import consistency


class Policy:
    def __init__(self, q_hat: dict[str, float] | None = None, t_unknown: float = 0.5,
                 classes: list[str] | None = None, q_floor: float = 0.01,
                 q_strata: dict | None = None, fusion: bool = False,
                 openset_alpha: float | None = None, version: str = "v2"):
        self.classes = list(classes or CLASSES)
        self.q_hat = dict(q_hat or {c: 1.0 for c in self.classes})
        for c in self.classes:
            self.q_hat.setdefault(c, 1.0)
        self.t_unknown = float(t_unknown)
        self.q_floor = float(q_floor)
        # q_strata 统一成 {"global": {...}, "strata": {stratum: {...}}}；
        # 兼容历史 policy_v2.json 里只存了 {stratum: {...}} 的形态。
        if q_strata and not ("strata" in q_strata or "global" in q_strata):
            q_strata = {"global": self.q_hat, "strata": q_strata}
        self.q_strata = q_strata
        self.fusion = bool(fusion)
        self.openset_alpha = None if openset_alpha is None else float(openset_alpha)
        self.version = version

    # ------------------------------------------------------------------ 判定
    def decide(self, probs: dict[str, float], feats: dict, fc_hz: float | None = None,
               *, openset: dict | None = None, stratum: str | None = None,
               dur_s: float | None = None, q_multiplier: float = 1.0) -> dict:
        p_raw = {c: float(probs.get(c, 0.0)) for c in self.classes}
        ev = {
            "b95_khz": round(float(feats.get("b95_hz", 0.0)) / 1e3, 1),
            "snr_est_db": round(float(feats.get("snr_est_db", 0.0)), 2),
            "comb_sig": round(float(feats.get("comb_sig", 0.0)), 2),
            "comb_sig1": round(float(feats.get("comb_sig1", 0.0)), 2),
            "comb_sig_top3": round(float(feats.get("comb_sig_top3", 0.0)), 2),
            "comb_kflat": round(float(feats.get("comb_kflat", 0.0)), 3),
        }
        if stratum is not None:
            ev["stratum"] = stratum
        # 共形集必须用原始模型概率（q_hat 是在原始概率上标定的）；
        # 融合后的概率只用于判定/置信度，不能反过来喂给共形集。
        if self.q_strata:
            pset = conformal.prediction_set_stratified(p_raw, self.q_strata, self.classes, stratum,
                                                       self.q_floor, q_multiplier=q_multiplier)
        else:
            pset = conformal.prediction_set(p_raw, self.q_hat, self.classes, self.q_floor,
                                            q_multiplier=q_multiplier)
        p = dict(p_raw)
        fusion_detail = None
        if self.fusion:
            fused = consistency.fuse_probs(p, feats, fc_hz)
            p = {c: float(fused["probs"].get(c, 0.0)) for c in self.classes}
            fusion_detail = {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                 for kk, vv in v.items()} for k, v in fused["detail"].items()}
            ev["fusion"] = fusion_detail
        pred = max(p, key=p.get)
        maxp = p[pred]
        pset = sorted(pset, key=lambda c: -p[c])
        if openset is not None:
            ev["openset"] = {k: (round(v, 6) if isinstance(v, float) else v)
                             for k, v in openset.items() if k in ("p_combined", "is_unknown", "p_maxprob", "score_maxprob")}

        out = dict(is_high_value=False, family=None, confidence=round(maxp, 4), reason="",
                   pred_class=pred, prediction_set=pset,
                   probs={k: round(v, 4) for k, v in p.items()}, evidence=ev)
        if fusion_detail is not None:
            out["fusion"] = fusion_detail

        if pred == "noise" and maxp >= 0.6:
            out["reason"] = "no_signal"
            return out
        if openset is not None and bool(openset.get("is_unknown")) and maxp < self.t_unknown:
            out["reason"] = "unknown_signal"
            return out
        if maxp < self.t_unknown or not pset:
            out["reason"] = "unknown_signal"
            return out
        if pred == "noise":
            out["reason"] = "ordinary_noise"
            return out
        if pred in HV_CLASSES:
            sc = consistency.score(pred, feats, fc_hz)
            out["evidence"].update(sc["ev"])
            out["evidence"]["consistency_level"] = sc["level"]
            out["evidence"]["consistency_raw"] = round(sc["raw"], 4)
            if sc["level"] <= 0.0:
                out["reason"] = "evidence_insufficient:" + ",".join(sc["hard_fails"])
                return out
            if pred not in pset and not self.fusion:
                out["reason"] = "undetermined"
                return out
            other_hv = [c for c in pset if c in HV_CLASSES and c != pred]
            conf = p[pred] * (0.75 if sc["level"] < 1.0 else 1.0)
            out.update(is_high_value=True, family=pred, confidence=round(conf, 4))
            out["reason"] = f"high_value_{pred}" + ("_ambiguous" if other_hv else "")
            return out
        # 预测为普通类
        out["reason"] = f"ordinary_{pred}"
        hv_in = [c for c in pset if c in HV_CLASSES and p[c] >= 0.25]
        if hv_in:
            out["reason"] = f"undetermined_hv_vs_{pred}"
        return out

    # ------------------------------------------------------------------ 存取
    def to_dict(self) -> dict:
        d = {"q_hat": self.q_hat, "t_unknown": self.t_unknown,
             "classes": self.classes, "q_floor": self.q_floor,
             "fusion": self.fusion, "openset_alpha": self.openset_alpha,
             "version": self.version}
        if self.q_strata:
            d["q_strata"] = self.q_strata
        return d

    def save(self, path) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        return str(p)

    @classmethod
    def load(cls, path) -> "Policy":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(q_hat=d.get("q_hat"), t_unknown=d.get("t_unknown", 0.5),
                   classes=d.get("classes"), q_floor=d.get("q_floor", 0.01),
                   q_strata=d.get("q_strata"), fusion=d.get("fusion", False),
                   openset_alpha=d.get("openset_alpha"), version=d.get("version", "v1"))
