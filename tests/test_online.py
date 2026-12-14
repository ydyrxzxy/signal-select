"""在线 ACI 漂移闭环测试（v0.2.2）。"""
from __future__ import annotations

import numpy as np

from newsig.data import synth
from newsig.decision.online import AdaptiveConformal, OnlineACI, is_covered, load_online
from newsig.decision.policy import Policy
from newsig.models.family import CLASSES
from newsig.models import conformal


def test_adaptive_conformal_update_and_clamp():
    a = AdaptiveConformal(alpha=0.05, eta=0.1, gamma_max=0.5)
    g1 = a.update(False)  # err=1 -> +0.1*0.95
    assert abs(g1 - 0.095) < 1e-9 and a.q_multiplier > 1.0
    g2 = a.update(True)  # err=0 -> -0.1*0.05
    assert g2 < g1
    for _ in range(100):
        a.update(False)
    assert a.gamma == 0.5  # 裁剪到 gamma_max
    a.gamma = 0.0
    for _ in range(50):
        a.update(True)
    assert a.gamma == 0.0


def test_online_aci_persistence_and_report(tmp_path):
    p = tmp_path / "aci.json"
    a = OnlineACI(p, alpha=0.1, eta=0.2)
    row_ok = {"truth": "entel_fm", "prediction_set": ["entel_fm", "tone"], "reason": "high_value_entel_fm",
              "is_high_value": True}
    row_bad = {"truth": "starlink", "prediction_set": ["entel_fm"], "reason": "undetermined",
               "is_high_value": False}
    assert a.observe(row_ok, "entel_fm") is True
    assert a.observe(row_bad, "starlink") is False
    assert a.n_updates == 2 and a.n_covered == 1
    assert p.exists()
    b = load_online(p)
    assert b.n_updates == 2 and b.n_covered == 1
    assert abs(b.aci.gamma - a.aci.gamma) < 1e-12
    st = b.observe_report([row_ok, row_bad, {"reason": "x", "truth": None}])
    assert st["n_observed"] == 2
    assert load_online(p).n_updates == 4
    assert is_covered({"prediction_set": ["entel_fm"], "reason": "high_value_entel_fm"}, "entel_fm") is True
    assert is_covered({"prediction_set": ["tone"], "reason": "undetermined"}, "entel_fm") is False
    assert is_covered({"reason": "unknown_signal", "truth": "unseen", "is_high_value": False}, "unseen") is True


def test_policy_q_multiplier_opens_prediction_set():
    pol = Policy(q_hat={c: 0.0001 for c in CLASSES}, t_unknown=0.5, q_floor=0.0)
    probs = {c: 0.01 for c in CLASSES}
    probs["entel_fm"] = 0.9
    feats = {"b95_hz": 12e3, "snr_est_db": 3.0, "comb_sig": 1.0}
    out = pol.decide(probs, feats, fc_hz=160e6)
    assert out["is_high_value"] is False and out["reason"] == "unknown_signal"
    out2 = pol.decide(probs, feats, fc_hz=160e6, q_multiplier=10000.0)
    assert out2["is_high_value"] is True and out2["family"] == "entel_fm"
    # 分层版本同样生效
    qstr = {"global": {c: 0.0001 for c in CLASSES}, "strata": {}}
    assert conformal.prediction_set(probs, {c: 0.0001 for c in CLASSES}, CLASSES,
                                    q_floor=0.0, q_multiplier=1.0) == []
    assert "entel_fm" in conformal.prediction_set(probs, {c: 0.0001 for c in CLASSES}, CLASSES,
                                                   q_floor=0.0, q_multiplier=1000.0)
    assert conformal.prediction_set_stratified(probs, qstr, CLASSES, None, 0.0,
                                               q_multiplier=1000.0)


def test_pipeline_aci_feedback_updates_state(tmp_path):
    from newsig.pipeline import analyze

    state = tmp_path / "aci.json"
    aci = OnlineACI(state, alpha=0.05, eta=0.1)
    rng = np.random.default_rng(3)
    rec = synth.make_record("entel_fm", 0.0, rng)
    res = analyze(rec["iq"], rec["fs_hz"], rec["fc_hz"], aci=aci, truth="entel_fm")
    assert "q_multiplier" in res["meta"] and "aci_gamma" in res["meta"]
    assert aci.n_updates == 1  # 闭环反馈已执行
    assert state.exists() and load_online(state).n_updates == 1
