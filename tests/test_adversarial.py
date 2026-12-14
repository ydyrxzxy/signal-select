"""对抗与鲁棒性测试（v0.2.2）：错误频段/带宽伪装/无 CP 证据/未见类/畸形输入不得误判高价值。"""
from __future__ import annotations

import numpy as np

from newsig.data import synth
from newsig.decision.policy import Policy
from newsig.models.family import CLASSES


def _pol():
    return Policy(q_hat={c: 0.9 for c in CLASSES}, t_unknown=0.5, q_floor=0.0)


def test_wrong_band_rejected():
    pol = _pol()
    p = {c: 0.01 for c in CLASSES}
    p["entel_fm"] = 0.9
    feats = {"b95_hz": 12e3, "snr_est_db": 3.0, "comb_sig": 1.0}
    # 特征看起来像 Entel，但载频声明在 Starlink 频段（含 fc 一致性硬约束）
    out = pol.decide(p, feats, fc_hz=12e9)
    assert out["is_high_value"] is False
    assert out["reason"].startswith("evidence_insufficient") and "fc_out_of_band" in out["reason"]


def test_bandwidth_mimic_rejected():
    pol = _pol()
    p = {c: 0.01 for c in CLASSES}
    p["entel_fm"] = 0.9
    # 声称 Entel 但实测占用带宽 50 MHz（伪装为窄带目标）
    feats = {"b95_hz": 50e6, "snr_est_db": 10.0, "comb_sig": 1.0}
    out = pol.decide(p, feats, fc_hz=160e6)
    assert out["is_high_value"] is False
    assert "b95>" in out["reason"]


def test_starlink_without_cp_evidence_rejected():
    pol = _pol()
    p = {c: 0.01 for c in CLASSES}
    p["starlink"] = 0.95
    # 无 CP 主峰证据（sig1<8σ）：由硬否决改为软降级，置信度×0.75 但保留判定
    feats = {"b95_hz": 120e6, "snr_est_db": 2.0, "comb_sig": 12.0, "comb_sig1": 5.0}
    out = pol.decide(p, feats, fc_hz=11.7e9)
    assert out["is_high_value"] is True
    assert out["confidence"] <= 0.95 * 0.75 + 1e-6
    assert any(f.startswith("comb_sig1<") for f in out["evidence"]["consistency_fails"])
    # 硬约束（带宽不足）仍然否决
    feats_bad = {"b95_hz": 20e6, "snr_est_db": 2.0, "comb_sig": 12.0, "comb_sig1": 20.0}
    out_bad = pol.decide(p, feats_bad, fc_hz=11.7e9)
    assert out_bad["is_high_value"] is False
    assert out_bad["reason"].startswith("evidence_insufficient") and "b95<" in out_bad["reason"]


def test_unseen_like_low_confidence_rejected():
    pol = _pol()
    p = {c: 0.2 for c in CLASSES}
    out = pol.decide(p, {"b95_hz": 12e3, "snr_est_db": 0.0, "comb_sig": 1.0}, fc_hz=160e6)
    assert out["is_high_value"] is False and out["reason"] == "unknown_signal"


def test_pipeline_robust_to_degenerate_inputs():
    from newsig.pipeline import analyze

    for iq in (np.zeros(64, np.complex64), np.ones(1000, np.complex128),
               np.exp(2j * np.pi * 0.01 * np.arange(2048))):
        res = analyze(iq, 500e3, 160e6)
        assert res["is_high_value"] is False


def test_pipeline_noise_and_unseen_not_high_value():
    from newsig.pipeline import analyze

    rng = np.random.default_rng(7)
    for fam in ("noise", "gfsk_hop", "chirp"):
        rec = synth.make_record(fam, 0.0, rng)
        res = analyze(rec["iq"], rec["fs_hz"], rec["fc_hz"])
        assert res["is_high_value"] is False, fam
