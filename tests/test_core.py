"""核心单元测试（不依赖外部数据/模型，除最后一条需 artifacts）。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from newsig.data import synth
from newsig.decision import consistency
from newsig.decision.policy import Policy
from newsig.detect.multi import energy_events
from newsig.features import base as feat_base
from newsig.models import conformal, openset
from newsig.models.family import CLASSES


def test_make_record_shapes():
    rng = np.random.default_rng(0)
    r = synth.make_record("entel_fm", 0.0, rng)
    assert r["iq"].ndim == 1 and len(r["iq"]) == int(round(0.02 * 500e3))
    assert r["family"] == "entel_fm" and r["label"] == "high_value"
    r2 = synth.make_record("starlink", 0.0, rng)
    assert r2["fs_hz"] in (125e6, 187.5e6, 240e6, 250e6)
    assert len(r2["iq"]) == int(round(0.02 * r2["fs_hz"]))


def test_features_finite():
    rng = np.random.default_rng(1)
    for fam in ("entel_fm", "gsm", "wifi", "tone", "noise"):
        rec = synth.make_record(fam, -5.0, rng)
        ex = feat_base.extract(rec["iq"], rec["fs_hz"], rec["fc_hz"])
        v = feat_base.vector(ex["feats"])
        assert np.all(np.isfinite(v)), fam
        assert v.size == len(feat_base.FEATURE_NAMES)


def test_conformal_quantile_monotone():
    rng = np.random.default_rng(2)
    probs = rng.dirichlet(np.ones(len(CLASSES)), size=500)
    y = np.array([CLASSES[i] for i in rng.integers(0, len(CLASSES), 500)])
    q90 = conformal.fit_mondrian(probs, y, CLASSES, 0.10)
    q50 = conformal.fit_mondrian(probs, y, CLASSES, 0.50)
    for c in CLASSES:
        assert q50[c] <= q90[c] + 1e-12


def test_policy_entel_and_ordinary():
    pol = Policy(q_hat={c: 0.9 for c in CLASSES}, t_unknown=0.3)
    p = {c: 0.01 for c in CLASSES}
    p["entel_fm"] = 0.90
    feats = {"b95_hz": 12e3, "snr_est_db": 3.0, "comb_sig": 1.0, "comb_kflat": 0.0}
    out = pol.decide(p, feats, fc_hz=160e6)
    assert out["is_high_value"] is True and out["family"] == "entel_fm"

    p2 = {c: 0.01 for c in CLASSES}
    p2["fm_voice"] = 0.92
    out2 = pol.decide(p2, feats, fc_hz=160e6)
    assert out2["is_high_value"] is False and out2["reason"].startswith("ordinary_")

    p3 = {c: 0.01 for c in CLASSES}
    p3["noise"] = 0.95
    out3 = pol.decide(p3, feats, fc_hz=160e6)
    assert out3["reason"] == "no_signal"


def test_consistency_guards():
    ok, _, _ = consistency.check("entel_fm", {"b95_hz": 12e3, "snr_est_db": 3.0}, 160e6)
    assert ok
    ok2, _, _ = consistency.check("entel_fm", {"b95_hz": 40e3, "snr_est_db": 3.0}, 160e6)
    assert not ok2
    ok3, _, _ = consistency.check("starlink", {"b95_hz": 120e6, "comb_sig1": 12.0, "comb_kflat": 0.5}, 11.7e9)
    assert ok3
    ok4, _, _ = consistency.check("starlink", {"b95_hz": 120e6, "comb_sig1": 2.0, "comb_kflat": 0.5}, 11.7e9)
    assert not ok4
    # 守卫按主峰 sig1：多谐波平均 comb_sig 高但 sig1 低仍需拒绝；反之 sig1 高即可通过
    ok5, fails5, _ = consistency.check("starlink", {"b95_hz": 120e6, "comb_sig": 12.0, "comb_sig1": 5.0}, 11.7e9)
    assert not ok5 and any("comb_sig1<" in f for f in fails5)
    ok6, _, _ = consistency.check("starlink", {"b95_hz": 120e6, "comb_sig": 5.8, "comb_sig1": 23.8}, 11.7e9)
    assert ok6


def test_openset_threshold_present():
    t = openset.fit_unknown_threshold([0.95, 0.9, 0.85, 0.8], [0.4, 0.45, 0.5, 0.52], min_known=0.9)
    assert 0.4 < t <= 0.95


def test_energy_events_multi():
    fs = 1e6
    rng = np.random.default_rng(0)
    n = int(0.02 * fs)
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.01
    x[2000:4000] += np.exp(1j * np.pi / 2 * np.arange(2000))
    ev = energy_events(x, fs)
    assert len(ev) >= 1
    assert all(0.0 <= a < b <= 0.02 + 1e-9 for a, b in ev)


def test_policy_q_floor_keeps_tight_class_alive():
    # 合成→实测漂移场景：q_hat 极小（0.0005），maxp=0.999 仍应进入预测集
    q_tiny = {c: 0.9 for c in CLASSES}
    q_tiny["starlink"] = 0.0005
    pol = Policy(q_hat=q_tiny, t_unknown=0.5, q_floor=0.01)
    p = {c: 0.001 for c in CLASSES}
    p["starlink"] = 0.999
    feats = {"b95_hz": 120e6, "snr_est_db": 3.0, "comb_sig1": 12.0}
    out = pol.decide(p, feats, fc_hz=11.7e9)
    assert out["is_high_value"] is True and out["family"] == "starlink"
    # q_floor 关闭时预测集为空 → 拒判
    pol0 = Policy(q_hat=q_tiny, t_unknown=0.5, q_floor=0.0)
    out0 = pol0.decide(p, feats, fc_hz=11.7e9)
    assert out0["is_high_value"] is False and out0["reason"] == "unknown_signal"


def test_comb_alt_candidate_keeps_default_and_exposes_multi_harmonic():
    # 默认选择保持旧口径（单谐波伪峰可胜出），alt 给出 k>=2 的多谐波备选用于救援
    from newsig.features import comb

    rng = np.random.default_rng(5)
    seglen = 16384
    fs = 240e6
    c = np.full(seglen, 0.02) + rng.normal(0.0, 2e-4, seglen)
    L = 1024
    sigma = 2e-4
    for k, score in enumerate([13.6, 3.1, 3.0, 2.8, 3.0, 3.5, 2.3], start=1):
        c[k * L] += score * sigma
    c[5437] += 9.0 * sigma
    r = comb._scan_core(c, seglen, fs, n_time=320000, with_alt=True)
    assert r["ok"]
    alt = r.get("alt")
    assert alt is not None and alt["k"] >= 2 and abs(alt["L"] - L) <= 12
    assert alt["sig1"] >= 10.0 and alt["kflat"] <= 0.35
    from newsig.decision.consistency import effective_sig1

    feats = {"comb_sig1": r["sig1"], "comb_k": r["k"],
             "comb_sig1_alt": alt["sig1"], "comb_k_alt": alt["k"],
             "comb_kflat_alt": alt["kflat"]}
    s, used = effective_sig1(feats)
    assert used and s >= alt["sig1"] - 1e-9


def test_pipeline_if_artifacts_present():
    art = Path(__file__).resolve().parents[1] / "newsig" / "artifacts"
    if not (art / "family_v1.pkl").exists():
        pytest.skip("model artifacts not trained yet")
    from newsig.pipeline import analyze

    rng = np.random.default_rng(3)
    rec = synth.make_record("entel_fm", 0.0, rng)
    r = analyze(rec["iq"], rec["fs_hz"], rec["fc_hz"])
    for k in ("is_high_value", "family", "confidence", "reason", "probs", "prediction_set",
              "type_zh", "features", "open_set", "top3", "verdict", "need", "signals"):
        assert k in r
    assert r["verdict"] in ("high_value", "ordinary", "undetermined", "no_signal")


def test_detector_shape_helpers():
    """矩形谱图 (n_freq, n_time) 的形状解析 / 谱图 / 框换算保持一致。"""
    from newsig.data import multisig
    from newsig.features.spectrogram import img_shape, parse_img_shape, stft_image

    assert img_shape(96) == (96, 96) and img_shape((192, 96)) == (192, 96)
    assert parse_img_shape("192x96") == (192, 96) and parse_img_shape(96) == (96, 96)
    iq = np.random.default_rng(0).normal(size=4096) + 1j * np.random.default_rng(1).normal(size=4096)
    assert stft_image(iq, 1e6, shape=(64, 32)).shape == (64, 32)
    b = multisig.boxes_to_xyxy([{"t0": 0.25, "t1": 0.5, "f0": 0.0, "f1": 1.0}], (192, 96))
    assert np.allclose(b, [[24.0, 0.0, 48.0, 192.0]])
