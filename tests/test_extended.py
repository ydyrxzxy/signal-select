"""v2 工程化扩展测试：LTT、分层共形、打分一致性/融合、审计、协议 CI、开集、航迹、新类发现、CLI、特征模式。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from newsig.data import synth
from newsig.decision import audit, consistency
from newsig.decision.policy import Policy
from newsig.detect.tracker import Tracker, box_iou
from newsig.eval import protocol
from newsig.features import base as feat_base
from newsig.models import conformal, ltt, novelty, openset
from newsig.models.family import CLASSES

ROOT = Path(__file__).resolve().parents[1]


def test_ltt_risk_pvalue_and_threshold():
    good = np.zeros(200)
    assert ltt.risk_pvalue(good, 0.05) < 0.05
    bad = np.ones(200)
    assert ltt.risk_pvalue(bad, 0.05) == 1.0
    km = np.linspace(0.6, 1.0, 200)
    t = ltt.ltt_unknown_threshold(km, alpha=0.05, delta=0.05)
    assert 0.0 <= t <= 0.8
    cert = ltt.ltt_strata_certify(
        {"a": {"correct": [1.0] * 100}, "b": [1.0] * 10},
        alpha=0.05, delta=0.05, min_n=30)
    assert cert["a"]["feasible"] is True and cert["b"]["feasible"] is False


def test_conformal_stratified_fallback():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(len(CLASSES)), size=600)
    y = np.array([CLASSES[i] for i in rng.integers(0, len(CLASSES), 600)])
    strata = [conformal.stratum_key(s, 0.02) for s in rng.uniform(-18, 2, 600)]
    table = conformal.fit_mondrian_stratified(probs, y, CLASSES, 0.1, strata, min_n=20)
    assert "global" in table and "strata" in table
    p = {c: 0.001 for c in CLASSES}
    p["entel_fm"] = 0.9
    ps = conformal.prediction_set_stratified(p, table, CLASSES, "s0|d0", q_floor=0.05)
    assert "entel_fm" in ps
    assert conformal.stratum_key(-15, 0.02) == "s0|d0"
    assert conformal.stratum_key(0, 0.02) == "s3|d0"


def test_consistency_score_typecheck_fusion():
    feats_ok = {"b95_hz": 12e3, "snr_est_db": 3.0, "comb_sig": 1.0}
    sc = consistency.score("entel_fm", feats_ok, 160e6)
    assert sc["level"] == 1.0 and sc["raw"] > 0.9
    sc_low = consistency.score("entel_fm", {**feats_ok, "snr_est_db": -5.0}, 160e6)
    assert sc_low["level"] == 0.5 and sc_low["soft_fails"] == ["snr_low"]
    assert consistency.typecheck("entel_fm", feats_ok)[0] is True
    p = {"entel_fm": 0.45, "fm_voice": 0.55}
    fused = consistency.fuse_probs(p, {"b95_hz": 40e3, "snr_est_db": 3.0}, 160e6)
    assert fused["detail"]["entel_fm"]["consistency"] == 0.0
    assert fused["probs"]["entel_fm"] < 0.45


def test_policy_v2_fusion_strata_openset():
    qstr = {"global": {c: 0.9 for c in CLASSES}, "strata": {"s1|d0": {c: 0.9 for c in CLASSES}}}
    pol = Policy(q_hat={c: 0.9 for c in CLASSES}, t_unknown=0.5, q_strata=qstr,
                 fusion=True, openset_alpha=0.05)
    p = {c: 0.01 for c in CLASSES}
    p["entel_fm"] = 0.9
    feats = {"b95_hz": 12e3, "snr_est_db": 3.0, "comb_sig": 8.0}
    out = pol.decide(p, feats, fc_hz=160e6, stratum="s1|d0",
                     openset={"p_combined": 0.5, "is_unknown": False})
    assert out["is_high_value"] is True and out["family"] == "entel_fm"
    p_low = {c: 0.1 for c in CLASSES}
    p_low["entel_fm"] = 0.2
    out2 = pol.decide(p_low, feats, fc_hz=160e6, stratum="s1|d0",
                      openset={"p_combined": 0.001, "is_unknown": True})
    assert out2["is_high_value"] is False and out2["reason"] == "unknown_signal"
    assert out2["evidence"]["openset"]["is_unknown"] is True
    pol_nf = Policy(q_hat={c: 0.9 for c in CLASSES}, t_unknown=0.2)
    out3 = pol_nf.decide(p, {**feats, "b95_hz": 40e3}, fc_hz=160e6, stratum="s1|d0",
                         openset={"p_combined": 0.5, "is_unknown": False})
    assert out3["is_high_value"] is False and out3["reason"].startswith("evidence_insufficient")


def test_audit_rates_and_drift(tmp_path):
    rows = [
        {"reason": "ordinary_gsm", "is_high_value": False, "snr_db": 0, "truth": "ordinary_digital"},
        {"reason": "unknown_signal", "is_high_value": False, "snr_db": -15, "truth": "starlink"},
        {"reason": "high_value_entel_fm", "is_high_value": True, "family": "entel_fm",
         "truth": "entel_fm", "snr_db": 0},
    ]
    assert audit.is_undetermined("unknown_signal") and not audit.is_undetermined("ordinary_gsm")
    assert audit.undetermined_rate(rows) == pytest.approx(1 / 3, abs=1e-6)
    rep = audit.bias_report(rows)
    assert rep["n"] == 3 and "reasons" in rep
    tr = audit.AuditTracker(tmp_path / "a.jsonl")
    tr.record({"reason": "x"})
    tr.record({"reason": "y"})
    assert len(tr.load()) == 2 and tr.summary()["n"] == 2


def test_protocol_ci():
    r, lo, hi = protocol.wilson_ci(13, 120)
    assert r == round(13 / 120, 4) and lo <= r <= hi
    m = {"hv": {"n": 10, "hit_exact": 5},
         "ordinary": {"n": 100, "false_accept": 0},
         "unseen": {"n": 10, "rejected": 10}, "by_snr": {}}
    protocol.add_confidence_intervals(m)
    assert m["hv"]["hit_exact_ci"][0] <= 0.5 <= m["hv"]["hit_exact_ci"][1]
    assert m["ordinary"]["false_accept_upper95"] > 0


def test_tracker_confirms_track():
    tr = Tracker(min_hits=3, iou_thr=0.2)
    for k in range(3):
        tr.update([{"t0": 0.01 * k, "t1": 0.01 * k + 0.02, "f0": 0.0, "f1": 1.0,
                    "family": "entel_fm", "confidence": 0.8}], t_now=0.01 * k)
    c = tr.confirmed()
    assert len(c) == 1 and c[0].family == "entel_fm"
    assert box_iou({"t0": 0, "t1": 2, "f0": 0, "f1": 1},
                   {"t0": 0, "t1": 1, "f0": 0, "f1": 1}) == pytest.approx(0.5)


def test_novelty_prototype_and_incremental():
    rng = np.random.default_rng(0)
    bank = novelty.PrototypeBank(["a", "b"]).fit(
        np.vstack([np.ones((10, 4)), 2 * np.ones((10, 4))]),
        np.array(["a"] * 10 + ["b"] * 10), ["a", "b"])
    name, sim = bank.match(np.ones(4))
    assert name == "a" and sim > 0.99
    le = novelty.IncrementalLearner(bank, min_cluster_size=5)
    blob = np.tile(np.array([0.0, 0.0, 1.0, 0.0]), (30, 1)) + rng.normal(0, 0.001, (30, 4))
    le.observe(blob)
    added = le.step()
    assert added and added[0]["name"].startswith("novel_")


def test_openset_scorer_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    d = 6
    base = rng.normal(size=(2, d))
    labels = np.array(["a"] * 100 + ["b"] * 100)
    emb = np.vstack([base[0] + rng.normal(0, 0.1, (100, d)),
                     base[1] + rng.normal(0, 0.1, (100, d))])
    p = np.array([[0.9, 0.1]] * 100 + [[0.1, 0.9]] * 100)
    s = openset.OpenSetScorer(["a", "b"], alpha=0.05).fit(p, labels, ["a", "b"], embeddings=emb)
    r = s.score_one({"a": 0.9, "b": 0.1}, embedding=emb[0])
    assert "p_combined" in r and 0.0 <= r["p_combined"] <= 1.0
    s2 = openset.OpenSetScorer.load(s.save(tmp_path / "os.npz"))
    r2 = s2.score_one({"a": 0.9, "b": 0.1}, embedding=emb[0])
    assert r2["p_combined"] == pytest.approx(r["p_combined"])


def test_base_extract_modes():
    rng = np.random.default_rng(1)
    rec = synth.make_record("entel_fm", 0.0, rng)
    a = feat_base.extract(rec["iq"], rec["fs_hz"], rec["fc_hz"])
    b = feat_base.extract(rec["iq"], rec["fs_hz"], rec["fc_hz"], weighted=True)
    c = feat_base.extract(rec["iq"], rec["fs_hz"], rec["fc_hz"], looks=[rec["iq"]])
    assert a["diag"]["feature_version"] == "v1" and b["diag"]["feature_version"] == "v2"
    assert c["diag"]["n_looks"] == 2
    assert np.all(np.isfinite(feat_base.vector(b["feats"])))
    assert a["feats"]["comb_sig_top3"] != 0.0


def test_cli_version():
    r = subprocess.run([sys.executable, "-m", "newsig", "version"],
                       capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0 and r.stdout.strip()
