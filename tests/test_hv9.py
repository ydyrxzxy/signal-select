"""9 族高价值口径（hv9）测试：分类体系、规格规则、88 维特征、协议仿真、指标、analyzer 与旧口径并存。

数据无关：只用合成 IQ 与内存行数据；依赖 artifacts 的用例在没有训练产物时自动跳过（CI 可运行）。
"""
from __future__ import annotations

import numpy as np
import pytest

from newsig import taxonomy as tx
from newsig.features import hv9 as hv9_feat
from newsig.hv9 import analyzer as hv9_an
from newsig.hv9 import metrics as hv9_metrics
from newsig.hv9 import rules as hv9_rules

HAS_HV9_ARTIFACTS = (hv9_an.DEFAULT_MODEL.is_file() and hv9_an.DEFAULT_POLICY.is_file())
HAS_HV9_PROTO_ARTIFACTS = (hv9_an.PROTO_MODEL.is_file() and hv9_an.PROTO_POLICY.is_file())


def _noise(n: int = 200_000, fs: float = 10e6, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.02).astype(np.complex128)


def _hop(n: int = 200_000, fs: float = 10e6, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.zeros(n, dtype=np.complex128)
    dwell = 1600  # 跳频驻留：200k 点 / 1600 ≈ 125 跳，覆盖 ±fs/4 带宽
    for k in range(0, n, dwell):
        f = rng.uniform(-0.25, 0.25) * fs
        seg = x[k:k + dwell]
        t = np.arange(len(seg)) / fs
        seg[:] = np.exp(2j * np.pi * f * t) * np.exp(1j * rng.uniform(0, 2 * np.pi))
    x += (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.02
    return x


def test_taxonomy_hv9_single_source():
    """9 高价值 + 5 普通；高价值判定与中文名来自 taxonomy 单一真源。"""
    assert len(tx.HV9_HV_CLASSES) == 9
    assert len(tx.HV9_ALL_CLASSES) == 14
    assert set(tx.HV9_HV_CLASSES) == {"link4a", "link11", "link16", "link22", "starlink",
                                      "havequick", "spy1d", "spy6", "entel_fm"}
    for fam in tx.HV9_HV_CLASSES:
        assert tx.hv9_is_high_value(fam) is True
        assert tx.hv9_label_of(fam) == "high_value"
        assert fam in tx.HV9_FAMILY_ZH
    for fam in tx.HV9_ORDINARY_CLASSES:
        assert tx.hv9_is_high_value(fam) is False
        assert tx.hv9_label_of(fam) in ("ordinary", "noise")
    assert tx.hv9_label_of("ordinary_noise") == "noise"
    assert tx.hv9_is_high_value(None) is False and tx.hv9_is_high_value("gsm") is False


def test_rules_spec_bands_and_feasible():
    """fc/fs 规格规则：频段容差、fs 下限、可行候选集与 check 原因。"""
    assert hv9_rules.fc_ok("link16", 1.1e9) is True
    assert hv9_rules.fc_ok("link16", 1.6e8) is False
    assert hv9_rules.fc_ok("link16", None) is True  # fc 未知不做否定判断
    assert hv9_rules.fs_ok("link16", 10e6) is True and hv9_rules.fs_ok("link16", 9.9e6) is True
    assert hv9_rules.fs_ok("link16", 2e6) is False
    assert hv9_rules.fs_ok("link16", None) is True

    def hv_only(feas: list[str]) -> set[str]:
        return set(feas) - set(tx.HV9_ORDINARY_CLASSES)  # 噪声 / 单音规格为任意频段，恒可行

    assert hv_only(hv9_rules.feasible(1.1e9, 10e6)) == {"link16"}
    feas = hv9_rules.feasible(1.6e8, 200e3)
    assert "entel_fm" in feas and "link16" not in feas
    assert hv_only(hv9_rules.feasible(3.0e9, 100e6)) == {"spy6", "spy1d"}
    # 高带 225–400 MHz / 200 kHz：窄带数字三族（Link4A/11/22）可行，HaveQuick 需 2 MHz
    feas_hi = hv9_rules.feasible(300e6, 200e3)
    assert {"link4a", "link11", "link22"} <= set(feas_hi) and "havequick" not in feas_hi
    assert "havequick" in hv9_rules.feasible(300e6, 2e6) and "link16" not in hv9_rules.feasible(300e6, 2e6)

    ok, bad = hv9_rules.check("link16", 1.1e9, 10e6)
    assert ok is True and bad == []
    ok, bad = hv9_rules.check("link16", 1.6e8, 2e6)
    assert ok is False and any("fc=" in b for b in bad) and any("fs=" in b for b in bad)
    assert "Link 16 战术数据链" == hv9_rules.family_zh("link16")
    assert "960" in hv9_rules.band_text("link16")


def test_features_hv9_dim_and_finite():
    """88 维特征（含 6 维调制特征）：长度、命名、有限性；噪声与跳频信号可区分。"""
    assert len(hv9_feat.FEATURE_NAMES) == 88
    assert len(hv9_feat.MOD_KEYS) == 6 and set(hv9_feat.MOD_KEYS) <= set(hv9_feat.FEATURE_NAMES)
    for name, x, fs, fc in (
        ("noise", _noise(), 10e6, 1.1e9),
        ("hop", _hop(), 10e6, 1.1e9),
        ("no_fc", _noise(fs=200e3), 200e3, None),
    ):
        out = hv9_feat.extract_hv9(x, fs, fc)
        f = out["feats"]
        assert set(hv9_feat.FEATURE_NAMES) <= set(f), name
        v = hv9_feat.vector(f)
        assert v.shape == (88,) and np.all(np.isfinite(v)), name
        assert 0.0 <= f["flatness"] <= 1.0 + 1e-9, name
        assert f["b95_hz"] >= 0.0 and f["bw_band_hz"] >= 0.0, name
    f_no = hv9_feat.extract_hv9(_noise(), 10e6, 1.1e9)["feats"]
    f_hop = hv9_feat.extract_hv9(_hop(), 10e6, 1.1e9)["feats"]
    # 跳频：谱更集中（flatness 更低）、超额 SNR 更高、包络更平稳；噪声平坦、包络起伏大
    assert f_hop["flatness"] < f_no["flatness"] - 0.3
    assert f_hop["psd_excess_w_snr_db"] > f_no["psd_excess_w_snr_db"] + 10.0
    assert f_hop["env_cv"] < f_no["env_cv"] - 0.3
    # with_comb=False 时梳状特征归零
    f0 = hv9_feat.extract_hv9(_hop(), 10e6, 1.1e9, with_comb=False)["feats"]
    assert f0["comb_sig1"] == 0.0 and f0["comb_sig"] == 0.0


def test_hv9_metrics_summary_and_md():
    """验收指标口径：Pd@0/-5、Pd@-10/-15、普通误收、型号正确率、无法判定；PASS/FAIL 判定。"""
    rows: list[dict] = []
    for fam in tx.HV9_HV_CLASSES:
        rows.append({"file": f"{fam}/high_value/0000.mat", "truth": fam, "snr_db": 0.0,
                     "is_high_value": True, "family": fam, "pred_class": fam,
                     "reason": f"high_value_{fam}", "confidence": 0.99})
        rows.append({"file": f"{fam}/high_value/0001.mat", "truth": fam, "snr_db": -15.0,
                     "is_high_value": False, "family": None, "pred_class": "ordinary_noise",
                     "reason": "unknown_signal", "confidence": 0.31})
    # 普通类：1 条误收 + 2 条正确不判高价值
    rows.append({"file": "ordinary_fm/ordinary/0000.mat", "truth": "ordinary_fm", "snr_db": 0.0,
                 "is_high_value": True, "family": "link4a", "pred_class": "link4a",
                 "reason": "high_value_link4a", "confidence": 0.7})
    rows.append({"file": "ordinary_fm/ordinary/0001.mat", "truth": "ordinary_fm", "snr_db": 0.0,
                 "is_high_value": False, "family": None, "pred_class": "ordinary_fm",
                 "reason": "ordinary_ordinary_fm", "confidence": 0.9})
    rows.append({"file": "ordinary_noise/noise/0000.mat", "truth": "ordinary_noise", "snr_db": 0.0,
                 "is_high_value": False, "family": None, "pred_class": "ordinary_noise",
                 "reason": "no_signal", "confidence": 0.99})

    s = hv9_metrics.summarize(rows)
    m = s["measured"]
    assert m["pd_0_5db"] == 1.0 and m["pd_10_15db"] == 0.0
    assert m["false_accept"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["type_acc"] == 1.0 and m["undetermined"] == 0.0
    assert s["n_hv"] == 18 and s["n_hit"] == 9 and s["n_type_ok"] == 9
    assert s["n_false_accept"] == 1 and s["n_ordinary"] == 3
    # 目标：0/-5 ≥95%（通过）、-10/-15 ≥80%（不通过）、误收 ≤1%（不通过）→ 总 FAIL
    assert s["checks"]["pd_0_5db"]["pass"] is True
    assert s["checks"]["pd_10_15db"]["pass"] is False
    assert s["checks"]["false_accept"]["pass"] is False
    assert s["total_pass"] is False
    assert s["per_family"]["link16"]["n"] == 2 and s["per_family"]["link16"]["hit"] == 1
    assert s["ordinary_by_family"]["ordinary_fm"]["false_accept"] == 1
    md = hv9_metrics.format_md(s, title="单元测试")
    assert "FAIL" in md and "Link 16 战术数据链" in md and "按 SNR" in md


@pytest.mark.skipif(not HAS_HV9_ARTIFACTS, reason="缺少 hv9 训练产物（可用 train_hv9 重建）")
def test_analyze_hv9_structure_and_noise():
    """有产物时：analyzer 输出结构、prof=hv9、噪声→无信号 / 低分不出高价值。"""
    from newsig import pipeline

    res = hv9_an.analyze_hv9(_noise(fs=200e3, seed=7), 200e3, 160e6)
    for k in ("is_high_value", "family", "pred_class", "confidence", "reason", "probs",
              "prediction_set", "feasible", "consistency_ok", "evidence", "meta"):
        assert k in res, k
    assert res["meta"]["profile"] == "hv9"
    assert res["is_high_value"] is False
    assert res["confidence"] <= 1.0 and abs(sum(res["probs"].values()) - 1.0) < 0.02
    assert "b95_khz" in res["evidence"] and "hop_rate_hz" in res["evidence"]

    # pipeline 分发：profile="hv9" → hv9 analyzer；默认（civil）→ 旧口径
    out = pipeline.analyze(_noise(fs=200e3, seed=8), 200e3, 160e6, profile="hv9")
    assert out["meta"]["profile"] == "hv9"
    civil = pipeline.analyze(_noise(fs=200e3, seed=8), 200e3, 160e6)
    assert civil["meta"].get("profile", "civil") in (None, "civil")


@pytest.mark.skipif(not HAS_HV9_ARTIFACTS, reason="缺少 hv9 训练产物（可用 train_hv9 重建）")
def test_serve_hv9_profile_rows(tmp_path):
    """本机服务 profile=hv9：行结构带 prof=hv9 与 hv9 证据字段；默认仍为 civil。"""
    from newsig import serve

    rng = np.random.default_rng(5)
    iq = (rng.standard_normal(40_000) + 1j * rng.standard_normal(40_000)).astype(np.complex64) * 0.01
    p = tmp_path / "ordinary_noise" / "noise" / "0000.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, iq=iq, fs_hz=np.array([200e3]), fc_hz=np.array([160e6]))
    out = serve.analyze_paths([str(tmp_path)], mode="single", max_files=3, profile="hv9")
    assert out["errors"] == [] and len(out["rows"]) == 1
    row = out["rows"][0]
    assert row["prof"] == "hv9" and row["t"] == "ordinary_noise" and row["tl"] == "noise"
    for k in ("bw", "flat", "hop", "hnc", "pn", "pw", "pok", "pex", "cbad", "pset"):
        assert k in row, k
    assert isinstance(row["hv"], bool) and isinstance(row["conf"], float)
    civil = serve.analyze_paths([str(tmp_path)], mode="single", max_files=3)
    assert civil["rows"][0]["prof"] == "civil"


def test_rules_type_prior_for_high_band_pair():
    """高带 Link4A/Link22 同波形：两类同时可行时按先验归并为 Link4A；仅一类可行时保持。"""
    feas_hi = hv9_rules.feasible(300e6, 200e3)
    assert {"link4a", "link22"} <= set(feas_hi)
    fam, note = hv9_rules.resolve_type("link22", feas_hi)
    assert fam == "link4a" and note and "同波形" in note
    assert hv9_rules.resolve_type("link4a", feas_hi) == ("link4a", None)
    # 低带 Link22 可行但 Link4A 不可行 → 不归并
    feas_lo = hv9_rules.feasible(18e6, 200e3)
    assert "link22" in feas_lo and "link4a" not in feas_lo
    assert hv9_rules.resolve_type("link22", feas_lo) == ("link22", None)
    # 非族对类型不受影响
    assert hv9_rules.resolve_type("link16", hv9_rules.feasible(1.1e9, 10e6)) == ("link16", None)
    # 可分辨口径：高带 Link22 真值不可分辨；低带与 Link4A 真值可分辨；fc 未知不判不可分辨
    assert hv9_rules.is_confusable_truth("link22", 300e6) is True
    assert hv9_rules.is_confusable_truth("link22", 18e6) is False
    assert hv9_rules.is_confusable_truth("link4a", 300e6) is False
    assert hv9_rules.is_confusable_truth("link22", None) is False


class _FakeModel:
    classes = list(tx.HV9_ALL_CLASSES)


def test_policy_aggregate_hv_accept_and_prior():
    """判定：P(hv|可行) ≥ t_hv 且 ≥ P(ordinary) 才判高价值；高带族对经先验归并；普通/噪声/未知分支。"""
    an = hv9_an.HV9Analyzer(_FakeModel(), hv9_an.HV9Policy(t_hv=0.60))

    def raw(**kw):
        d = {c: 0.0 for c in tx.HV9_ALL_CLASSES}
        d.update(kw)
        return d

    # 高带：link22 0.38 + link4a 0.34 → P(hv)=0.72 ⇒ 高价值，先验归并 Link4A；置信度=P(hv)
    dec = an.decide(raw(link22=0.38, link4a=0.34, ordinary_noise=0.28), fc_hz=300e6, fs_hz=200e3)
    assert dec["is_high_value"] is True and dec["family"] == "link4a"
    assert dec["reason"] == "high_value_link4a"
    assert dec["confidence"] == pytest.approx(0.72, abs=1e-4)
    assert dec["p_hv"] == pytest.approx(0.72, abs=1e-4)
    assert dec["argmax_class"] == "link22"
    assert dec["type_prior_note"] and "link22→link4a" in dec["type_prior_note"]
    # 低带：Link4A 不可行 → 不归并，型号 link22
    dec_lo = an.decide(raw(link22=0.72, ordinary_noise=0.28), fc_hz=18e6, fs_hz=200e3)
    assert dec_lo["is_high_value"] is True and dec_lo["family"] == "link22"
    assert dec_lo["type_prior_note"] is None
    # 普通类：entel 0.15 vs ordinary_tone 0.80 → 拒绝为普通
    dec_ord = an.decide(raw(ordinary_tone=0.80, entel_fm=0.15, ordinary_noise=0.05), fc_hz=160e6, fs_hz=200e3)
    assert dec_ord["is_high_value"] is False and dec_ord["pred_class"] == "ordinary_tone"
    assert dec_ord["reason"] == "ordinary_ordinary_tone" and dec_ord["confidence"] == pytest.approx(0.8, abs=1e-4)
    # 噪声：ordinary_noise 0.95 → no_signal
    dec_no = an.decide(raw(ordinary_noise=0.95, entel_fm=0.05), fc_hz=160e6, fs_hz=200e3)
    assert dec_no["reason"] == "no_signal" and dec_no["verdict"] == "no_signal"
    assert dec_no["confidence"] == pytest.approx(0.95, abs=1e-4)
    # 证据不足：P(hv)=0.45 < t_hv，普通类最高 0.30 < t_low → unknown_signal
    dec_u = an.decide(raw(link16=0.45, ordinary_tone=0.30, ordinary_noise=0.25), fc_hz=1.1e9, fs_hz=10e6)
    assert dec_u["is_high_value"] is False and dec_u["reason"] == "unknown_signal"
    assert dec_u["family"] is None and dec_u["pred_class"] == "link16"
    assert dec_u["confidence"] == pytest.approx(0.55, abs=1e-4)


def test_metrics_confusable_identifiable():
    """可分辨型号正确率：剔除高带同波形 Link22 样本后单独统计；原始 type_acc 口径不变。"""
    rows = [
        {"file": "link22/high_value/0000.mat", "truth": "link22", "snr_db": 0.0, "fc_hz": 300e6,
         "is_high_value": True, "family": "link4a", "pred_class": "link4a",
         "reason": "high_value_link4a", "confidence": 0.9},
        {"file": "link22/high_value/0001.mat", "truth": "link22", "snr_db": 0.0, "fc_hz": 18e6,
         "is_high_value": True, "family": "link22", "pred_class": "link22",
         "reason": "high_value_link22", "confidence": 0.9},
        {"file": "link4a/high_value/0000.mat", "truth": "link4a", "snr_db": 0.0, "fc_hz": 300e6,
         "is_high_value": True, "family": "link4a", "pred_class": "link4a",
         "reason": "high_value_link4a", "confidence": 0.9},
    ]
    s = hv9_metrics.summarize(rows)
    assert s["measured"]["type_acc"] == pytest.approx(2 / 3, abs=1e-4)
    ident = s["type_acc_identifiable"]
    assert ident["value"] == 1.0 and ident["n_hit"] == 2 and ident["n_correct"] == 2
    assert ident["n_confusable"] == 1
    assert s["per_family"]["link22"]["n_confusable"] == 1
    assert s["per_family"]["link22"]["type_acc_identifiable"] == 1.0
    assert s["per_family"]["link4a"]["type_acc_identifiable"] == 1.0
    md = hv9_metrics.format_md(s, title="单元测试")
    assert "可分辨型号正确率" in md


def test_protocol_mod_features_separate_fsk_qpsk():
    """协议调制特征：2FSK（Link4A 仿真）恒包络、QPSK（Link22 仿真）四相恒模 → mod_c4 强分离。"""
    from newsig.data import gen_hv9

    rng = np.random.default_rng(3)
    n, fs, baud = 40_000, 200e3, 2400
    x_f = gen_hv9._fsk(n, fs, rng, baud, 1.0)
    x_q = gen_hv9._qpsk(n, fs, rng, baud)
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.1
    f_fsk = hv9_feat.extract_hv9(x_f + noise, fs, 300e6)["feats"]
    f_qpsk = hv9_feat.extract_hv9(x_q + noise, fs, 300e6)["feats"]
    # FSK：4 阶累积量近 0；QPSK：mod_c4 ≈ 1
    assert f_fsk["mod_c4"] < 0.2 and f_qpsk["mod_c4"] > 0.7
    # FSK 双峰间隔 ≈ 2*baud=4800 Hz 量级；QPSK 单峰（主峰旁瓣间隔 ~ 1/T 的 bin 级）
    assert f_fsk["mod_peak_sep_hz"] > 1500.0 and f_qpsk["mod_peak_sep_hz"] < 600.0
    # 协议仿真生成器：link4a→2FSK、link22→QPSK 时调制特征分离；默认（非协议）两族同波形
    sig_f = gen_hv9._signal("link4a", n, fs, {"symbol_rate_bd": 2400.0}, rng, protocol_mod=True)
    sig_q = gen_hv9._signal("link22", n, fs, {"symbol_rate_bd": 2400.0}, rng, protocol_mod=True)
    f1 = hv9_feat.extract_hv9(sig_f + noise, fs, 300e6)["feats"]
    f2 = hv9_feat.extract_hv9(sig_q + noise, fs, 300e6)["feats"]
    assert f1["mod_c4"] < 0.2 and f2["mod_c4"] > 0.7


class _SkewModel:
    """固定概率的假模型：用于判定/温度缩放单测。"""

    classes = list(tx.HV9_ALL_CLASSES)

    def prob_dict(self, x) -> dict:
        d = {c: 0.0 for c in tx.HV9_ALL_CLASSES}
        d.update(link22=0.8, link4a=0.1, ordinary_noise=0.1)
        return d

    def proba(self, X):
        return np.array([[0.0] * len(tx.HV9_ALL_CLASSES)])


def test_policy_protocol_and_temperature():
    """协议口径：type_prior 关闭（link22 不再归并 link4a）；温度缩放 T=2 时概率更平滑。"""
    feats = hv9_feat.extract_hv9(_noise(fs=200e3), 200e3, 300e6)["feats"]
    # 标准口径（type_prior=True）：高带两族同时可行 → 归并 link4a
    an_std = hv9_an.HV9Analyzer(_SkewModel(), hv9_an.HV9Policy(t_hv=0.5))
    dec_std = an_std.decide(an_std.raw_probs(feats), fc_hz=300e6, fs_hz=200e3)
    assert dec_std["is_high_value"] is True and dec_std["family"] == "link4a"
    assert dec_std["type_prior_note"] and "link22→link4a" in dec_std["type_prior_note"]
    # 协议口径：不归并 → 保持 link22；温度 T=2 → 概率取平方根后归一（0.8→≈0.586）
    pol_p = hv9_an.HV9Policy(t_hv=0.5, type_prior=False, protocol=True, temperature=2.0)
    an_p = hv9_an.HV9Analyzer(_SkewModel(), pol_p)
    raw_p = an_p.raw_probs(feats)
    assert raw_p["link22"] == pytest.approx(0.5857, abs=0.01)
    dec_p = an_p.decide(raw_p, fc_hz=300e6, fs_hz=200e3)
    assert dec_p["is_high_value"] is True and dec_p["family"] == "link22"
    assert dec_p["reason"] == "high_value_link22" and dec_p["type_prior_note"] is None
    # analyze 输出 meta 标记 hv9_proto / protocol / temperature
    out = hv9_an.analyze_hv9(_noise(fs=200e3), 200e3, 300e6, model=_SkewModel(), policy=pol_p)
    assert out["meta"]["profile"] == "hv9_proto" and out["meta"]["protocol"] is True
    assert out["meta"]["temperature"] == pytest.approx(2.0)
    assert out["is_high_value"] is True and out["family"] == "link22"


@pytest.mark.skipif(not HAS_HV9_PROTO_ARTIFACTS, reason="缺少协议仿真产物（train_hv9 --protocol）")
def test_serve_hv9_proto_profile(tmp_path):
    """本机服务 profile=hv9_proto：行 prof=hv9_proto，分析契约同 hv9；非法 profile 回退 civil。"""
    from newsig import serve

    rng = np.random.default_rng(5)
    iq = (rng.standard_normal(40_000) + 1j * rng.standard_normal(40_000)).astype(np.complex64) * 0.01
    p = tmp_path / "ordinary_noise" / "noise" / "0000.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, iq=iq, fs_hz=np.array([200e3]), fc_hz=np.array([300e6]))
    out = serve.analyze_paths([str(tmp_path)], mode="single", max_files=3, profile="hv9_proto")
    assert out["errors"] == [] and len(out["rows"]) == 1
    row = out["rows"][0]
    assert row["prof"] == "hv9_proto" and row["tl"] == "noise"
    assert serve._norm_profile("hv9_proto") == "hv9_proto"
    assert serve._norm_profile("bogus") == "civil"
