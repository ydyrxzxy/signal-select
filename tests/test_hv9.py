"""9 族高价值口径（hv9）测试：分类体系、规格规则、82 维特征、指标、analyzer 与旧口径并存。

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
    """82 维特征：长度、命名、有限性；噪声与跳频信号可区分（b95/时频/包络等）。"""
    assert len(hv9_feat.FEATURE_NAMES) == 82
    for name, x, fs, fc in (
        ("noise", _noise(), 10e6, 1.1e9),
        ("hop", _hop(), 10e6, 1.1e9),
        ("no_fc", _noise(fs=200e3), 200e3, None),
    ):
        out = hv9_feat.extract_hv9(x, fs, fc)
        f = out["feats"]
        assert set(hv9_feat.FEATURE_NAMES) <= set(f), name
        v = hv9_feat.vector(f)
        assert v.shape == (82,) and np.all(np.isfinite(v)), name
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
