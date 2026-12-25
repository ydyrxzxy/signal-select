"""第四轮 IQ 数据清洗仿真实验评测与域自适应实验（外部数据，v0.6.0）。

测试不依赖下载的第四轮真实数据：用小型合成 MAT 覆盖数据发现、MAT 读取、指标计算、
特征提取与报告渲染；真实 120 MAT / 3000 块的评测结果见 reports/iq4_external.md 与
reports/iq4_adapt.md。
"""

import numpy as np
import scipy.io as sio

from newsig.scripts import adapt_iq4_external as adapt
from newsig.scripts import eval_iq4_external as iq4


def _write_mat(path, iq, labels, fs=48000.0, snr_db=-16.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(iq.shape[1])
    sio.savemat(str(path), {
        "iq": iq.reshape(-1, 1),
        "fs": np.array([[fs]], dtype=np.float64),
        "blockSamples": np.array([[n]], dtype=np.int32),
        "snrDb": np.array([[snr_db]], dtype=np.float64),
        "labels": np.asarray(labels, dtype=np.float64).reshape(-1, 1),
    })


def test_find_records_filters_iq_layout(tmp_path):
    d = tmp_path / "三项清洗工作台" / "第四轮IQ数据清洗仿真实验" / "输入数据"
    p1 = d / "批次1" / "原始IQ" / "link4a" / "batch-1" / "link4a_sweep_snrm16_00_seed941215000.mat"
    p2 = d / "批次3" / "原始IQ" / "starlink" / "batch-3" / "starlink_sweep_snr0_00_seed123.mat"
    other = d / "批次1" / "其他" / "link4a" / "x.mat"
    iq = np.ones((2, 64), dtype=np.complex128)
    _write_mat(p1, iq, [1, 0])
    _write_mat(p2, iq, [0, 1])
    other.parent.mkdir(parents=True, exist_ok=True)
    other.write_bytes(b"")
    recs = iq4.find_records(d)
    assert [(r["batch"], r["family"], r["seed"]) for r in recs] == [(1, "link4a", 941215000), (3, "starlink", 123)]
    assert [r["family"] for r in iq4.find_records(d, batches=[3])] == ["starlink"]


def test_load_mat_and_eval_rows(tmp_path):
    rng = np.random.default_rng(1)
    iq = (rng.normal(size=(3, 4096)) + 1j * rng.normal(size=(3, 4096))) / np.sqrt(2)
    p = tmp_path / "批次2" / "原始IQ" / "link11" / "batch-2" / "link11_sweep_snrm8_00_seed11.mat"
    _write_mat(p, iq, [1, 0, 1], fs=200000.0, snr_db=-8.0)
    data = iq4._load_mat(str(p))
    assert data["iq"].shape == (3, 4096) and data["fs"] == 200000.0 and data["snr_db"] == -8.0
    assert data["labels"].tolist() == [1, 0, 1] and data["block_len"] == 4096
    job = {"path": str(p), "batch": 2, "family": "link11", "profiles": ["civil"]}
    out = iq4._eval_one_file(job)
    assert out["n_blocks"] == 3 and len(out["rows"]) == 3
    r0 = out["rows"][0]
    for key in ("profile", "hv", "family", "confidence", "reason", "pred_class",
                "batch", "file", "block", "truth_family", "snr_db", "label"):
        assert key in r0
    assert r0["profile"] == "civil" and r0["label"] == 1 and r0["truth_family"] == "link11"
    m = iq4._binary_metrics(out["rows"])
    assert m["n"] == 3 and m["n_signal"] == 2 and m["n_noise"] == 1


def test_binary_and_type_metrics():
    rows = [
        {"label": 1, "hv": True, "family": "link4a", "truth_family": "link4a"},
        {"label": 1, "hv": True, "family": "link4a", "truth_family": "link22"},
        {"label": 1, "hv": False, "family": "", "truth_family": "link16"},
        {"label": 0, "hv": False, "family": "", "truth_family": "link4a"},
        {"label": 0, "hv": True, "family": "link4a", "truth_family": "link4a"},
        {"label": 0, "hv": False, "family": "", "truth_family": "link4a"},
    ]
    m = iq4._binary_metrics(rows)
    assert (m["n"], m["n_signal"], m["n_noise"]) == (6, 3, 3)
    assert (m["true_keep"], m["false_drop"], m["true_drop"], m["false_keep"]) == (2, 1, 2, 1)
    assert m["accuracy"] == round(4 / 6, 5)
    assert m["signal_retention"] == round(2 / 3, 5) and m["noise_rejection"] == round(2 / 3, 5)
    t = iq4._type_metrics(rows)
    assert t["n_kept_signal"] == 2 and t["type_correct"] == 1 and t["type_acc"] == 0.5
    assert t["type_correct_with_prior"] == 2 and t["type_acc_with_prior"] == 1.0
    assert t["link22_to_link4a_merged"] == 1


def test_adapt_features_and_metrics(tmp_path):
    rng = np.random.default_rng(3)
    n = 4096
    t = np.arange(n) / 48000.0
    sig = np.exp(2j * np.pi * 2000.0 * t)
    iq = np.stack([
        sig + 0.02 * (rng.normal(size=n) + 1j * rng.normal(size=n)),
        0.02 * (rng.normal(size=n) + 1j * rng.normal(size=n)),
    ])
    f = adapt.physics_features(iq[0])
    assert set(f) == set(adapt.OWN_NAMES) and all(np.isfinite(v) for v in f.values())
    assert f["logp"] > adapt.physics_features(iq[1])["logp"]
    path = tmp_path / "批次1" / "原始IQ" / "link4a" / "batch-1" / "link4a_sweep_snrm16_00_seed1.mat"
    _write_mat(path, iq, [1, 0], fs=48000.0, snr_db=-16.0)
    out = adapt.file_job((str(path), 1, "link4a"))
    F = out["F"]
    assert F.shape == (2, 120) and np.isfinite(F).all()
    assert out["y"].tolist() == [1, 0] and out["snr"].tolist() == [-16.0, -16.0]
    assert out["batch"] == 1 and out["fam"] == "link4a" and out["n"] == n
    y = np.array([1, 1, 0, 0])
    fam = np.array(["link4a", "link22", "link4a", "link4a"])
    groups = adapt.groups_for(y, fam, np.array([-16.0, -8.0, -16.0, 8.0]), np.array([3, 3, 3, 3]))
    for key in ("all", "batch3", "link4a", "ordinary_noise", "snr-16", "snr-8", "snr8"):
        assert key in groups
    m = adapt.binary_metrics(np.array([True, False, False, True]), y, groups)
    assert m["all"]["acc"] == 0.5 and m["all"]["false_drop"] == 1 and m["all"]["false_keep"] == 1
    assert m["snr-16"]["n"] == 2 and m["ordinary_noise"]["n"] == 2 and m["link4a"]["n"] == 3
    tm = adapt.type_metrics(np.array(["link4a", "link4a", "link4a", "ordinary_noise"]), fam, y)
    assert tm["n"] == 2 and tm["strict"] == 0.5 and tm["prior_merged"] == 1.0
    assert tm["link22_to_link4a"] == 1


def test_adapt_build_md_from_result():
    m_all = {"n": 10, "acc": 0.9, "ret": 0.8, "rej": 1.0, "false_drop": 2, "false_keep": 0}
    m16 = {"n": 4, "acc": 0.5, "ret": 0.3, "rej": 1.0, "false_drop": 2, "false_keep": 0}
    m4a = {"n": 4, "acc": 0.5, "ret": 0.4, "rej": 1.0, "false_drop": 2, "false_keep": 0}
    part = {"metrics": {"all": m_all, "snr-16": m16, "link4a": m4a},
            "type": {"n": 3, "strict": 1.0, "prior_merged": 1.0, "link22_to_link4a": 0}}
    res = {
        "version": "9.9.9", "time": "2026-01-01 00:00:00", "n_files": 1, "n_blocks": 10,
        "n_train": 7, "n_test": 3, "features": {"base": 90, "rel": 120},
        "reference": {
            "official_v2": {"acc": 0.99, "ret": 0.98, "rej": 0.99, "false_drop": 1, "false_keep": 1},
            "official_v1": {"acc": 0.95, "ret": 0.90, "rej": 0.97, "false_drop": 2, "false_keep": 3},
            "zero_shot": {"hv9_clean": {"acc": 0.70, "ret": 0.10, "rej": 1.0},
                          "hv9_standard": {"acc": 0.60, "ret": 0.05, "rej": 1.0}},
        },
        "base": part, "rel": part,
    }
    md = adapt.build_md(res)
    for token in ("域自适应实验", "## 1. 总览", "## 4. 命中型号正确率", "## 7. 复现命令", "9.9.9",
                  "90.00%", "80.00%", "30.00%", "40.00%"):
        assert token in md
