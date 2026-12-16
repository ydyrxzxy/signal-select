"""真实数据复评与重标工具链测试（v0.4.0）：SigMF 读取、外部评测、无标签评测、重标纯函数与护栏。

不依赖本机数据与已训练 artifact：所有用例用临时目录自造 SigMF / npz 录制。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from newsig.hv9 import sigmf
from newsig.scripts import calibrate_hv9, eval_hv9_external, eval_real


# --------------------------------------------------------------------------- #
# 构造临时录制的小工具
# --------------------------------------------------------------------------- #
def _write_sigmf(
    root: Path,
    name: str,
    iq: np.ndarray,
    *,
    fs_hz: float = 200_000.0,
    fc_hz: float | None = 100e6,
    datatype: str = "cf32_le",
    freq_in: str = "captures",
) -> Path:
    """写一对 ``<name>.sigmf-meta`` / ``<name>.sigmf-data``，返回 meta 路径。"""
    meta_path = root / f"{name}.sigmf-meta"
    data_path = root / f"{name}.sigmf-data"
    meta: dict = {
        "global": {
            "core:datatype": datatype,
            "core:sample_rate": fs_hz,
            "core:version": "1.0.0",
        },
        "captures": [],
    }
    if datatype == "ci16_le":
        scaled = np.clip(np.round(iq.real * 32768.0), -32768, 32767).astype("<i2")
        scaled_i = scaled
        imag = np.clip(np.round(iq.imag * 32768.0), -32768, 32767).astype("<i2")
        inter = np.empty(2 * len(iq), dtype="<i2")
        inter[0::2] = scaled_i
        inter[1::2] = imag
        inter.tofile(data_path)
    else:
        iq.astype("<c8").tofile(data_path)
    if fc_hz is not None and freq_in == "captures":
        meta["captures"] = [{"core:frequency": fc_hz, "core:sample_start": 0}]
    elif fc_hz is not None and freq_in == "global":
        meta["global"]["core:frequency"] = fc_hz
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return meta_path


def _tone(n: int = 4000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 200_000.0
    return (0.6 * np.exp(2j * np.pi * 20_000.0 * t) + 0.05 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(
        np.complex128
    )


def _fake_hv(truth_family: str = "entel_fm") -> dict:
    return {
        "is_high_value": True,
        "family": truth_family,
        "pred_class": truth_family,
        "confidence": 0.9,
        "reason": f"high_value_{truth_family}",
        "evidence": {},
        "meta": {"profile": "hv9"},
    }


# --------------------------------------------------------------------------- #
# SigMF 读取
# --------------------------------------------------------------------------- #
def test_sigmf_probe_read_and_load(tmp_path: Path) -> None:
    iq = _tone(1000)
    meta = _write_sigmf(tmp_path, "rec1", iq, fs_hz=200_000.0, fc_hz=101.5e6)

    info = sigmf.probe_sigmf(meta)
    assert info["total_samples"] == 1000
    assert info["sample_rate"] == pytest.approx(200_000.0)
    assert info["frequency"] == pytest.approx(101.5e6)
    assert info["bytes_per_sample"] == 8
    assert info["duration_ms"] == pytest.approx(5.0)

    # 分片读取：offset/count 与原始样本一致
    part, fs, fc, read_info = sigmf.read_sigmf(meta, offset=100, count=50)
    assert len(part) == 50
    assert fs == pytest.approx(200_000.0)
    assert fc == pytest.approx(101.5e6)
    assert read_info["offset"] == 100 and read_info["count"] == 50
    assert part.dtype == np.complex128
    assert np.allclose(part, iq[100:150], atol=1e-5)

    # 超出末尾 → 截断到末尾
    tail, _fs, _fc, tail_info = sigmf.read_sigmf(meta, offset=990, count=50)
    assert len(tail) == 10 and tail_info["count"] == 10

    # find_recordings / load_recording（meta 与 data 两种入口）
    assert sigmf.find_recordings(tmp_path) == [meta]
    loaded, fs2, fc2 = sigmf.load_recording(meta)
    assert len(loaded) == 1000 and fs2 == pytest.approx(200_000.0) and fc2 == pytest.approx(101.5e6)
    loaded2, fs3, fc3 = sigmf.load_recording(tmp_path / "rec1.sigmf-data")
    assert len(loaded2) == 1000 and fs3 == pytest.approx(200_000.0) and fc3 == pytest.approx(101.5e6)


def test_sigmf_ci16_frequency_fallback_and_errors(tmp_path: Path) -> None:
    iq = _tone(600) * 0.5
    meta = _write_sigmf(tmp_path, "ci16", iq, datatype="ci16_le", fc_hz=3.5e9, freq_in="global")
    info = sigmf.probe_sigmf(meta)
    assert info["datatype"] == "ci16_le"
    assert info["frequency"] == pytest.approx(3.5e9)  # captures 缺失 → global.core:frequency
    part, fs, fc, _ = sigmf.read_sigmf(meta, offset=0, count=100)
    assert fs == pytest.approx(200_000.0) and fc == pytest.approx(3.5e9)
    # ci16 量化误差：I/Q 各自 ±0.5/32768，复数误差 ≤ √2·0.5/32768
    assert np.max(np.abs(part - iq[:100])) <= np.sqrt(2.0) * 0.5 / 32768.0 + 1e-9

    # 缺少 frequency → fc=None
    meta_nofc = _write_sigmf(tmp_path, "nofc", _tone(64), fc_hz=None)
    assert sigmf.probe_sigmf(meta_nofc)["frequency"] is None
    assert sigmf.read_sigmf(meta_nofc)[2] is None

    # 不支持的数据类型
    bad = tmp_path / "bad.sigmf-meta"
    bad.write_text(json.dumps({"global": {"core:datatype": "cf64_le", "core:sample_rate": 1000}}), encoding="utf-8")
    (tmp_path / "bad.sigmf-data").write_bytes(b"\x00" * 16)
    with pytest.raises(ValueError):
        sigmf.probe_sigmf(bad)

    # 缺失 meta / offset 越界 / 非法 count
    with pytest.raises(FileNotFoundError):
        sigmf.probe_sigmf(tmp_path / "missing.sigmf-meta")
    with pytest.raises(ValueError):
        sigmf.read_sigmf(meta, offset=10_000)
    with pytest.raises(ValueError):
        sigmf.read_sigmf(meta, count=0)


def test_load_recording_npz_and_npy(tmp_path: Path) -> None:
    iq = _tone(300)
    npz = tmp_path / "rec.npz"
    np.savez(npz, iq=iq, fs_hz=200_000.0, fc_hz=12e6)
    loaded, fs, fc = sigmf.load_recording(npz)
    assert len(loaded) == 300 and np.allclose(loaded, iq)
    assert fs == pytest.approx(200_000.0) and fc == pytest.approx(12e6)

    part, _, _ = sigmf.load_recording(npz, offset=5, count=10)
    assert len(part) == 10 and np.allclose(part, iq[5:15])

    # .npy 不带 fs/fc → (None, None)，上层据此判错（eval_hv9_external 要求 fs）
    npy = tmp_path / "rec.npy"
    np.save(npy, iq)
    loaded_n, fs_n, fc_n = sigmf.load_recording(npy)
    assert len(loaded_n) == 300 and fs_n is None and fc_n is None

    with pytest.raises(ValueError):
        sigmf.load_recording(tmp_path / "x.txt")


# --------------------------------------------------------------------------- #
# 带标签外部评测（eval_hv9_external）
# --------------------------------------------------------------------------- #
def test_eval_hv9_external_csv_run_and_role_warning(tmp_path: Path) -> None:
    iq = _tone(256)
    np.savez(tmp_path / "a.npz", iq=iq, fs_hz=200_000.0, fc_hz=100e6)
    np.savez(tmp_path / "b.npz", iq=iq, fs_hz=200_000.0)  # 不带 fc：记录 fc_hz 为空时回退到文件（此处为 None）
    csv_path = tmp_path / "val.csv"
    csv_path.write_text(
        "path,family,label,snr_db,fc_hz\n"
        "a.npz,entel_fm,high_value,0,100000000\n"
        "b.npz,ordinary_noise,noise,-15,\n",
        encoding="utf-8",
    )
    calls: list[tuple] = []

    def fake_analyze(iq_in, fs, fc, *, profile="hv9"):
        calls.append((fs, fc, profile))
        if len(calls) == 1:
            return _fake_hv("entel_fm")
        return {"is_high_value": False, "family": None, "pred_class": "ordinary_noise", "confidence": 0.99,
                "reason": "no_signal", "evidence": {}, "meta": {"profile": profile}}

    res = eval_hv9_external.run(
        csv_path, tmp_path / "ext_out", profile="hv9", role="development", analyze_fn=fake_analyze
    )
    assert res["n_evaluated"] == 2
    assert calls[0] == (200_000.0, 100e6, "hv9")
    assert calls[1][1] is None  # 第二条记录未给 fc → fc=None
    assert res["summary"]["checks"]["false_accept"]["pass"] is True
    assert res["summary"]["checks"]["pd_0_5db"]["pass"] is True
    assert res["role"] == "development" and res["role_warning"]
    assert set(res["ci95"]) >= {"pd_0_5db", "false_accept", "type_acc", "undetermined"}
    assert Path(res["json_path"]).is_file() and Path(res["md_path"]).is_file()
    md = Path(res["md_path"]).read_text(encoding="utf-8")
    assert "开发集" in md and "只评不调" in md

    with pytest.raises(ValueError):
        eval_hv9_external.run(csv_path, tmp_path / "x", profile="bogus", analyze_fn=fake_analyze)


def test_eval_hv9_external_dataset_json_and_validation_errors(tmp_path: Path) -> None:
    iq = _tone(128)
    rec_dir = tmp_path / "ds"
    rec_dir.mkdir()
    np.savez(rec_dir / "r1.npz", iq=iq, fs_hz=200_000.0, fc_hz=100e6)
    (rec_dir / "dataset.json").write_text(
        json.dumps(
            {
                "schema": "memsad-dataset-v1",
                "records": [
                    {"file": "r1.npz", "family": "starlink", "label": "high_value", "snr_db": -10, "fc_hz": 100e6},
                ],
            }
        ),
        encoding="utf-8",
    )
    recs = eval_hv9_external.collect(rec_dir)
    assert len(recs) == 1
    assert recs[0]["truth"] == "starlink" and recs[0]["label"] == "high_value"
    assert Path(recs[0]["file"]) == rec_dir / "r1.npz"

    # 缺 dataset.json 的目录 → ValueError；空 CSV → ValueError
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        eval_hv9_external.collect(empty)
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("path,family\n", encoding="utf-8")
    with pytest.raises(ValueError):
        eval_hv9_external.collect(bad_csv)

    # 记录跑不了（.npy 无 fs）→ ValueError
    npy_dir = tmp_path / "npy_ds"
    npy_dir.mkdir()
    np.save(npy_dir / "r.npy", iq)
    (npy_dir / "dataset.json").write_text(
        json.dumps({"schema": "memsad-dataset-v1", "records": [{"file": "r.npy", "family": "starlink"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        eval_hv9_external.evaluate(eval_hv9_external.collect(npy_dir), analyze_fn=lambda *a, **k: _fake_hv())


# --------------------------------------------------------------------------- #
# 无标签真实录制评测（eval_real）
# --------------------------------------------------------------------------- #
def test_eval_real_slices_and_acceptance(tmp_path: Path) -> None:
    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    _write_sigmf(rec_dir, "r1", _tone(4000), fs_hz=200_000.0, fc_hz=100e6)  # 20 ms → 1 片
    _write_sigmf(rec_dir, "r2", _tone(2000), fs_hz=200_000.0, fc_hz=100e6)  # 10 ms → 短切片 1 片

    no_hv = lambda iq, fs, fc, *, profile="hv9": {  # noqa: E731
        "is_high_value": False,
        "family": None,
        "pred_class": "ordinary_noise",
        "confidence": 0.99,
        "reason": "no_signal",
        "evidence": {},
        "meta": {"profile": profile},
    }
    res = eval_real.run(rec_dir, tmp_path / "real_ok", profile="hv9", slice_ms=20.0, analyze_fn=no_hv)
    assert res["n_slices"] == 2
    assert res["n_high_value"] == 0
    assert res["fa_rate"] == pytest.approx(0.0)
    assert res["exceeded"] is False
    assert Path(res["json_path"]).is_file() and Path(res["md_path"]).is_file()
    assert any("短切片" in w for w in res["warnings"])

    # 注入一条高价值判定 → 超线（1/2 = 50% > 1%）
    hv = lambda iq, fs, fc, *, profile="hv9": _fake_hv("starlink")  # noqa: E731
    res2 = eval_real.run(rec_dir, tmp_path / "real_bad", profile="hv9", slice_ms=20.0, analyze_fn=hv)
    assert res2["n_high_value"] == 2
    assert res2["fa_rate"] == pytest.approx(1.0)
    assert res2["exceeded"] is True

    with pytest.raises(ValueError):
        eval_real.run(rec_dir, tmp_path / "x", max_fa_rate=2.0, analyze_fn=no_hv)


# --------------------------------------------------------------------------- #
# 重标（calibrate_hv9）纯函数与护栏
# --------------------------------------------------------------------------- #
def test_calibrate_nll_temperature_pure() -> None:
    # 单样本、正确类概率 0.7 → NLL = -ln(0.7)
    assert calibrate_hv9.nll_of([[0.7, 0.2, 0.1]], [0]) == pytest.approx(-np.log(0.7), abs=1e-9)
    # T=1 与不缩放一致；T 越大 NLL 越接近 ln(C)
    n1 = calibrate_hv9.nll_of([[0.9, 0.1]], [1], 1.0)
    n_big = calibrate_hv9.nll_of([[0.9, 0.1]], [1], 2.0)
    assert n1 == pytest.approx(-np.log(0.1), abs=1e-9)
    assert n_big < n1  # 过度自信的错分样本：升温后 NLL 下降

    # 过自信+错分 → T* > 1（默认网格 0.60~1.60）
    T_star, detail = calibrate_hv9.fit_temperature([[0.99, 0.01], [0.01, 0.99]], [1, 0])
    assert T_star > 1.0
    assert detail["nll_gain"] > 0.0
    assert detail["nll_T1"] == pytest.approx(calibrate_hv9.nll_of([[0.99, 0.01], [0.01, 0.99]], [1, 0], 1.0))
    assert len(detail["grid"]) == len(calibrate_hv9.TEMP_GRID)

    # 完全正确且自信 → NLL 在网格低端（锐化）更小：T* ≤ 1
    T_ok, detail_ok = calibrate_hv9.fit_temperature([[0.99, 0.01], [0.02, 0.98]], [0, 1])
    assert T_ok <= 1.0
    assert detail_ok["nll_gain"] >= 0.0

    # 字典列表输入：省略 y 时取 argmax
    T_d, d_d = calibrate_hv9.fit_temperature([{"a": 0.8, "b": 0.2}, {"a": 0.3, "b": 0.7}], classes=["a", "b"])
    assert d_d["n_samples"] == 2 and T_d > 0


def test_calibrate_role_and_small_sample_guard(tmp_path: Path) -> None:
    iq = _tone(128)
    np.savez(tmp_path / "a.npz", iq=iq, fs_hz=200_000.0, fc_hz=100e6)
    np.savez(tmp_path / "b.npz", iq=iq, fs_hz=200_000.0, fc_hz=100e6)
    csv_path = tmp_path / "small.csv"
    csv_path.write_text(
        "path,family,label,snr_db,fc_hz\n"
        "a.npz,entel_fm,high_value,0,100000000\n"
        "b.npz,ordinary_noise,noise,-15,\n",
        encoding="utf-8",
    )

    # test 集锁定：重标直接拒绝
    with pytest.raises(ValueError, match="test 集锁定"):
        calibrate_hv9.run(csv_path, tmp_path / "recal_t", role="test")

    # 小样本护栏：h5v 与 ordinary 均 < 30，未 --force → 拒绝且不写文件
    rejected = calibrate_hv9.run(csv_path, tmp_path / "recal_small", role="validation")
    assert rejected["status"] == "rejected"
    assert rejected["reason"] == "insufficient_samples"
    assert rejected["guard"]["triggered"] is True
    assert not (tmp_path / "recal_small.json").exists()

    # CLI：--role test → 退出码 2
    assert calibrate_hv9.main(["--src", str(csv_path), "--role", "test"]) == 2
    # CLI：小样本未 --force → 退出码 2
    assert calibrate_hv9.main(["--src", str(csv_path), "--out", str(tmp_path / "cli_small"), "--role", "validation"]) == 2
