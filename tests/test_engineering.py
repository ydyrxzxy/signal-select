"""工程化测试：版本一致性、IO、多信号入口、CLI。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_version_matches_pyproject():
    import newsig

    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    line = next(l for l in text.splitlines() if l.strip().startswith("version"))
    assert newsig.__version__ in line


def test_io_load_iq_npz_roundtrip(tmp_path):
    from newsig.io import load_iq

    d = tmp_path / "x.npz"
    iq = (np.arange(64) + 1j).astype(np.complex64)
    np.savez(d, iq=iq, fs_hz=np.array([1e6]), fc_hz=np.array([1.6e8]))
    got, fs, fc = load_iq(d)
    assert len(got) == 64 and np.allclose(got, iq.astype(np.complex128))
    assert fs == 1e6 and fc == 1.6e8


def test_analyze_multi_energy_fallback():
    from newsig.data import synth
    from newsig.pipeline import analyze_multi

    rng = np.random.default_rng(5)
    rec = synth.make_record("tone", 0.0, rng)
    res = analyze_multi(rec["iq"], rec["fs_hz"], rec["fc_hz"], detector=False)
    assert len(res) >= 1
    for r in res:
        for k in ("t0", "t1", "is_high_value", "family", "confidence", "reason", "verdict"):
            assert k in r


def test_cli_multi_and_version(tmp_path, capsys):
    from newsig import cli

    rng = np.random.default_rng(6)
    fs = 500e3
    n = int(0.02 * fs)
    iq = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    p = tmp_path / "a.npz"
    np.savez(p, iq=iq, fs_hz=np.array([fs]), fc_hz=np.array([1.6e8]))
    rc = cli.main(["multi", str(p), "--no-detector"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert isinstance(out, list) and out and "verdict" in out[0]
    rc2 = cli.main(["version"])
    assert rc2 == 0
    v = json.loads(capsys.readouterr().out)
    assert v["version"]


def test_analyze_dwells_multi_look():
    from newsig.data import synth
    from newsig.pipeline import analyze_dwells

    rng = np.random.default_rng(7)
    rec = synth.make_record("starlink", -5.0, rng)
    r = analyze_dwells([rec["iq"], rec["iq"]], rec["fs_hz"], rec["fc_hz"])
    assert r["meta"]["n_looks"] == 2
    for k in ("is_high_value", "family", "confidence", "reason", "evidence"):
        assert k in r


def test_io_load_iq_fs_alias(tmp_path):
    from newsig.io import load_iq

    d = tmp_path / "y.npz"
    iq = np.ones(32, dtype=np.complex64)
    np.savez(d, iq=iq, fs=np.array([2.4e8]))
    got, fs, fc = load_iq(d)
    assert len(got) == 32 and fs == 2.4e8 and fc is None
