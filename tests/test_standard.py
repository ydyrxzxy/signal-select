import json

import numpy as np
import pytest

from newsig.cli import main
from newsig.data.standard import jobs, pair
from newsig.features.hv9 import META_KEYS, vector
from newsig.hv9.standard import load_standard
from newsig.pipeline import analyze
from newsig.serve import _rows_for_iq
from newsig.taxonomy import HV9_ORDINARY_CLASSES


def test_ordinary_evidence_survives_target_band():
    model = load_standard()
    raw = {"ordinary_digital": .92, "link4a": .08}
    result = model.decide(raw, fc_hz=300e6, fs_hz=200e3)
    assert result["verdict"] == "ordinary"
    assert result["p_ord"] == .92
    assert set(HV9_ORDINARY_CLASSES) <= set(result["feasible"])


def test_digital_reassignment_requires_frequency_evidence():
    model = load_standard()
    raw = {"link4a": .8, "link22": .2}
    out = model.decide(raw, fc_hz=920e6, fs_hz=200e3)
    assert out["verdict"] == "ordinary" and out["pred_class"] == "ordinary_digital"
    assert model.decide(raw, fc_hz=300e6, fs_hz=200e3)["is_high_value"]
    assert model.decide(raw, fc_hz=None, fs_hz=200e3)["is_high_value"]
    assert raw == {"link4a": .8, "link22": .2}


def test_paired_iq_online_batch_and_workbench_agree():
    samples = list(pair(next(jobs("validation"))))
    assert samples[0][2:] == samples[1][2:]
    model = load_standard()
    for truth, iq, fs, fc in samples:
        result = analyze(iq, fs, fc, profile="hv9_standard")
        assert result["is_high_value"] == (truth not in HV9_ORDINARY_CLASSES)
        x = vector(result["feats"])[len(META_KEYS):]
        raw = dict(zip(model.classes, model.model.proba(x)[0]))
        batch = model.decide(raw, fc_hz=fc, fs_hz=fs)
        assert result["reason"] == batch["reason"]
        assert result["signals"][0]["reason"] == result["reason"]
        rows, error = _rows_for_iq(iq, fs, fc, "sample", profile="hv9_standard")
        assert error is None and rows[0]["prof"] == "hv9_standard"
        assert rows[0]["reason"] == result["reason"]


def test_standard_cli_and_invalid_inputs(tmp_path, capsys):
    path = tmp_path / "input.npy"
    np.save(path, np.random.default_rng(11).normal(size=5000).astype(complex))
    assert main(["detect", str(path), "--fs", "200000", "--profile", "hv9_standard"]) == 0
    assert json.loads(capsys.readouterr().out)["is_high_value"] is False
    for x in ([], [np.nan], [np.inf]):
        with pytest.raises(ValueError):
            analyze(x, 200e3, profile="hv9_standard")
    with pytest.raises(ValueError):
        analyze([1], 200e3, profile="hv9_standard", policy_path="unrelated.json")
