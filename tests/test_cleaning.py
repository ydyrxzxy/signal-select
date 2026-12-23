import numpy as np
import pytest

from newsig.hv9.clean import BUNDLE, CleanAnalyzer, load_clean, short_score, guard_short
from newsig.hv9.metrics import format_md, summarize
from newsig.pipeline import analyze
from newsig.scripts.train_cleaning import measure


def test_absent_negative_class_cannot_pass():
    rows = [dict(truth="starlink", family="starlink", is_high_value=True,
                 snr_db=s, quality_flags=["short", "no_fc"]) for s in [None, 0, -10]]
    result = summarize(rows)
    assert not result["checks"]["false_accept"]["pass"]
    assert "N/A" in format_md(result)
    assert result["n_short"] == result["n_no_fc"] == 3


def test_review_counts_as_miss():
    rows = [dict(truth="entel_fm", candidate=None, candidate_reason="evidence_insufficient")]
    r = measure(rows, "candidate")
    assert r["positive"] == r["review"] == 1
    assert r["hit"] == r["correct"] == 0


def test_short_guard_is_scale_invariant():
    rng = np.random.default_rng(8)
    x = rng.normal(size=320000) + 1j*rng.normal(size=320000)
    assert short_score(x) == pytest.approx(short_score(x * .01))
    assert short_score(x) < 1
    assert short_score(x + np.roll(x, 1)) > 1
    result = dict(is_high_value=True, family="starlink")
    guard_short(result, short_score(x))
    assert result["family"] is None and not result["is_high_value"]
    assert result["reason"] == "evidence_insufficient"


@pytest.mark.parametrize("iq,fs", [([], 2e5), ([np.nan], 2e5), ([1], 0), ([1], np.inf)])
def test_invalid_input(iq, fs):
    with pytest.raises(ValueError):
        CleanAnalyzer.analyze(None, iq, fs)


@pytest.mark.skipif(not BUNDLE.exists(), reason="requires trained model")
def test_clean_routes():
    from threadpoolctl import threadpool_limits
    rng = np.random.default_rng(42)
    x = rng.normal(size=4000) + 1j*rng.normal(size=4000)
    with threadpool_limits(limits=1):
        for fc, route in [(None, "waveform"), (np.nan, "waveform"), (155e6, "full")]:
            out = analyze(x, 2e5, fc, profile="hv9_clean")
            assert out["route"] == route
            assert out["meta"]["profile"] == "hv9_clean"
            assert ("no_fc" in out["quality_flags"]) == (route == "waveform")
            assert out["signals"][0]["is_high_value"] == out["is_high_value"]
        assert load_clean().policy.type_prior
        assert not load_clean().wave.policy.type_prior
