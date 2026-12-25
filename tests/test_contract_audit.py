from newsig.eval.contract_audit import audit, render, BUSINESSES
from newsig.taxonomy import HV9_HV_CLASSES


def sample(i, **changes):
    row = dict(truth=HV9_HV_CLASSES[i % 9] if i % 2 else "ordinary_fm",
               business_type=BUSINESSES[i % 5], snr_db=5, file=str(i),
               is_high_value=bool(i % 2))
    return {**row, **changes}


def test_contract_reference_and_role():
    rows = [sample(i) for i in range(100)]
    for i in range(4):
        rows[i]["reason"] = "evidence_insufficient"
    result = audit(rows, "test")
    assert result["reference_accuracy"] == .96
    assert result["reference_meets_96"] is True
    assert result["contract_pass"] is None
    assert result["counts"]["review_negative"] == 2
    assert audit(rows, "development")["reference_meets_96"] is None
    assert audit(rows, "test", mismatch=True)["reference_meets_96"] is None
    rows[4]["decision_present"] = False
    assert audit(rows, "test")["reference_meets_96"] is False


def test_unusable_records():
    rows = [sample(1), sample(1), sample(2, snr_db=4.999), sample(3, snr_db=None),
            sample(4, truth="unknown"), sample(5, label="ordinary")]
    r = audit(rows, "test")
    assert r["counts"]["duplicate"] == 1
    assert r["counts"]["invalid_truth"] == 2
    assert r["n"] == 1 and r["reference_accuracy"] is None
    assert "不可评估" in "\n".join(render(r))


def test_external_audit(tmp_path):
    import numpy as np
    from newsig.scripts.eval_hv9_external import run
    np.savez(tmp_path / "a.npz", iq=np.ones(100), fs_hz=1e6)
    path = tmp_path / "labels.csv"
    path.write_text("path,family,snr_db,businessType\na.npz,ordinary_fm,5,侦查\n", encoding="utf8")
    result = run(path, tmp_path / "output", role="test",
                 analyze_fn=lambda *a, **kw: dict(is_high_value=False, reason="ordinary_fm",
                                                   meta=dict(profile="hv9")))
    assert "侦察" not in result["contract_audit"]["missing_business"]
    assert "证据不足" in (tmp_path / "output.md").read_text(encoding="utf8")
