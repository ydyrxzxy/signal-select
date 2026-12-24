import numpy as np
import pytest

from newsig.hv9.fusion import MODEL, load_fusion
from newsig.scripts.field_samples import read_annotations, training_samples
from newsig.pipeline import analyze


def test_verified_fields(tmp_path):
    path = tmp_path / "fields.csv"
    header = "path,recording_id,split,verified,family,purpose,fs_hz,fc_hz,ionosphere_group,troposphere_group\n"
    row = "a.npy,src,train,1,ordinary,通信,200000,,groupA,groupB\n"
    path.write_text(header + row, "utf8")
    np.save(tmp_path / "a.npy", np.random.default_rng(2).normal(size=4000).astype(complex))
    data, labels, weights = training_samples(path, [])
    assert data.shape == (1, 88) and labels == ["ordinary_hard"] and weights.tolist() == [1.]
    for invalid in [row.replace(",1,", ",0,"), row+row.replace("train","test"),
                    row.replace("通信","无标签")]:
        path.write_text(header + invalid, "utf8")
        with pytest.raises(ValueError):
            read_annotations(path)


@pytest.mark.skipif(not MODEL.exists(), reason="Local fusion bundle required")
def test_fusion_online_batch_agree():
    from newsig.features.hv9 import vector
    from threadpoolctl import threadpool_limits
    x = np.random.default_rng(42).normal(size=4000).astype(complex)
    with threadpool_limits(limits=1):
        for fc in (None, 155e6):
            out = analyze(x, 200000, fc, profile="hv9_fusion")
            _, dec = next(load_fusion().batch(vector(out["feats"]), fc is None))
            assert out["meta"]["profile"] == "hv9_fusion"
            assert out["reason"] == dec["reason"]
            assert out["family"] == dec["family"]
