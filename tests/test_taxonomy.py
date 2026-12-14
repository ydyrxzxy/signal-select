"""工程化测试：族口径单一真源与配置路径。"""
from __future__ import annotations


def test_taxonomy_matches_synth_specs():
    from newsig import taxonomy
    from newsig.data import synth

    assert tuple(synth.SPECS) == taxonomy.KNOWN_CLASSES
    assert tuple(synth.UNSEEN_SPECS) == taxonomy.UNSEEN_CLASSES
    for k, spec in synth.ALL_SPECS.items():
        assert spec["label"] == taxonomy.label_of(k)
        assert spec["name_zh"] == taxonomy.FAMILY_ZH[k]


def test_module_constants_single_source():
    from newsig import pipeline, taxonomy
    from newsig.data import build
    from newsig.data import repr as repr_data
    from newsig.decision import consistency
    from newsig.eval import metrics
    from newsig.models import family

    assert family.CLASSES == list(taxonomy.KNOWN_CLASSES)
    assert family.HV_CLASSES == taxonomy.HV_CLASSES
    assert family.UNSEEN_CLASSES == taxonomy.UNSEEN_CLASSES
    assert build.KNOWN == list(taxonomy.KNOWN_CLASSES)
    assert build.UNSEEN == list(taxonomy.UNSEEN_CLASSES)
    assert build.DEFAULT_N_PER == taxonomy.BUILD_N_PER
    assert repr_data.UNSEEN == list(taxonomy.UNSEEN_CLASSES)
    assert repr_data.REPR_DEFAULT_N_PER == taxonomy.REPR_N_PER
    assert metrics.HV_FAMILIES == taxonomy.HV_CLASSES
    assert pipeline.FAMILY_ZH == taxonomy.FAMILY_ZH
    assert set(taxonomy.HV_CLASSES) <= set(consistency.FC_BANDS)
    assert set(taxonomy.HV_CLASSES) <= set(consistency.GUARDS)


def test_config_paths_point_inside_repo():
    from newsig import config

    assert config.ARTIFACTS == config.ROOT / "newsig" / "artifacts"
    assert config.REPORTS == config.ROOT / "reports"
    assert (config.ARTIFACTS / "policy_v2.json").exists()
    assert (config.ARTIFACTS / "family_v1.pkl").exists()
    assert config.TrainConfig().data_path == config.ARTIFACTS / "train_v2.npz"
