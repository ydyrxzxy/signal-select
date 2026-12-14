"""特征组装：谱宏特征 + 梳状证据 → 统一向量（供模型/规则共用）。

v2 提供多段能量加权 + 多谐波加权（scan_weighted）与多 look 累积（scan_multi）。
默认 weighted=False（与当前已训 family_v1.pkl 的训练口径一致）；需要 v2 梳状特征
时传 weighted=True，并提供 looks 时自动走 scan_multi。
"""
from __future__ import annotations

import numpy as np

from . import comb as comb_mod
from . import spectrum as spec_mod

SPECTRUM_KEYS = [
    "b20_hz", "b95_hz", "b99_hz", "bw_band_hz",
    "b20_frac", "b95_frac", "b99_frac", "bw_band_frac",
    "flatness", "entropy", "pmr_db", "n_peaks",
    "snr_est_db", "duty", "env_cv", "env_kurt",
    "floor_db", "total_pow_db",
]

COMB_KEYS = [
    "comb_ok", "comb_sig", "comb_sig1", "comb_conc", "comb_k", "comb_good",
    "comb_u_us", "comb_scs_khz", "comb_peak", "comb_kflat",
    "comb_sig_min", "comb_sig_med", "comb_sig_max", "comb_sig_top3",
]

DERIVED_KEYS = [
    "log_b95", "log_b20", "ratio_b99_b20", "ratio_b95_b20",
    "comb_ratio_min", "comb_ratio_top", "snr_clip",
]

FEATURE_NAMES = SPECTRUM_KEYS + COMB_KEYS + DERIVED_KEYS


def extract(iq: np.ndarray, fs: float, fc_hz: float | None = None,
            looks: list[np.ndarray] | None = None, *, weighted: bool = False) -> dict:
    """返回 {'feats': dict, 'diag': dict, 'parts': {...}}。

    looks: 额外 look（多帧）列表；提供时梳状特征用多帧 AC 累积（scan_multi）。
    weighted: True 时梳状特征用多段能量加权 + 多谐波加权（v2 特征模式，默认 False 与已训模型一致）。
    """
    x = np.asarray(iq, dtype=np.complex128).reshape(-1)
    sp = spec_mod.spectrum_features(x, fs)
    if looks:
        cb = comb_mod.scan_multi([x] + list(looks), fs)
    elif weighted:
        cb = comb_mod.scan_weighted(x, fs)
    else:
        cb = comb_mod.scan(x, fs, with_alt=True)

    feats: dict[str, float] = {k: float(sp[k]) for k in SPECTRUM_KEYS}
    feats["comb_ok"] = 1.0 if cb.get("ok") else 0.0
    for k in COMB_KEYS[1:]:
        src = k[len("comb_"):]
        feats[k] = float(cb.get(src, 0.0)) if cb.get("ok") else 0.0

    feats["log_b95"] = float(np.log10(max(sp["b95_hz"], 1.0)))
    feats["log_b20"] = float(np.log10(max(sp["b20_hz"], 1.0)))
    feats["ratio_b99_b20"] = float(sp["b99_hz"] / max(sp["b20_hz"], 1.0))
    feats["ratio_b95_b20"] = float(sp["b95_hz"] / max(sp["b20_hz"], 1.0))
    feats["comb_ratio_min"] = float(feats["comb_sig_min"] / max(feats["comb_sig"], 1e-6))
    feats["comb_ratio_top"] = float(feats["comb_sig_top3"] / max(feats["comb_sig"], 1e-6))
    feats["snr_clip"] = float(np.clip(sp["snr_est_db"], -20.0, 40.0))
    # 诊断/救援字段（不属于 FEATURE_NAMES，不进入模型向量）：主峰只有单谐波时，
    # 由 k>=2 的多谐波候选提供可验证的梳状证据（短块/低 SNR Starlink 救援）。
    alt = cb.get("alt") if isinstance(cb, dict) else None
    if alt:
        feats["comb_sig1_alt"] = float(alt.get("sig1", 0.0))
        feats["comb_sig_alt"] = float(alt.get("sig", 0.0))
        feats["comb_k_alt"] = float(alt.get("k", 0.0))
        feats["comb_kflat_alt"] = float(alt.get("kflat", 1.0))
        feats["comb_L_alt"] = float(alt.get("L", 0.0))
        feats["comb_scs_khz_alt"] = float(alt.get("scs_khz", 0.0))

    parts = dict(spectrum=sp, comb=cb, n=len(x), fs_hz=fs, fc_hz=fc_hz)
    diag = dict(feature_version="v2" if (weighted or looks) else "v1",
                weighted=bool(weighted), n_looks=1 + len(looks or []))
    return dict(feats=feats, parts=parts, diag=diag)


def vector(feats: dict) -> np.ndarray:
    return np.asarray([float(feats.get(k, 0.0)) for k in FEATURE_NAMES], np.float64)
