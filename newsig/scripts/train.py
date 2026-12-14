"""训练脚本 v2：读 npz 特征 → 训练族分类器 → 分层共形 + 四合一开集 + 融合策略 v2 → 存 artifacts。

用法：
    python -m newsig.scripts.train --data newsig/artifacts/train_v1.npz newsig/artifacts/train_v2_extra.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..config import ARTIFACTS
from ..decision.policy import Policy
from ..features.base import FEATURE_NAMES
from ..models import conformal, openset
from ..models.family import CLASSES, FamilyModel


def _load(paths: list[str]) -> dict:
    Xs, ys, snrs, durs = [], [], [], []
    for p in paths:
        d = np.load(p, allow_pickle=False)
        Xs.append(d["X"].astype(np.float64))
        ys.append(d["y"].astype(str))
        snrs.append(d["snr"].astype(np.float32))
        if "dur" in d:
            durs.append(d["dur"].astype(np.float32))
        else:
            durs.append(np.full(len(d["y"]), 0.02, np.float32))
    return {"X": np.concatenate(Xs), "y": np.concatenate(ys),
            "snr": np.concatenate(snrs), "dur": np.concatenate(durs)}


def train(data_path, out_dir: str | None = None, *, calib_frac: float = 0.4,
          alpha: float = 0.05, seed: int = 7, max_iter: int = 300,
          t_unknown: float | None = None, q_floor: float = 0.01,
          fusion: bool = True, stratified: bool = True) -> dict:
    paths = [data_path] if isinstance(data_path, (str, Path)) else list(data_path)
    d = _load([str(p) for p in paths])
    X, y, snr, dur = d["X"], d["y"], d["snr"], d["dur"]
    rng = np.random.default_rng(seed)
    known_mask = np.isin(y, CLASSES)
    unseen_mask = ~known_mask
    idx_tr, idx_cal = [], []
    for c in sorted(set(y[known_mask].tolist())):
        ids = np.flatnonzero(y == c)
        rng.shuffle(ids)
        k = int(round(len(ids) * calib_frac))
        idx_cal.extend(ids[:k].tolist())
        idx_tr.extend(ids[k:].tolist())
    uns = np.flatnonzero(unseen_mask)
    rng.shuffle(uns)
    k = int(round(len(uns) * 0.5))
    idx_cal.extend(uns[:k].tolist())
    idx_tr = np.array(idx_tr)
    idx_cal = np.array(idx_cal)

    model = FamilyModel().fit(X[idx_tr], y[idx_tr], max_iter=max_iter)
    p_cal = model.proba(X[idx_cal])
    cls = model.classes
    cal_y = y[idx_cal]
    cal_known = np.isin(cal_y, CLASSES)
    known_maxp = p_cal[cal_known].max(axis=1)
    unseen_maxp = p_cal[~cal_known].max(axis=1)
    t_unknown_calib = openset.fit_unknown_threshold(known_maxp, unseen_maxp, min_known=0.92)
    if t_unknown is None:
        t_unknown = t_unknown_calib

    # ---- 分层 Mondrian（用 SNR 分层；驻留默认 d0）
    strata_cal = [conformal.stratum_key(float(snr[idx_cal][i]), float(dur[idx_cal][i]))
                  for i in range(len(idx_cal))]
    if stratified:
        q_table = conformal.fit_mondrian_stratified(p_cal, cal_y, cls, alpha, strata_cal)
        q_hat, q_strata = q_table["global"], q_table["strata"]
    else:
        q_hat = conformal.fit_mondrian(p_cal, cal_y, cls, alpha)
        q_strata = None
        q_table = None

    # ---- 四合一开集打分器（用特征向量当嵌入，GBDT 无 logits → energy 退化为归一化熵）
    scorer = openset.OpenSetScorer(cls, alpha=alpha).fit(
        p_cal, cal_y, cls, embeddings=X[idx_cal])
    scorer.save(Path(out_dir or ARTIFACTS) / "openset_v1.npz")

    policy_v2 = Policy(q_hat=q_hat, t_unknown=t_unknown, classes=cls, q_floor=q_floor,
                       q_strata=q_table, fusion=fusion, openset_alpha=alpha)
    policy_v1 = Policy(q_hat=q_hat, t_unknown=t_unknown, classes=cls, q_floor=q_floor)
    out = Path(out_dir) if out_dir else ARTIFACTS
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "family_v1.pkl")
    policy_v2.save(out / "policy_v2.json")
    policy_v1.save(out / "policy_v1.json")

    # ---- 校准统计
    known_keep = float(np.mean(known_maxp >= t_unknown))
    unseen_rej = float(np.mean(unseen_maxp < t_unknown))
    # maxp<t_unknown 只反映阈值这一道闸；策略还会用保形集/一致性拒判，这里补真实策略口径。
    unseen_hv = 0
    unseen_unknown = 0
    unseen_total = 0
    for j in np.flatnonzero(~cal_known):
        pd = {c: float(p_cal[j, k]) for k, c in enumerate(cls)}
        feats = dict(zip(FEATURE_NAMES, X[idx_cal[j]].tolist()))
        r = policy_v2.decide(pd, feats, fc_hz=None)
        unseen_total += 1
        unseen_hv += int(bool(r.get("is_high_value")))
        unseen_unknown += int(r.get("reason") == "unknown_signal")
    cov = []
    strata_cov: dict[str, list[float]] = {}
    for i in range(len(idx_cal)):
        if cal_y[i] not in cls:
            continue
        q_c = q_strata.get(strata_cal[i], {}).get(cal_y[i], q_hat.get(cal_y[i], 1.0)) if stratified else q_hat.get(cal_y[i], 1.0)
        c_ok = float(1.0 - p_cal[i, cls.index(cal_y[i])] <= max(q_c, q_floor))
        cov.append(c_ok)
        strata_cov.setdefault(strata_cal[i], []).append(c_ok)
    stats = {
        "n_train": int(len(idx_tr)), "n_calib": int(len(idx_cal)),
        "n_class_train": {c: int((y[idx_tr] == c).sum()) for c in sorted(set(y[idx_tr].tolist()))},
        "files": [str(p) for p in paths],
        "classes": cls,
        "q_hat": q_hat, "q_strata": q_strata,
        "t_unknown": t_unknown, "q_floor": q_floor,
        "t_unknown_calibrated": t_unknown_calib,
        "fusion": fusion, "stratified": stratified, "alpha": alpha,
        "calib_coverage": round(float(np.mean(cov)) if cov else 1.0, 4),
        "calib_coverage_by_stratum": {k: round(float(np.mean(v)), 4) for k, v in strata_cov.items()},
        "known_keep": round(known_keep, 4),
        "unseen_reject_calib": round(unseen_rej, 4),
        "unseen_hv_calib": round(unseen_hv / max(unseen_total, 1), 4),
        "unseen_unknown_calib": round(unseen_unknown / max(unseen_total, 1), 4),
        "openset_alpha": alpha,
    }
    (out / "train_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=[str(ARTIFACTS / "train_v2.npz")])
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--t-unknown", type=float, default=0.5)
    ap.add_argument("--q-floor", type=float, default=0.01)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--no-fusion", action="store_true")
    ap.add_argument("--no-stratified", action="store_true")
    a = ap.parse_args()
    st = train(a.data, a.out, max_iter=a.max_iter, t_unknown=a.t_unknown, q_floor=a.q_floor,
               alpha=a.alpha, fusion=not a.no_fusion, stratified=not a.no_stratified)
    print(json.dumps({k: v for k, v in st.items() if k not in ("n_class_train", "q_hat", "q_strata")},
                     ensure_ascii=False, indent=1))
