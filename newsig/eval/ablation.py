"""特征组消融（设计 §11.2）：在 npz 特征上快速比较特征组/开集阈值的收益。

不重算 IQ 特征，只用已有 train npz（train_v1 + 追加数据），按类分层 split，
训练若干 FamilyModel 变体，在校准折上报告：准确率、宏平均召回、开集拒识率、
已知保留率。结果写 json/md。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..features.base import COMB_KEYS, DERIVED_KEYS, SPECTRUM_KEYS
from ..models import openset
from ..models.family import CLASSES, FamilyModel

GROUPS = {
    "full": SPECTRUM_KEYS + COMB_KEYS + DERIVED_KEYS,
    "no_comb": SPECTRUM_KEYS + DERIVED_KEYS,
    "no_spectrum": COMB_KEYS + DERIVED_KEYS,
    "no_derived": SPECTRUM_KEYS + COMB_KEYS,
    "spectrum_only": SPECTRUM_KEYS,
    "comb_only": COMB_KEYS,
}


def _load(paths: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Xs, ys, snrs = [], [], []
    for p in paths:
        d = np.load(p, allow_pickle=False)
        Xs.append(d["X"].astype(np.float64))
        ys.append(d["y"].astype(str))
        snrs.append(d["snr"].astype(np.float32))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(snrs)


def _split(y: np.ndarray, calib_frac: float, seed: int):
    rng = np.random.default_rng(seed)
    tr, cal = [], []
    for c in sorted(set(v for v in y.tolist() if v in CLASSES)):
        ids = np.flatnonzero(y == c)
        rng.shuffle(ids)
        k = int(round(len(ids) * calib_frac))
        cal.extend(ids[:k].tolist())
        tr.extend(ids[k:].tolist())
    uns = np.flatnonzero(~np.isin(y, CLASSES))
    rng.shuffle(uns)
    k = int(round(len(uns) * 0.5))
    cal.extend(uns[:k].tolist())
    return np.array(tr), np.array(cal)


def _metrics(model: FamilyModel, X, y, t_unknown: float) -> dict:
    known = np.isin(y, CLASSES)
    p = model.proba(X)
    pred = np.array(model.classes)[p.argmax(axis=1)]
    acc = float(np.mean(pred[known] == y[known])) if known.any() else None
    recalls = []
    for c in sorted(set(y[known].tolist())):
        m = y == c
        if m.any():
            recalls.append(float(np.mean(pred[m] == c)))
    maxp = p.max(axis=1)
    keep = float(np.mean(maxp[known] >= t_unknown)) if known.any() else None
    rej = float(np.mean(maxp[~known] < t_unknown)) if (~known).any() else None
    return {"acc": round(acc, 4) if acc is not None else None,
            "macro_recall": round(float(np.mean(recalls)), 4) if recalls else None,
            "known_keep": round(keep, 4) if keep is not None else None,
            "unseen_reject": round(rej, 4) if rej is not None else None}


def run(data_paths, out_prefix, *, calib_frac: float = 0.4, seed: int = 7,
        max_iter: int = 120, t_unknown: float = 0.5) -> dict:
    if isinstance(data_paths, (str, Path)):
        data_paths = [str(data_paths)]
    X, y, snr = _load([str(p) for p in data_paths])
    # 特征列顺序固定为 base.FEATURE_NAMES
    from ..features.base import FEATURE_NAMES

    names = list(FEATURE_NAMES)
    idx = {k: i for i, k in enumerate(names)}
    tr, cal = _split(y, calib_frac, seed)
    rows = {}
    for gname, keys in GROUPS.items():
        cols = [idx[k] for k in keys if k in idx]
        model = FamilyModel().fit(X[tr][:, cols], y[tr], max_iter=max_iter)
        p_cal = model.proba(X[cal][:, cols])
        known_cal = np.isin(y[cal], CLASSES)
        kp = p_cal[known_cal].max(axis=1) if known_cal.any() else np.array([0.0])
        up = p_cal[~known_cal].max(axis=1) if (~known_cal).any() else np.array([0.0])
        t_cal = openset.fit_unknown_threshold(kp, up, min_known=0.92)
        rows[gname] = {"n_features": len(cols), "t_unknown_calib": round(float(t_cal), 4),
                       **{f"t={t_unknown}:{k}": v for k, v in _metrics(model, X[cal][:, cols], y[cal], t_unknown).items()}}
        # 用校准阈值也报告一次
        rows[gname].update({f"t_cal:{k}": v for k, v in _metrics(model, X[cal][:, cols], y[cal], float(t_cal)).items()})

    out = Path(out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = {"data": [str(p) for p in data_paths], "rows": rows, "t_unknown": t_unknown,
           "max_iter": max_iter, "calib_frac": calib_frac}
    out.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# 特征组消融（校准折）", "",
             f"- 数据：{len(X)} 条（train {len(tr)} / calib {len(cal)}），t_unknown={t_unknown}",
             "", "| 配置 | 特征数 | 准确率 | 宏召回 | 已知保留 | 未见拒识 |", "|---|---|---|---|---|---|"]
    for g, v in rows.items():
        lines.append(f"| {g} | {v['n_features']} | {v.get(f't={t_unknown}:acc')} | {v.get(f't={t_unknown}:macro_recall')} | {v.get(f't={t_unknown}:known_keep')} | {v.get(f't={t_unknown}:unseen_reject')} |")
    out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    return res


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-iter", type=int, default=120)
    ap.add_argument("--t-unknown", type=float, default=0.5)
    a = ap.parse_args()
    print(json.dumps(run(a.data, a.out, max_iter=a.max_iter, t_unknown=a.t_unknown),
                     ensure_ascii=False, indent=1))
