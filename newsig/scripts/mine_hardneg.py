"""难负例挖掘：用当前模型在“易混普通类”合成样本上找误报，产出难负例特征集。

覆盖：VHF 话音（与 Entel 同频段）、宽带单载波 QPSK（与 Starlink 同频段）、GSM、WiFi、噪声。
输出 hardneg_v1.npz（X/y/snr），可用于下一次训练合并；同时报告当前模型的误报率。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..data import synth
from ..features import base as feat_base
from ..models.family import HV_CLASSES, FamilyModel

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


def _task(args):
    fam, snr, seed = args
    rng = np.random.default_rng(int(seed))
    rec = synth.make_record(fam, float(snr), rng)
    ex = feat_base.extract(rec["iq"], rec["fs_hz"], rec["fc_hz"])
    return feat_base.vector(ex["feats"]).astype(np.float32), fam, float(snr), int(seed)


def mine(out_path: str, *, families=("fm_voice", "qpsk_wide", "gsm", "wifi", "noise"),
         n_per: int = 16, snrs=(0.0, -5.0, -10.0, -15.0), workers: int = 12,
         seed: int = 20261215, model_path: str | None = None) -> dict:
    from multiprocessing import Pool

    tasks = [(f, float(s), seed * 100000 + k)
             for k, (f, s) in enumerate((f, s) for f in families for s in snrs for _ in range(n_per))]
    t0 = time.time()
    rows = []
    with Pool(workers) as pool:
        for r in pool.imap_unordered(_task, tasks, chunksize=4):
            rows.append(r)
    X = np.stack([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    snr = np.array([r[2] for r in rows], np.float32)
    seeds = np.array([r[3] for r in rows], np.int64)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, y=y, snr=snr, seed=seeds)

    model = FamilyModel.load(model_path or (ARTIFACTS / "family_v1.pkl"))
    p = model.proba(X)
    pred = np.array(model.classes)[p.argmax(1)]
    is_fp = np.isin(pred, list(HV_CLASSES))
    per_fam = {}
    for f in families:
        m = y == f
        per_fam[f] = {"n": int(m.sum()), "false_positive": int(is_fp[m].sum()),
                      "fp_rate": round(float(is_fp[m].mean()), 4) if m.any() else None}
    res = {"out": str(out), "n": int(len(rows)), "families": list(families), "n_per": n_per,
           "snrs": list(snrs), "false_positive": int(is_fp.sum()),
           "fp_rate": round(float(is_fp.mean()), 4),
           "per_family": per_fam, "elapsed_s": round(time.time() - t0, 1)}
    out.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [f"# 难负例挖掘（n={res['n']}）", "",
          f"- 当前模型误报（判为高价值）：{res['false_positive']}/{res['n']} = {res['fp_rate']}", "",
          "| 普通类 | n | 误报 | 误报率 |", "|---|---|---|---|"]
    for f, v in per_fam.items():
        md.append(f"| {f} | {v['n']} | {v['false_positive']} | {v['fp_rate']} |")
    out.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ARTIFACTS / "hardneg_v1.npz"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--n-per", type=int, default=16)
    a = ap.parse_args()
    print(json.dumps(mine(a.out, workers=a.workers, n_per=a.n_per), ensure_ascii=False, indent=1))
