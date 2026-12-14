"""评测双路神经模型（在 repr_v1.npz 的验证折 seed%5==0 上）。

输出：reports/dualpath_eval.md/json —— 准确率、逐类召回、参数回归 MAE、未知类拒识（maxp<t_unknown）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..models import dualpath as dp
from ..models.family import CLASSES

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


@torch.no_grad()
def evaluate(model_path: str, data_path: str, out_prefix: str | None = None, *,
             t_unknown: float | None = None) -> dict:
    model, meta = dp.load_dualpath(model_path)
    classes = list(meta.get("classes") or [])
    d = np.load(data_path, allow_pickle=False)
    spec = np.asarray(d["spec"], np.float32)
    lag = np.asarray(d["lag"], np.float32)
    y = np.asarray(d["y"]).astype(str)
    seeds = np.asarray(d["seed"], np.int64)
    val = np.flatnonzero((seeds % 5) == 0)
    model.eval()
    probs, _ = dp.predict_proba(model, torch.from_numpy(spec[val][:, None]), torch.from_numpy(lag[val][:, None]))
    P = probs.numpy()
    maxp = P.max(1)
    pred = np.array(classes)[P.argmax(1)]
    yv = y[val]
    known = np.isin(yv, classes)
    acc = float(np.mean(pred[known] == yv[known])) if known.any() else None
    per_class = {}
    for c in sorted(set(yv[known].tolist())):
        m = yv == c
        per_class[c] = {"n": int(m.sum()), "recall": round(float(np.mean(pred[m] == c)), 4)}
    # 未知拒识：验证折中不在训练类里的样本（若划入 val）
    unseen = ~known
    t = float(t_unknown) if t_unknown is not None else 0.5
    rej = float(np.mean(maxp[unseen] < t)) if unseen.any() else None
    # 参数回归 MAE（log10 空间）
    cp = np.asarray(d["cp_frac"][val], np.float64)
    bw = np.log10(np.maximum(np.asarray(d["bw_hz"][val], np.float64), 1.0))
    scs = np.log10(np.maximum(np.asarray(d["scs_hz"][val], np.float64), 1.0))
    tgt = np.stack([np.clip(cp, 0, 1), bw, scs], 1)
    mu, sd = np.asarray(meta.get("param_mu", np.zeros(3))), np.asarray(meta.get("param_sd", np.ones(3)))
    out = model(torch.from_numpy(spec[val][:, None]), torch.from_numpy(lag[val][:, None]))
    prm = out["params"].numpy() * sd + mu
    mae = np.mean(np.abs(prm - tgt), axis=0)
    res = {
        "n_val": int(len(val)), "acc": round(acc, 4) if acc is not None else None,
        "per_class": per_class,
        "unseen_reject": round(rej, 4) if rej is not None else None,
        "param_mae_log10": {"cp_frac": round(float(mae[0]), 4), "bw_hz": round(float(mae[1]), 4),
                            "scs_hz": round(float(mae[2]), 4)},
        "t_unknown": t,
    }
    if out_prefix:
        p = Path(out_prefix)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        lines = [f"# 双路神经模型评测（val n={res['n_val']}）", "",
                 f"- 族分类准确率：{res['acc']}",
                 f"- 未知拒识率：{res['unseen_reject']}",
                 f"- 参数 MAE(log10)：{res['param_mae_log10']}", "",
                 "| 类 | n | 召回 |", "|---|---|---|"]
        for c, v in per_class.items():
            lines.append(f"| {c} | {v['n']} | {v['recall']} |")
        p.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ARTIFACTS / "dualpath_v1.pt"))
    ap.add_argument("--data", default=str(ARTIFACTS / "repr_v1.npz"))
    ap.add_argument("--out", default="reports/dualpath_eval")
    a = ap.parse_args()
    print(json.dumps(evaluate(a.model, a.data, a.out), ensure_ascii=False, indent=1))
