"""训练 hv9 14 类 GBDT 并标定判定阈值，产出 artifacts 与 reports。

用法：
    python -m newsig.scripts.train_hv9 \
        --feats newsig/artifacts/hv9_feats --out-reports reports

流程：
  1. 读特征缓存（build_hv9_features 生成）：hv9_train（+ 可选 hv9_train_min 采样率增广）、
     hv9_val、hv9_test、ds_preview；
  2. HistGradientBoosting 14 类多分类（FamilyModel）；
  3. 在验证集上网格标定 t_hv（高价值聚合概率门槛，判定规则见 hv9.analyzer），
     选择"验收项通过数最多、其次综合分最高、再次贴近默认 0.60"；
  4. 用所选阈值评估 train/val/test/preview，写 reports/hv9_*.{json,md}；
  5. 保存 newsig/artifacts/hv9_family.pkl 与 hv9_policy.json。
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from ..config import ARTIFACTS, REPORTS, ROOT
from ..hv9 import metrics
from ..hv9.analyzer import HV9Analyzer, HV9Policy, DEFAULT_MODEL, DEFAULT_POLICY
from ..models.family import FamilyModel
from ..taxonomy import HV9_ALL_CLASSES

PREVIEW_DIR = Path(os.environ.get("NEWSIG_HV9_PREVIEW", r"D:\MenSAD\_work\ds_preview"))

T_HV_GRID = [0.40, 0.50, 0.60, 0.70, 0.80]
_DEFAULT_T_HV = 0.60


def load_cache(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as z:
        return {
            "X": z["X"].astype(np.float64),
            "file": [str(s) for s in z["files"]],
            "family": [str(s) for s in z["family"]],
            "label": [str(s) for s in z["label"]],
            "snr_db": [None if np.isnan(v) else float(v) for v in z["snr_db"]],
            "fc_hz": [None if np.isnan(v) else float(v) for v in z["fc_hz"]],
            "fs_hz": [float(v) for v in z["fs_hz"]],
    }


def concat_caches(caches: list[dict]) -> dict:
    """合并多个特征缓存（同口径）；用于把 fs 封顶（预览/旧生成器）样本并入评估。"""
    if len(caches) == 1:
        return caches[0]
    out: dict = {k: [] for k in ("X", "file", "family", "label", "snr_db", "fc_hz", "fs_hz")}
    for c in caches:
        out["X"].append(c["X"])
        for k in ("file", "family", "label", "snr_db", "fc_hz", "fs_hz"):
            out[k].extend(c[k])
    out["X"] = np.concatenate(out["X"], axis=0)
    return out


def _rows(cache: dict, model: FamilyModel, policy: HV9Policy) -> list[dict]:
    an = HV9Analyzer(model, policy)
    p = model.proba(cache["X"])
    rows = []
    for i in range(len(cache["X"])):
        raw = {c: float(v) for c, v in zip(model.classes, p[i])}
        dec = an.decide(raw, fc_hz=cache["fc_hz"][i], fs_hz=cache["fs_hz"][i])
        rows.append({
            "file": cache["file"][i],
            "truth": cache["family"][i],
            "label": cache["label"][i],
            "snr_db": cache["snr_db"][i],
            "fc_hz": cache["fc_hz"][i],
            "is_high_value": dec["is_high_value"],
            "family": dec["family"],
            "pred_class": dec["pred_class"],
            "reason": dec["reason"],
            "confidence": dec["confidence"],
        })
    return rows


def _score(s: dict) -> tuple:
    m = s["measured"]
    n_pass = sum(1 for c in s["checks"].values() if c["pass"])
    mix = m["pd_10_15db"] + 0.4 * m["pd_0_5db"] + 0.5 * m["type_acc"] - 3.0 * m["false_accept"]
    return n_pass, round(mix, 4)


def tune_t_hv(cache_val: dict, model: FamilyModel) -> tuple[float, list[dict]]:
    """在验证集上网格选择高价值聚合门槛 t_hv：优先验收通过数，其次综合分，再次贴近默认 0.60。"""
    best = None
    log = []
    for t in T_HV_GRID:
        pol = HV9Policy(t_hv=float(t))
        rows = _rows(cache_val, model, pol)
        s = metrics.summarize(rows)
        np_, mix = _score(s)
        log.append({"t_hv": t, "n_pass": np_, "mix": mix, **s["measured"],
                    "type_acc_identifiable": s["type_acc_identifiable"]["value"]})
        key = (np_, mix, -abs(float(t) - _DEFAULT_T_HV))
        if best is None or key > best[0]:
            best = (key, float(t))
    return best[1], log


def _dump(summary: dict, name: str, out_dir: Path, title: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"{name}.md").write_text(metrics.format_md(summary, title=title), encoding="utf-8")


def train(feats_dir=None, out_reports=None, *, model_out=None, policy_out=None,
          max_iter: int = 300, lr: float = 0.05, max_leaf_nodes: int = 31, seed: int = 0) -> dict:
    feats_dir = Path(feats_dir or (ARTIFACTS / "hv9_feats"))
    out_reports = Path(out_reports or REPORTS)
    model_out = Path(model_out or DEFAULT_MODEL)
    policy_out = Path(policy_out or DEFAULT_POLICY)

    def _c(name: str) -> dict | None:
        p = feats_dir / f"{name}.npz"
        return load_cache(p) if p.exists() else None

    names = ["hv9_train"]
    for extra in ("hv9_train_min", "hv9_train_cap"):
        if _c(extra) is not None:
            names.append(extra)
    caches: dict = {}
    caches["hv9_train"] = concat_caches([_c(n) for n in names if _c(n) is not None])

    def _split(*parts: str) -> dict:
        got = [c for c in (_c(p) for p in parts) if c is not None]
        if not got:
            raise FileNotFoundError(f"缺少特征缓存：{parts[0]}（先运行 python -m newsig.scripts.build_hv9_features）")
        return concat_caches(got)

    caches["hv9_val"] = _split("hv9_val", "hv9_val_cap")
    caches["hv9_test"] = _split("hv9_test", "hv9_test_cap")
    pv = _c("ds_preview")
    if pv is not None:
        caches["ds_preview"] = pv

    Xtr = caches["hv9_train"]["X"]
    ytr = np.array(caches["hv9_train"]["family"])
    t0 = time.perf_counter()
    model = FamilyModel(classes=list(HV9_ALL_CLASSES)).fit(
        Xtr, ytr, max_iter=max_iter, lr=lr, max_leaf_nodes=max_leaf_nodes, seed=seed)
    fit_s = time.perf_counter() - t0

    t_hv, tune_log = tune_t_hv(caches["hv9_val"], model)
    policy = HV9Policy(t_hv=t_hv, thresholds={"t_hv": t_hv})
    rows_val = _rows(caches["hv9_val"], model, policy)
    sum_val = metrics.summarize(rows_val)
    _, _ = _score(sum_val)

    res: dict = {
        "version": policy.version,
        "profile": "hv9",
        "classes": list(HV9_ALL_CLASSES),
        "n_train": int(len(Xtr)),
        "train_sources": names,
        "hyperparams": {"max_iter": max_iter, "lr": lr, "max_leaf_nodes": max_leaf_nodes, "seed": seed},
        "fit_s": round(fit_s, 2),
        "t_hv": t_hv,
        "t_hv_grid": tune_log,
        "fitted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    for nm, title in (("hv9_train", "hv9 训练集（拟合内）"), ("hv9_val", "hv9 验证集（含 fs 封顶样本）"),
                      ("hv9_test", "hv9 独立测试集（含 fs 封顶样本）"),
                      ("ds_preview", "9 族预览集 ds_preview（fs 封顶 100 MHz）")):
        if nm not in caches:
            continue
        rows = _rows(caches[nm], model, policy)
        s = metrics.summarize(rows)
        s["t_hv"] = t_hv
        _dump(s, "hv9_preview" if nm == "ds_preview" else nm, out_reports, title)
        res[nm] = {
            "n": s["n"], "n_hv": s["n_hv"], "n_ordinary": s["n_ordinary"],
            "measured": s["measured"], "total_pass": s["total_pass"],
            "type_acc_identifiable": s["type_acc_identifiable"]["value"],
            "checks": {k: c["pass"] for k, c in s["checks"].items()},
            "per_family_pd": {k: v["pd"] for k, v in s["per_family"].items()},
            "per_family_type_acc": {k: v["type_acc"] for k, v in s["per_family"].items()},
            "ordinary_rates": {k: v["rate"] for k, v in s["ordinary_by_family"].items()},
        }
    policy.metrics = {k: v for k, v in res.items() if k not in ("t_hv_grid",)}
    model.save(model_out)
    policy.save(policy_out)
    res["model"] = str(model_out)
    res["policy"] = str(policy_out)
    (out_reports / "hv9_train.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="训练 hv9 14 族高价值信号识别模型")
    ap.add_argument("--feats", default=str(ARTIFACTS / "hv9_feats"))
    ap.add_argument("--out-reports", default=str(REPORTS))
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    res = train(a.feats, a.out_reports, max_iter=a.max_iter, lr=a.lr, max_leaf_nodes=a.leaves, seed=a.seed)
    print(f"t_hv={res['t_hv']}  n_train={res['n_train']}")
    for nm in ("hv9_train", "hv9_val", "hv9_test", "ds_preview"):
        if nm in res:
            r = res[nm]
            print(f"[{nm}] PASS={r['total_pass']} " + " ".join(f"{k}={v*100:.1f}%" for k, v in r["measured"].items())
                  + f" type_acc_identifiable={r['type_acc_identifiable']*100:.1f}%")
    print("model:", res["model"], "| policy:", res["policy"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
