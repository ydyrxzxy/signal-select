"""训练 hv9 14 类 GBDT 并标定判定阈值，产出 artifacts 与 reports。

用法：
    python -m newsig.scripts.train_hv9 \
        --feats newsig/artifacts/hv9_feats --out-reports reports

    # 协议仿真口径（Link4A=2FSK、Link22=QPSK，可区分高带两族；type_prior 关闭）
    python -m newsig.scripts.train_hv9 --protocol \
        --feats newsig/artifacts/hv9_feats --out-reports reports

流程：
  1. 读特征缓存（build_hv9_features 生成）：hv9_train（+ 可选 hv9_train_min 采样率增广）、
     hv9_val、hv9_test、ds_preview；
  2. HistGradientBoosting 14 类多分类（FamilyModel）；
  3. 在验证集上网格标定 t_hv（高价值聚合概率门槛，判定规则见 hv9.analyzer），
     选择"验收项通过数最多、其次综合分最高、再次贴近默认 0.60"；
  4. 用所选阈值评估 train/val/test/preview，写 reports/hv9_*.{json,md}；
  5. 保存 newsig/artifacts/hv9_family.pkl 与 hv9_policy.json。

协议仿真口径（``--protocol``，v0.4 起）：
  * 训练集：canonical hv9_train / hv9_train_cap 中剔除 4 个窄带族（link4a/link22/link11/
    ordinary_digital），再并入 data/hv9_train_proto（--protocol-mod 生成：Link4A=2FSK、
    Link22=QPSK、Link11/普通数字=BPSK）；
  * 验证/测试：canonical 剔除 4 个窄带族（保留 6 HV + 4 普通）×32 + cap，再并入
    hv9_val_proto / hv9_test_proto（各 128）；
  * ds_preview 只取非窄带子集（6 HV + 2 普通 = 64 条）做快速核对（窄带族无 proto 预览集）；
  * 策略：HV9Policy(type_prior=False, protocol=True)，产物 hv9_family_proto.pkl /
    hv9_policy_proto.json，报告 reports/hv9_proto_*.{json,md}；
  * 全部样本标记 identifiable=True（Link4A/Link22 不再视为同波形不可分辨）。
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from ..config import ARTIFACTS, REPORTS, ROOT
from ..hv9 import metrics, rules
from ..hv9.analyzer import (
    DEFAULT_MODEL, DEFAULT_POLICY, PROTO_MODEL, PROTO_POLICY,
    HV9Analyzer, HV9Policy,
)
from ..models.family import FamilyModel
from ..taxonomy import HV9_ALL_CLASSES

PREVIEW_DIR = Path(os.environ.get("NEWSIG_HV9_PREVIEW", r"D:\MenSAD\_work\ds_preview"))

T_HV_GRID = [0.40, 0.50, 0.60, 0.70, 0.80]
_DEFAULT_T_HV = 0.60
PROTO_FAMILIES = ("link4a", "link22", "link11", "ordinary_digital")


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
        ident = True if policy.protocol else not rules.is_confusable_truth(
            cache["family"][i], cache["fc_hz"][i])
        rows.append({
            "file": cache["file"][i],
            "truth": cache["family"][i],
            "label": cache["label"][i],
            "snr_db": cache["snr_db"][i],
            "fc_hz": cache["fc_hz"][i],
            "identifiable": ident,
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


def _filter_out(cache: dict | None, fams: tuple[str, ...]) -> dict | None:
    """剔除指定真值族的样本（协议仿真口径下 canonical 窄带族波形与 proto 不同分布）。"""
    if cache is None:
        return None
    keep = [i for i, f in enumerate(cache["family"]) if f not in set(fams)]
    out: dict = {}
    for k in ("file", "family", "label", "snr_db", "fc_hz", "fs_hz"):
        out[k] = [cache[k][i] for i in keep]
    out["X"] = cache["X"][keep]
    return out


def tune_t_hv(cache_val: dict, model: FamilyModel, *, type_prior: bool = True,
              protocol: bool = False) -> tuple[float, list[dict]]:
    """在验证集上网格选择高价值聚合门槛 t_hv：优先验收通过数，其次综合分，再次贴近默认 0.60。"""
    best = None
    log = []
    for t in T_HV_GRID:
        pol = HV9Policy(t_hv=float(t), type_prior=type_prior, protocol=protocol)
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
          max_iter: int = 300, lr: float = 0.05, max_leaf_nodes: int = 31, seed: int = 0,
          protocol: bool = False) -> dict:
    feats_dir = Path(feats_dir or (ARTIFACTS / "hv9_feats"))
    out_reports = Path(out_reports or REPORTS)
    model_out = Path(model_out or (PROTO_MODEL if protocol else DEFAULT_MODEL))
    policy_out = Path(policy_out or (PROTO_POLICY if protocol else DEFAULT_POLICY))
    prefix = "hv9_proto_" if protocol else "hv9_"

    def _c(name: str) -> dict | None:
        p = feats_dir / f"{name}.npz"
        return load_cache(p) if p.exists() else None

    def _split(*parts: str) -> dict:
        got = [c for c in (_c(p) for p in parts) if c is not None]
        if not got:
            raise FileNotFoundError(f"缺少特征缓存：{parts[0]}（先运行 python -m newsig.scripts.build_hv9_features）")
        return concat_caches(got)

    names: list[str] = []
    caches: dict = {}
    if protocol:
        parts_tr = [_filter_out(_c("hv9_train"), PROTO_FAMILIES), _c("hv9_train_cap"), _c("hv9_train_proto")]
        parts_tr = [c for c in parts_tr if c is not None]
        if not parts_tr:
            raise FileNotFoundError("缺少协议仿真训练缓存（先运行 build_hv9_features 与 gen_hv9 --protocol-mod）")
        names = ["hv9_train(非窄带)", "hv9_train_cap", "hv9_train_proto"]
        caches["hv9_train"] = concat_caches(parts_tr)
    else:
        names = ["hv9_train"]
        for extra in ("hv9_train_min", "hv9_train_cap"):
            if _c(extra) is not None:
                names.append(extra)
        caches["hv9_train"] = concat_caches([_c(n) for n in names if _c(n) is not None])

    if protocol:
        caches["hv9_val"] = concat_caches([
            _filter_out(_c("hv9_val"), PROTO_FAMILIES), _c("hv9_val_cap"), _c("hv9_val_proto"),
        ])
        caches["hv9_test"] = concat_caches([
            _filter_out(_c("hv9_test"), PROTO_FAMILIES), _c("hv9_test_cap"), _c("hv9_test_proto"),
        ])
        pv = _filter_out(_c("ds_preview"), PROTO_FAMILIES)
    else:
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

    t_hv, tune_log = tune_t_hv(caches["hv9_val"], model, type_prior=not protocol, protocol=protocol)
    policy = HV9Policy(
        t_hv=t_hv, type_prior=not protocol, protocol=protocol,
        version="v0.4.0-proto" if protocol else "v0.4.0",
        thresholds={"t_hv": t_hv},
    )
    rows_val = _rows(caches["hv9_val"], model, policy)
    sum_val = metrics.summarize(rows_val)
    _, _ = _score(sum_val)

    res: dict = {
        "version": policy.version,
        "profile": "hv9_proto" if protocol else "hv9",
        "protocol": bool(protocol),
        "classes": list(HV9_ALL_CLASSES),
        "n_train": int(len(Xtr)),
        "train_sources": names,
        "hyperparams": {"max_iter": max_iter, "lr": lr, "max_leaf_nodes": max_leaf_nodes, "seed": seed},
        "fit_s": round(fit_s, 2),
        "t_hv": t_hv,
        "t_hv_grid": tune_log,
        "fitted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    proto_note = "协议仿真口径：Link4A=2FSK、Link22=QPSK 可区分；" if protocol else ""
    labels = (("hv9_train", proto_note + "训练集（拟合内）"),
              ("hv9_val", proto_note + "验证集（含 fs 封顶样本）"),
              ("hv9_test", proto_note + "独立测试集（含 fs 封顶样本）"),
              ("ds_preview", proto_note + ("ds_preview 非窄带子集（6 HV + 2 普通；窄带族无 proto 预览集）"
                                           if protocol else "9 族预览集 ds_preview（fs 封顶 100 MHz）")))
    for nm, title in labels:
        if nm not in caches:
            continue
        rows = _rows(caches[nm], model, policy)
        s = metrics.summarize(rows)
        s["t_hv"] = t_hv
        if nm == "ds_preview":
            split = "preview"
        elif protocol:
            split = nm.replace("hv9_", "")
        else:
            split = nm
        _dump(s, prefix + split, out_reports, title)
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
    (out_reports / f"{prefix}train.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="训练 hv9 14 族高价值信号识别模型")
    ap.add_argument("--feats", default=str(ARTIFACTS / "hv9_feats"))
    ap.add_argument("--out-reports", default=str(REPORTS))
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--protocol", action="store_true",
                    help="协议仿真口径（Link4A=2FSK、Link22=QPSK；type_prior 关闭）")
    ap.add_argument("--model-out", default="")
    ap.add_argument("--policy-out", default="")
    a = ap.parse_args(argv)
    res = train(a.feats, a.out_reports, max_iter=a.max_iter, lr=a.lr, max_leaf_nodes=a.leaves,
                seed=a.seed, protocol=a.protocol,
                model_out=(a.model_out or None), policy_out=(a.policy_out or None))
    print(f"profile={res['profile']}  t_hv={res['t_hv']}  n_train={res['n_train']}")
    for nm in ("hv9_train", "hv9_val", "hv9_test", "ds_preview"):
        if nm in res:
            r = res[nm]
            print(f"[{nm}] PASS={r['total_pass']} " + " ".join(f"{k}={v*100:.1f}%" for k, v in r["measured"].items())
                  + f" type_acc_identifiable={r['type_acc_identifiable']*100:.1f}%")
    print("model:", res["model"], "| policy:", res["policy"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
