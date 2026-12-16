"""构建 hv9 特征缓存：dataset.json 目录 → artifacts/hv9_feats/<name>.npz（X 88 维 + 元信息）。

用法：
    python -m newsig.scripts.build_hv9_features \
        --data data/hv9_train data/hv9_val data/hv9_test \
        --out newsig/artifacts/hv9_feats --workers 12

缓存服务训练、验证集阈值标定与 ds_preview 快速评测；端到端评估可用 ``newsig.serve.analyze_paths``
（页面/服务路径）或 ``newsig.pipeline.analyze(..., profile="hv9")`` 逐条重提特征。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ..config import ROOT
from ..features import hv9 as hv9_feat


def _one(job):
    import time as _t

    from ..features import hv9 as hv9_feat
    from ..io import load_iq

    root, rec = job
    p = Path(root) / rec["file"]
    iq, fs, fc = load_iq(p)
    fs_hz = float(rec.get("fs_hz") or fs or 0.0)
    fc_hz = rec.get("fc_hz")
    if fc_hz is None:
        fc_hz = fc
    t0 = _t.perf_counter()
    ext = hv9_feat.extract_hv9(iq, fs_hz, fc_hz)
    return {
        "file": rec["file"],
        "family": rec["family"],
        "label": rec.get("label", ""),
        "snr_db": rec.get("snr_db"),
        "fc_hz": fc_hz,
        "fs_hz": fs_hz,
        "vec": hv9_feat.vector(ext["feats"]),
        "elapsed_s": round(_t.perf_counter() - t0, 3),
    }


def _dataset_jobs(root: Path) -> list:
    d = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    return [(str(root), rec) for rec in (d.get("records") or [])]


def build_one(root: Path, out_dir: Path, *, workers: int = 12, force: bool = False) -> Path:
    root = Path(root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = root.name
    dst = out_dir / f"{name}.npz"
    if dst.exists() and not force:
        print(f"[skip] {name}: {dst} 已存在（--force 重算）")
        return dst
    jobs = _dataset_jobs(root)
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [ex.submit(_one, j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            rows.append(fu.result())
            if i % 100 == 0 or i == len(futs):
                print(f"  {name}: {i}/{len(futs)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    rows.sort(key=lambda r: r["file"])
    X = np.stack([r["vec"] for r in rows]).astype(np.float32)
    np.savez_compressed(
        dst,
        X=X,
        files=np.array([r["file"] for r in rows]),
        family=np.array([r["family"] for r in rows]),
        label=np.array([r["label"] for r in rows]),
        snr_db=np.array([np.nan if r["snr_db"] is None else float(r["snr_db"]) for r in rows]),
        fc_hz=np.array([np.nan if r["fc_hz"] is None else float(r["fc_hz"]) for r in rows]),
        fs_hz=np.array([float(r["fs_hz"]) for r in rows]),
        elapsed_s=np.array([float(r["elapsed_s"]) for r in rows]),
        feature_names=np.array(hv9_feat.FEATURE_NAMES),
    )
    el = time.perf_counter() - t0
    print(f"[ok] {name}: {len(rows)} 条 × {X.shape[1]} 维 → {dst}（{el:.1f}s）")
    return dst


def build(datasets: list[str | Path], out_dir: str | Path, *, workers: int = 12,
          force: bool = False) -> list[Path]:
    out_dir = Path(out_dir)
    res = []
    for d in datasets:
        p = Path(d)
        if not p.is_absolute():
            p = ROOT / p
        res.append(build_one(p, out_dir, workers=workers, force=force))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="构建 hv9 特征缓存")
    ap.add_argument("--data", nargs="+", default=[
        "data/hv9_train", "data/hv9_val", "data/hv9_test",
        "data/hv9_train_cap", "data/hv9_val_cap", "data/hv9_test_cap",
        "data/hv9_train_proto", "data/hv9_val_proto", "data/hv9_test_proto",
    ])
    ap.add_argument("--out", default=str(ROOT / "newsig" / "artifacts" / "hv9_feats"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    build(a.data, a.out, workers=a.workers, force=a.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
