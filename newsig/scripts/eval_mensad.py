"""在 MenSAD 民用物理层数据集上评测新算法（只读其数据，不改 MenSAD 代码）。

用法：
    python -m newsig.scripts.eval_mensad --dev-dir "<开发与测试>" --unseen-dir "<仅开集测试>" --out reports/dev_v1
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.io as sio

from ..eval.metrics import format_md, summarize

STATE: dict = {}


def _load_mat(path: str):
    d = sio.loadmat(path)
    key = next((k for k in ("iq", "data", "x", "samples") if k in d), None)
    if key is None:
        raise ValueError(f"no iq key in {path}")
    iq = np.asarray(d[key]).ravel().astype(np.complex128)
    meta = {}
    for k in ("fs_hz", "fc_hz", "sample_rate_hz", "center_hz"):
        if k in d:
            v = np.asarray(d[k]).ravel()
            meta[k] = float(v[0]) if v.size else None
    return iq, meta


def _init_worker():
    from ..pipeline import analyze

    STATE["analyze"] = analyze


def _task(item):
    analyze = STATE["analyze"]
    rec = item
    p = rec["path"]
    try:
        iq, meta = _load_mat(p)
        fs = meta.get("fs_hz") or meta.get("sample_rate_hz") or rec.get("fs_hz")
        fc = meta.get("fc_hz") or meta.get("center_hz")
        t0 = time.time()
        r = analyze(iq, float(fs), float(fc) if fc is not None else None)
        return {
            "file": rec["file"], "truth": rec["family"], "truth_label": rec["truth_label"],
            "snr_db": rec.get("snr_db"), "is_high_value": bool(r["is_high_value"]),
            "family": r.get("family"), "confidence": r.get("confidence"),
            "reason": r.get("reason"), "pred_class": r.get("pred_class"),
            "prediction_set": r.get("prediction_set"),
            "probs": r.get("probs"), "evidence": r.get("evidence"),
            "open_set": r.get("open_set"), "stratum": (r.get("meta") or {}).get("stratum"),
            "b95_khz": round(r["feats"].get("b95_hz", 0) / 1e3, 2),
            "elapsed_s": round(time.time() - t0, 2),
        }
    except Exception as e:  # noqa: BLE001
        return {"file": rec["file"], "truth": rec["family"], "truth_label": rec["truth_label"],
                "snr_db": rec.get("snr_db"), "error": f"{type(e).__name__}: {e}"}


def _collect(root: Path, default_label: str | None = None) -> list[dict]:
    ds = root / "dataset.json"
    if ds.exists():
        d = json.loads(ds.read_text(encoding="utf-8"))
        recs = d.get("records", [])
    else:
        recs = []
    out = []
    for r in recs:
        rel = r["file"]
        tr = r.get("label") or default_label
        # MenSAD: label ∈ high_value / ordinary / noise；数据集文件里 family 是 truth family
        if tr == "high_value":
            tl = "high_value"
        elif tr in ("ordinary", "noise"):
            tl = tr if tr == "noise" else "ordinary"
        else:
            tl = "ordinary"
        out.append({"path": str(root / rel), "file": rel, "family": r["family"],
                    "truth_label": tl, "snr_db": r.get("snr_db"), "fs_hz": r.get("fs_hz")})
    return out


def run(dev_dir: str, unseen_dir: str | None, out_prefix: str, *, workers: int = 12) -> dict:
    recs = _collect(Path(dev_dir))
    if unseen_dir:
        us = _collect(Path(unseen_dir))
        for r in us:
            r["truth_label"] = "unseen"
        recs += us
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        rows = list(ex.map(_task, recs, chunksize=4))
    errs = [r for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r]
    for r in ok:
        # "noise" 真值算 ordinary 类计误报
        pass
    m = summarize(ok)
    m["errors"] = len(errs)
    m["elapsed_s"] = round(time.time() - t0, 1)
    outp = Path(out_prefix)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.with_suffix(".json").write_text(
        json.dumps({"summary": m, "rows": rows, "errors": errs}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    md = format_md(m, title=Path(out_prefix).name)
    md += f"\n\n耗时 {m['elapsed_s']} s，错误 {m['errors']}\n"
    outp.with_suffix(".md").write_text(md, encoding="utf-8")
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-dir", required=True)
    ap.add_argument("--unseen-dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    print(json.dumps(run(a.dev_dir, a.unseen_dir, a.out, workers=a.workers), ensure_ascii=False, indent=1))
