"""合成开集评测（新种子，未参与训练）：高价值召回 / 普通误报 / 未见类拒识。

用法：
    python -m newsig.scripts.eval_synthetic --out reports/synthetic_eval --n-per 8 --seed 20261215
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..config import REPORTS
from ..eval import metrics, protocol
from ..taxonomy import ALL_CLASSES, DEFAULT_SNRS, label_of

_STATE: dict = {}


def _init_worker():
    from ..pipeline import analyze

    _STATE["analyze"] = analyze


def _task(item):
    from ..data import synth

    fam, snr, seed = item
    try:
        rng = np.random.default_rng(seed)
        rec = synth.make_record(fam, snr, rng)
        res = _STATE["analyze"](rec["iq"], rec["fs_hz"], rec["fc_hz"])
        return {
            "truth": fam, "truth_label": label_of(fam), "snr_db": snr,
            "is_high_value": bool(res.get("is_high_value")),
            "family": res.get("family"), "reason": res.get("reason"),
            "confidence": res.get("confidence"), "pred_class": res.get("pred_class"),
        }
    except Exception as e:  # noqa: BLE001 - 评测报告需记录错误
        return {"truth": fam, "snr_db": snr, "error": f"{type(e).__name__}: {e}"}


def run(out_prefix: str, *, n_per: int = 8, seed: int = 20261215, workers: int = 12,
        classes: tuple[str, ...] | None = None, snrs: tuple[float, ...] | None = None) -> dict:
    classes = classes or ALL_CLASSES
    snrs = snrs or DEFAULT_SNRS
    tasks = []
    for i, fam in enumerate(classes):
        for j, snr in enumerate(snrs):
            for k in range(int(n_per)):
                tasks.append((fam, float(snr), int(seed) + i * 100000 + j * 1000 + k))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        rows = list(ex.map(_task, tasks, chunksize=4))
    errs = [r for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r]
    m = protocol.add_confidence_intervals(metrics.summarize(ok))
    m["errors"] = len(errs)
    m["elapsed_s"] = round(time.time() - t0, 1)
    m["seed"] = int(seed)
    m["n_per"] = int(n_per)
    outp = Path(out_prefix)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.with_suffix(".json").write_text(
        json.dumps({"summary": m, "rows": rows, "errors": errs}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    md = metrics.format_md(m, title=outp.name)
    md += "\n\n" + protocol.ci_markdown(m)
    md += f"\n\n耗时 {m['elapsed_s']} s，错误 {m['errors']}，seed={seed}\n"
    outp.with_suffix(".md").write_text(md, encoding="utf-8")
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPORTS / "synthetic_eval"))
    ap.add_argument("--n-per", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    print(json.dumps(run(a.out, n_per=a.n_per, seed=a.seed, workers=a.workers),
                     ensure_ascii=False, indent=1))
