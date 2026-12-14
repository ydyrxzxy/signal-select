"""外部数据集评测（Java-Starlink 等，按 CSV 标注；只读数据、不改外部目录）。

用法：
    python -m newsig.scripts.eval_external --csv "<validation.csv>" \
        --roots "<zips解压目录1>" "<zips解压目录2>" \
        --out reports/java_validation_v021 --role validation --workers 12
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..eval import protocol
from ..eval.metrics import format_md, summarize
from ..io import load_iq

STATE: dict = {}


def _init_worker():
    from ..pipeline import analyze

    STATE["analyze"] = analyze


def _task(item):
    analyze = STATE["analyze"]
    rec = item
    try:
        iq, fs_meta, fc_meta = load_iq(rec["path"])
        fs = fs_meta or rec.get("fs_hz")
        fc = rec.get("fc_hz") if rec.get("fc_hz") is not None else fc_meta
        if fc is None and rec.get("default_fc_hz") is not None:
            fc = rec["default_fc_hz"]
        t0 = time.time()
        r = analyze(iq, float(fs), float(fc) if fc is not None else None)
        return {
            "file": rec["file"], "truth": rec["truth"], "truth_label": rec["truth_label"],
            "snr_db": rec.get("snr_db"), "is_high_value": bool(r["is_high_value"]),
            "family": r.get("family"), "confidence": r.get("confidence"),
            "reason": r.get("reason"), "pred_class": r.get("pred_class"),
            "prediction_set": r.get("prediction_set"), "probs": r.get("probs"),
            "evidence": r.get("evidence"), "open_set": r.get("open_set"),
            "stratum": (r.get("meta") or {}).get("stratum"),
            "b95_khz": round(r["feats"].get("b95_hz", 0) / 1e3, 2),
            "elapsed_s": round(time.time() - t0, 2),
        }
    except Exception as e:  # noqa: BLE001
        return {"file": rec["file"], "truth": rec["truth"], "truth_label": rec["truth_label"],
                "snr_db": rec.get("snr_db"), "error": f"{type(e).__name__}: {e}"}


def collect(csv_path: str | Path, roots: list[str | Path], *,
            default_fc_hz: float | None = None, truth_label: str = "high_value") -> tuple[list[dict], list[str]]:
    """按 CSV 清单找文件并构造记录；返回 (records, missing)。"""
    roots = [Path(r) for r in roots]
    index: dict[str, list[Path]] = {}
    for root in roots:
        for p in root.rglob("*.mat"):
            index.setdefault(p.name, []).append(p)
    records, missing = [], []
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rel = (row.get("path") or "").strip()
            if not rel:
                continue
            found = None
            for root in roots:
                cand = root / rel
                if cand.exists():
                    found = cand
                    break
            if found is None:
                cands = index.get(Path(rel).name, [])
                found = cands[0] if len(cands) == 1 else None
            if found is None:
                missing.append(rel)
                continue
            snr = row.get("snr_db")
            records.append({
                "path": str(found), "file": rel,
                "truth": row.get("waveform") or "starlink",
                "truth_label": truth_label,
                "snr_db": float(snr) if snr not in (None, "") else None,
                "fs_hz": float(row["fs_hz"]) if row.get("fs_hz") else None,
                "default_fc_hz": default_fc_hz,
            })
    return records, missing


def run(csv_path: str, roots: list[str], out_prefix: str, *, role: str = "validation",
        default_fc_hz: float | None = 11.7e9, workers: int = 12,
        truth_label: str = "high_value") -> dict:
    recs, missing = collect(csv_path, roots, default_fc_hz=default_fc_hz, truth_label=truth_label)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        rows = list(ex.map(_task, recs, chunksize=2))
    errs = [r for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r]
    m = summarize(ok)
    protocol.add_confidence_intervals(m)
    m["errors"] = len(errs)
    m["missing"] = len(missing)
    m["elapsed_s"] = round(time.time() - t0, 1)
    m["dataset"] = str(csv_path)
    m["assumptions"] = {
        "fc_hz": default_fc_hz,
        "note": "外部 .mat 无 fc_hz 字段，按 default_fc_hz 假定（仅用于一致性频段校验）",
    }
    outp = Path(out_prefix)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.with_suffix(".json").write_text(
        json.dumps({"summary": m, "rows": rows, "errors": errs, "missing": missing,
                    "protocol": {"role": role, "role_desc": protocol.ROLES.get(role, role)}},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    md = format_md(m, title=f"{outp.name}（{role}）")
    md += protocol.ci_markdown(m)
    md += f"\n\n耗时 {m['elapsed_s']} s，错误 {m['errors']}，缺文件 {m['missing']}；假设 fc={default_fc_hz} Hz。\n"
    outp.with_suffix(".md").write_text(md, encoding="utf-8")
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--role", default="validation")
    ap.add_argument("--fc-hz", type=float, default=11.7e9)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    print(json.dumps(run(a.csv, a.roots, a.out, role=a.role, default_fc_hz=a.fc_hz,
                         workers=a.workers), ensure_ascii=False, indent=1))
