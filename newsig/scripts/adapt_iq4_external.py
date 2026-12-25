# -*- coding: utf-8 -*-
"""第四轮 IQ 数据清洗仿真实验（hq-liu123/iq-cleaning-simulation）域自适应实验。

数据：`data/iq4/raw/三项清洗工作台/01_IQ数据清洗/方案三_神经网络自适应门限/第四轮IQ数据清洗仿真实验/输入数据/批次{1,2,3}/原始IQ/`
（由 release 资产 `iq-r4-b{1,2,3}-0{1..8}.zip` 解压得到；3 批 × 40 MAT = 120 MAT / 3000 块，MAT 内 `labels`
1=含信号应保留、0=纯噪声应剔除；无 fc 字段）。

口径（域自适应实验，不是 hv9 标准口径）：
  - 特征 120 维 = hv9 88 维 + 块长/时长 meta 2 维 + 信号物理特征 14 维（功率/谱峰/谱熵/包络/带峰/循环谱）
    + 文件内相对特征 16 维（同一 MAT 的 25 块做中位数/分位参照，缓解未知接收机增益与偏差；循环谱分数见
    官方方案三的公开实现思路，本项目用 numpy 近似）。
  - 训练：批次 1+2（2000 块）训练高斯提升树（HistGradientBoosting, 250 轮），批次 3（1000 块）盲测。
  - 同时给出 90 维基线（仅 hv9 88 维 + meta）作对照；型号用 6 类（5 族 + ordinary_noise）模型在命中信号块上
    统计严格正确率与"高带先验归并"（Link22→Link4A）正确率。

输出：`reports/iq4_adapt.{json,md}`。缓存：`data/iq4/cache/rel_feats.npz`（gitignore）。

用法：
  python -m newsig.scripts.adapt_iq4_external --workers 6
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW_DEFAULT = ROOT / "data" / "iq4" / "raw"
CACHE_DEFAULT = ROOT / "data" / "iq4" / "cache" / "rel_feats.npz"
OUT_DEFAULT = ROOT / "reports" / "iq4_adapt"

FAMILIES = ["link4a", "link11", "link16", "link22", "starlink"]
OFFSETS = np.array([0, 2, 4, 8, 16, 24, 32])
_VALID = np.abs(np.arange(128) - 64)[None, :] + OFFSETS[1:, None] / 2 < 64
# 官方 V2.0 / V1.0 在同一 3000 块上的公开统计（来源：数据仓库 统计/总体对照.csv）
OFFICIAL = {
    "v2": {"acc": 0.9960, "ret": 0.99498, "rej": 0.99637, "false_drop": 4, "false_keep": 8},
    "v1": {"acc": 0.9567, "ret": 0.91970, "rej": 0.97004, "false_drop": 64, "false_keep": 66},
}
# 零样本评测（reports/iq4_external.json，3000 块）中较优的旧口径对照
ZERO_SHOT = {"hv9_clean": {"acc": 0.7590, "ret": 0.0929, "rej": 1.0},
             "hv9_standard": {"acc": 0.7477, "ret": 0.0502, "rej": 1.0}}

OWN_NAMES = ["logp", "qmax", "ent", "neg", "t4max", "t16max", "t16std", "f4max", "f16max",
             "f64max", "f256max", "emax", "e2mean", "cyc"]
REL_NAMES = ["relp_s", "relp", "qmax_logn", "ent", "neg", "t4max_1", "t16max_1", "t16std",
             "f4max_1", "f16max_1", "f64max_1", "f256max_1", "emax_1", "e2mean", "d_cyc", "cyc"]


def _cyc_score(x: np.ndarray, fs: float | None = None) -> float:
    """numpy 近似循环谱分数：4 段 1024 点、128 窗 64 跳、循环频偏 offsets*fs/128，峰值/平均PSD。"""
    del fs  # 归一化后与 fs 无关（offset 以 fs/128 计）
    starts = np.linspace(0, len(x) - 1024, min(4, len(x) // 1024), dtype=int)
    win = np.hanning(128)
    vals = []
    for st in starts:
        seg = x[st:st + 1024]
        nfr = 1 + (1024 - 128) // 64
        idx = np.arange(128)[None, :] + 64 * np.arange(nfr)[:, None]
        F = np.fft.fft(seg[idx] * win[None, :], axis=1)
        den = max(float(np.mean(np.abs(F) ** 2)), 1e-30)
        vv = np.zeros((len(OFFSETS) - 1, 128))
        for j, d in enumerate(OFFSETS[1:]):
            h = d // 2
            ks = np.arange(h, 128 - h)
            vv[j, ks] = np.abs(np.mean(F[:, ks + h] * np.conj(F[:, ks - h]), axis=0))
        vals.append(vv[_VALID].max() / den)
    return float(np.mean(vals))


def _part(v: np.ndarray, k: int) -> np.ndarray:
    n = len(v)
    idx = np.arange(k + 1) * n // k
    return np.add.reduceat(v, idx[:-1]) / np.diff(idx)


def physics_features(y: np.ndarray) -> dict[str, float]:
    """单块 14 维物理特征（全部相对/归一化，抗增益）。"""
    from scipy.fft import fft

    y = np.asarray(y, dtype=np.complex128)
    y = y - y.mean()
    e = y.real * y.real + y.imag * y.imag
    p = float(e.mean())
    yn = y / np.sqrt(max(p, 1e-30))
    en = e / max(p, 1e-30)
    q = np.abs(fft(yn)[1:]) ** 2
    q = q / max(q.mean(), 1e-30)
    logq = np.log(np.maximum(q, 1e-15))
    t4, t16 = _part(en, 4), _part(en, 16)
    f4, f16, f64, f256 = (_part(q, k) for k in (4, 16, 64, 256))
    return dict(
        logp=float(np.log(max(p, 1e-30))), qmax=float(q.max()), ent=float(-logq.mean()),
        neg=float((q * logq).mean()), t4max=float(t4.max()), t16max=float(t16.max()),
        t16std=float(t16.std()), f4max=float(f4.max()), f16max=float(f16.max()),
        f64max=float(f64.max()), f256max=float(f256.max()), emax=float(en.max()),
        e2mean=float((en ** 2).mean()), cyc=_cyc_score(yn),
    )


def file_job(args: tuple[str, int, str]) -> dict:
    """一个 MAT（25 块）→ 120 维特征。在子进程中运行。"""
    f, batch, fam = args
    import scipy.io as sio

    from newsig.features.hv9 import extract_hv9, vector

    mat = sio.loadmat(f, variable_names=["iq", "blockSamples", "fs", "labels", "snrDb"])
    n = int(mat["blockSamples"].ravel()[0])
    iq = np.asarray(mat["iq"]).ravel()
    X = np.asarray(iq).reshape(-1, n)
    fs = float(mat["fs"].ravel()[0])
    lab = np.asarray(mat["labels"]).ravel().astype(int)
    snr = float(np.asarray(mat["snrDb"]).ravel()[0])
    H = np.stack([vector(extract_hv9(b, fs, None)["feats"]) for b in X])
    own_rows = [physics_features(b) for b in X]
    A = np.array([[o[k] for k in OWN_NAMES] for o in own_rows])
    med = np.median(A, axis=0)
    rel = A[:, 0] - np.quantile(A[:, 0], 0.25)
    relcols = np.stack([
        rel * np.sqrt(n), rel, A[:, 1] - np.log(n), A[:, 2], A[:, 3],
        A[:, 4] - 1, A[:, 5] - 1, A[:, 6], A[:, 7] - 1, A[:, 8] - 1,
        A[:, 9] - 1, A[:, 10] - 1, A[:, 11] - 1, A[:, 12],
        A[:, 13] - med[13], A[:, 13],
    ], axis=1)
    meta = np.stack([np.full(len(X), np.log10(n)), np.full(len(X), n / fs * 1000.0)], axis=1)
    F = np.concatenate([H, meta, A, relcols], axis=1).astype(np.float32)
    return dict(batch=batch, fam=fam, y=lab, snr=np.full(len(lab), snr), F=F, n=n, fs=fs)


def scan_files(data_root: Path) -> list[tuple[str, int, str]]:
    files = []
    pat = re.compile(r"批次(\d+)[\\/]原始IQ[\\/](\w+)[\\/]")
    for f in sorted(Path(data_root).rglob("*.mat")):
        m = pat.search(str(f))
        if m:
            files.append((str(f), int(m.group(1)), m.group(2)))
    return files


def load_dataset(data_root: Path, cache: Path, workers: int = 6) -> dict:
    cache = Path(cache)
    if cache.is_file():
        d = np.load(cache, allow_pickle=True)
        return {k: d[k] for k in ("F", "y", "batch", "fam", "snr")}
    files = scan_files(data_root)
    if not files:
        raise SystemExit(f"未找到第四轮 MAT：请先把 release 资产解压到 {data_root}")
    t0 = time.time()
    out = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for i, r in enumerate(ex.map(file_job, files, chunksize=2), 1):
            out.append(r)
            if i % 10 == 0 or i == len(files):
                print(f"[adapt] {i}/{len(files)} MAT, {time.time() - t0:.0f}s", flush=True)
    F = np.concatenate([r["F"] for r in out])
    y = np.concatenate([r["y"] for r in out])
    batch = np.concatenate([np.full(len(r["y"]), r["batch"]) for r in out])
    fam = np.concatenate([np.full(len(r["y"]), r["fam"]) for r in out])
    snr = np.concatenate([r["snr"] for r in out])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, F=F, y=y, batch=batch, fam=fam, snr=snr)
    return dict(F=F, y=y, batch=batch, fam=fam, snr=snr)


def binary_metrics(pred: np.ndarray, y: np.ndarray, groups: dict[str, np.ndarray]) -> dict:
    y = np.asarray(y).astype(bool)
    p = np.asarray(pred).astype(bool)
    out = {}
    for name, m in groups.items():
        yy, pp = y[m], p[m]
        tp = int((pp & yy).sum())
        tn = int((~pp & ~yy).sum())
        fp = int((pp & ~yy).sum())
        fn = int((~pp & yy).sum())
        out[name] = dict(n=int(m.sum()), acc=round((tp + tn) / max(len(yy), 1), 4),
                         ret=round(tp / max(tp + fn, 1), 4), rej=round(tn / max(tn + fp, 1), 4),
                         false_drop=fn, false_keep=fp)
    return out


def groups_for(y: np.ndarray, fam: np.ndarray, snr: np.ndarray, batch: np.ndarray) -> dict[str, np.ndarray]:
    g = {"all": np.ones(len(y), bool)}
    for b in sorted(set(int(v) for v in batch)):
        g[f"batch{b}"] = batch == b
    for f in FAMILIES:
        g[f] = fam == f
    g["ordinary_noise"] = y == 0
    for s in sorted(set(float(v) for v in snr)):
        g[f"snr{s:g}"] = np.isclose(snr, s)
    return g


def type_metrics(pred_type: np.ndarray, fam: np.ndarray, y: np.ndarray) -> dict:
    """命中信号块（y=1 且二分类命中）上的型号正确率；先验归并把 link22→link4a 视为一致。"""
    m = (y == 1) & (pred_type != "ordinary_noise")
    if not m.any():
        return {"n": 0}
    truth = fam[m]
    pred = np.asarray(pred_type)[m]
    strict = float((pred == truth).mean())
    merged = float((np.where((truth == "link22") & (pred == "link4a"), "link22", pred) == truth).mean())
    return {"n": int(m.sum()), "strict": round(strict, 4), "prior_merged": round(merged, 4),
            "link22_to_link4a": int(((truth == "link22") & (pred == "link4a")).sum())}


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def build_md(res: dict) -> str:
    L = [f"# 第四轮 IQ 数据清洗仿真实验 · 域自适应实验（v{res['version']}）", ""]
    L.append(f"- 生成时间：{res['time']}；样本：{res['n_files']} 个 MAT / {res['n_blocks']} 块"
             f"（批次 1+2 训练 {res['n_train']} 块 → 批次 3 盲测 {res['n_test']} 块）。")
    L.append("- 数据：`hq-liu123/iq-cleaning-simulation` 第四轮 IQ 数据清洗仿真实验（Java 生成器；5 族 "
             "link4a/link11/link16/link22/starlink × 4 SNR × 2 主种子 × 25 块 × 3 批；MAT 内 `labels` 1=含信号应保留、"
             "0=纯噪声应剔除；**无 fc 字段**；块长 7.8125–188.67 ms、fs 12 kHz–240 MHz，与 `gen_hv9` 波形不同源）。")
    L.append("- 口径：域自适应实验（非 9 族标准口径）；任务 = 块级清洗判决（保留含信号块 / 剔除纯噪声块）。")
    L.append("- 特征：**rel 120 维** = hv9 88 维 + meta 2 维 + 物理特征 14 维（功率/谱峰/谱熵/包络/带峰/循环谱分数）"
             "+ 文件内相对特征 16 维（同一 MAT 的 25 块作参照）；**base 90 维** = 仅 hv9 88 维 + meta 2 维（对照）。")
    L += ["", "## 1. 总览（与零样本口径、官方清洗口径对比）", ""]
    rows = []
    for key, nm in (("official_v2", "官方 V2.0（参考）"), ("official_v1", "官方 V1.0（参考）")):
        r = res["reference"][key]
        rows.append([nm, "—", f"{r['acc'] * 100:.2f}%", f"{r['ret'] * 100:.2f}%", f"{r['rej'] * 100:.2f}%",
                     f"{r.get('false_drop', '—')}", f"{r.get('false_keep', '—')}", "官方公开统计（同数据同块）"])
    for key, nm in (("hv9_clean", "newsig 零样本 `hv9_clean`"), ("hv9_standard", "newsig 零样本 `hv9_standard`")):
        r = res["reference"]["zero_shot"][key]
        rows.append([nm, "0 样本训练", f"{r['acc'] * 100:.2f}%", f"{r['ret'] * 100:.2f}%",
                     f"{r['rej'] * 100:.2f}%", "—", "—", "未在第四轮数据上训练/调参"])
    for key, nm in (("base", "newsig 自适应 base（90 维）"), ("rel", "newsig 自适应 rel（120 维）")):
        m = res[key]["metrics"]["all"]
        rows.append([nm, f"{res['n_train']} 块训练", f"{m['acc'] * 100:.2f}%", f"{m['ret'] * 100:.2f}%",
                     f"{m['rej'] * 100:.2f}%", str(m["false_drop"]), str(m["false_keep"]), "批次 1+2 训练 → 批次 3 盲测"])
    L.append(_md_table(["方法", "训练量", "准确率", "信号保留率", "噪声剔除率", "误删", "误留", "说明"], rows))
    L += ["", "> 准确率 = 判决正确块 / 全部块；信号保留率 = 保留信号块 / 全部含信号块；噪声剔除率 = 剔除噪声块 / 全部纯噪声块；"
          "误删 = 含信号被剔除；误留 = 纯噪声被保留。", "", "## 2. 按真实族（rel 120 维 vs base 90 维）", ""]
    rows = []
    for f in FAMILIES:
        for key, nm in (("base", "base"), ("rel", "rel")):
            m = res[key]["metrics"].get(f)
            if m:
                rows.append([f, nm, str(m["n"]), f"{m['acc'] * 100:.2f}%", f"{m['ret'] * 100:.2f}%",
                             f"{m['rej'] * 100:.2f}%", str(m["false_drop"]), str(m["false_keep"])])
    L.append(_md_table(["真实族", "特征集", "块数", "准确率", "信号保留率", "噪声剔除率", "误删", "误留"], rows))
    L += ["", "## 3. 按 SNR（rel 120 维 vs base 90 维）", ""]
    rows = []
    for s in (-16.0, -8.0, 0.0, 8.0):
        for key, nm in (("base", "base"), ("rel", "rel")):
            m = res[key]["metrics"].get(f"snr{s:g}")
            if m:
                rows.append([f"{s:g} dB", nm, str(m["n"]), f"{m['acc'] * 100:.2f}%", f"{m['ret'] * 100:.2f}%",
                             f"{m['rej'] * 100:.2f}%", str(m["false_drop"]), str(m["false_keep"])])
    L.append(_md_table(["SNR", "特征集", "块数", "准确率", "信号保留率", "噪声剔除率", "误删", "误留"], rows))
    L += ["", "## 4. 命中型号正确率（6 类模型，命中信号块）", ""]
    rows = []
    for key, nm in (("base", "base"), ("rel", "rel")):
        t = res[key].get("type", {})
        rows.append([nm, str(t.get("n", "—")), f"{t.get('strict', 0) * 100:.2f}%",
                     f"{t.get('prior_merged', 0) * 100:.2f}%", str(t.get("link22_to_link4a", "—"))])
    L.append(_md_table(["特征集", "命中信号块", "严格正确率", "高带先验归并后", "Link22→Link4A 归并数"], rows))
    L += ["", "> 注：本数据 5 族 fs 互不相同（12k/24k/48k/20M/240M），型号可由 fs 泄漏；该正确率仅作生成器内对照，"
          "真实场景下型号识别需独立频段/调制特征。另：第四轮无 fc 字段，高带 Link4A/Link22 只能靠先验归并。",
          "", "## 5. 特征组与文件内相对特征", ""]
    L.append(f"- 物理特征 14 维：`{'`, `'.join(OWN_NAMES)}`；文件内相对特征 16 维：`{'`, `'.join(REL_NAMES)}`。")
    L.append("- 文件内相对基准：同一 MAT 25 块逐特征中位数；`relp_s = (logp − q25(logp))·√n`；`qmax_logn = qmax − log n`。")
    L.append("- 循环谱分数为 numpy 近似（4×1024 段、128 窗/64 跳、循环频偏 offsets·fs/128、峰值/平均 PSD）；"
             "官方方案三公开实现使用 CycloTorch `CSC_ACP`，本实验未引入该依赖。")
    L += ["", "## 6. 结论与边界", ""]
    zs = res["reference"]["zero_shot"]
    zs_best = max(zs, key=lambda k: zs[k]["acc"])
    v2 = res["reference"]["official_v2"]
    m_rel = res["rel"]["metrics"]["all"]
    m_base = res["base"]["metrics"]["all"]
    m16 = res["rel"]["metrics"].get("snr-16", {})
    m4a = res["rel"]["metrics"].get("link4a", {})
    zs_names = "/".join(f"`{k}`" for k in zs)
    L.append(f"- 零样本不可用：旧口径（{zs_names} 最好 {zs[zs_best]['acc'] * 100:.2f}% 准确率、信号保留率 "
             f"{zs[zs_best]['ret'] * 100:.2f}%）在跨生成器数据上把 4 个窄带族信号几乎全部误删，仅 Starlink 部分命中；"
             f"官方 V2.0 {v2['acc'] * 100:.2f}%/{v2['ret'] * 100:.2f}%。")
    L.append(f"- 域自适应（批次 1+2 训练 → 批次 3 盲测）：rel（{res['features']['rel']} 维）准确率 "
             f"{m_rel['acc'] * 100:.2f}%、信号保留率 {m_rel['ret'] * 100:.2f}%、噪声剔除率 {m_rel['rej'] * 100:.2f}%"
             f"（误删 {m_rel['false_drop']} / 误留 {m_rel['false_keep']}）；base（{res['features']['base']} 维）"
             f"{m_base['acc'] * 100:.2f}%/{m_base['ret'] * 100:.2f}%；"
             f"−16 dB 保留率 {m16.get('ret', 0) * 100:.2f}%、Link4A 保留率 {m4a.get('ret', 0) * 100:.2f}%。")
    L.append(f"- 仍低于官方 V2.0（{v2['acc'] * 100:.2f}%/{v2['ret'] * 100:.2f}%）：主要缺循环谱的强低 SNR 特征与官方同源训练集；"
             "建议作为独立实验口径挂载，不替代 9 族标准口径 `hv9`；真实数据上仍需重新标定。")
    L += ["", "## 7. 复现命令", "", "```powershell",
          "python -m newsig.scripts.adapt_iq4_external --workers 6", "```", ""]
    return "\n".join(L)


def run(data_root: Path, cache: Path, out_prefix: Path, workers: int = 6, max_iter: int = 250) -> dict:
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier

    from newsig import __version__

    t0 = time.time()
    data_root, cache, out_prefix = Path(data_root), Path(cache), Path(out_prefix)
    d = load_dataset(data_root, cache, workers)
    F, y, batch, fam, snr = d["F"], d["y"], d["batch"], d["fam"], d["snr"]
    tr = (batch == 1) | (batch == 2)
    te = batch == 3
    if not te.any():
        raise SystemExit("需要批次 3 作为盲测：请确认三个批次的数据都已解压")
    groups = groups_for(y[te], fam[te], snr[te], batch[te])
    res: dict = {"version": __version__, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "n_files": int(len(scan_files(data_root)) or len(y) // 25), "n_blocks": int(len(y)),
                 "n_train": int(tr.sum()), "n_test": int(te.sum()),
                 "features": {"base": 90, "rel": int(F.shape[1])},
                 "reference": {"official_v2": OFFICIAL["v2"], "official_v1": OFFICIAL["v1"], "zero_shot": ZERO_SHOT},
                 "sklearn": sklearn.__version__}
    for key, cols in (("base", F[:, :90]), ("rel", F)):
        clf = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.06, max_leaf_nodes=31,
                                             l2_regularization=1.0, random_state=0)
        clf.fit(cols[tr], y[tr])
        pred = clf.predict(cols[te]).astype(int)
        res[key] = {"metrics": binary_metrics(pred, y[te], groups)}
        # 6 类型号：信号块类别=fam，噪声块=ordinary_noise
        y6 = np.where(y == 1, fam, "ordinary_noise")
        clf6 = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.06, max_leaf_nodes=31,
                                              l2_regularization=1.0, random_state=0)
        clf6.fit(cols[tr], y6[tr])
        p6 = clf6.predict(cols[te])
        res[key]["type"] = type_metrics(p6, fam[te], y[te])
    res["elapsed_s"] = round(time.time() - t0, 1)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    md_path = out_prefix.with_suffix(".md")
    json_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(build_md(res), encoding="utf-8")
    print(f"[adapt] written: {json_path} ({json_path.stat().st_size / 1024:.0f} KB), {md_path}", flush=True)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="第四轮 IQ 数据清洗仿真实验 · 域自适应实验（批次 1+2 训练 → 批次 3 盲测）")
    ap.add_argument("--data-root", default=str(RAW_DEFAULT), help="解压后的第四轮数据根目录（含 批次*/原始IQ）")
    ap.add_argument("--cache", default=str(CACHE_DEFAULT), help="特征缓存 npz（不存在则提取并写入）")
    ap.add_argument("--out", default=str(OUT_DEFAULT), help="输出前缀（写 .json 与 .md）")
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4))
    ap.add_argument("--max-iter", type=int, default=250)
    args = ap.parse_args(argv)
    run(Path(args.data_root), Path(args.cache), Path(args.out), workers=args.workers, max_iter=args.max_iter)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
