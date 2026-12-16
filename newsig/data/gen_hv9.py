"""高价值 9 族数据集生成器（v0.3 起的 9 族口径；源自 MenSAD 参考生成器 make_dataset 1.0）。

本文件是参考生成器的**逐行等价内嵌副本**（仅改 SPEC_PATH 与默认族清单），
使 `D:\\新信号筛选算法` 自包含、可复现 9 族数据集，不依赖外部 MenSAD 目录。
它产出的是**简化但结构正确**的信号（跳频真的有跳、OFDM 真的有 CP、脉冲真的有 PW/PRI）；
真实系统的调制细节（CCSK、加密、信道编码）仍需真实生成器/实测数据。

协议调制仿真（``--protocol-mod``，v0.4 起，默认关闭保持 canonical 可复现）：
  * Link4A：2FSK（调制指数 h=1，两个音间隔 = 符号率，连续相位）；
  * Link22：QPSK（±1±j 符号 + 半符号 Hanning 平滑）；
  * Link11 / 普通数字：保持 BPSK（1 bit 数据链路）。
参考生成器（make_dataset 1.0）把 Link4A/Link22 都画成 BPSK 且忽略 modulation 字段，
导致高带 Link4A 与 Link22 波形完全同分布、无法区分；打开本开关后二者才有可学的调制差异。
这是**协议层的仿真假设**，并非真实 Link4A/Link22 物理层参数；真实区分仍以实测数据为准。

用法：
    python -m newsig.data.gen_hv9 --out data\\hv9_train --per-snr 20 --seed 1001
    python -m newsig.data.gen_hv9 --out data\\hv9_val --per-snr 8 --seed 2002
    python -m newsig.data.gen_hv9 --out data\\hv9_preview --per-snr 2 --seed 20261208
    python -m newsig.data.gen_hv9 --out data\\hv9_train_proto --per-snr 40 --seed 1001 ^
        --protocol-mod --families link4a,link22,link11,ordinary_digital
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC_PATH = os.path.join(HERE, "family_specs.json")
SNRS = (0.0, -5.0, -10.0, -15.0)

# 9 个高价值族 + 普通对照族（参考生成器支持的全部有效族）
HV9_FAMILIES = (
    "link16", "havequick", "link22", "link11", "link4a",
    "starlink", "spy6", "spy1d", "entel_fm",
)
ORDINARY_FAMILIES = (
    "ordinary_fm", "ordinary_digital", "ordinary_noise", "ordinary_tone", "ordinary_ofdm",
)
DEFAULT_FAMILIES = HV9_FAMILIES + ORDINARY_FAMILIES


def load_specs() -> dict:
    with open(SPEC_PATH, encoding="utf-8") as fh:
        return json.load(fh)["families"]


def _sample_params(rng, spec: dict) -> dict:
    out: dict = {}
    for key, rule in (spec.get("params") or {}).items():
        if not isinstance(rule, dict):
            continue
        must = rule.get("must_include") or []
        if must and rng.random() < 0.6:
            out[key] = float(must[int(rng.integers(len(must)))])
        elif "enum" in rule:
            out[key] = str(rule["enum"][int(rng.integers(len(rule["enum"])))])
        elif "range" in rule:
            lo, hi = rule["range"]
            out[key] = float(rng.uniform(lo, hi))
    if "n_pulses_min" in spec:
        out["n_pulses"] = int(spec["n_pulses_min"] + rng.integers(0, 20))
    return out


def _fc(rng, spec) -> float:
    fc = spec.get("fc_hz")
    if isinstance(fc, (int, float)):
        return float(fc)
    if isinstance(fc, list) and fc and isinstance(fc[0], (int, float)):
        return float(rng.uniform(fc[0], fc[1]))
    if isinstance(fc, list) and fc and isinstance(fc[0], list):
        band = fc[int(rng.integers(len(fc)))]
        return float(rng.uniform(band[0], band[1]))
    return float(rng.uniform(100e6, 200e6))


def _norm(x: np.ndarray) -> np.ndarray:
    p = float(np.mean(np.abs(x) ** 2)) or 1.0
    return (x / np.sqrt(p)).astype(np.complex64)


def _fh(n, fs, rng, hop_rate, n_ch, spacing, bw_hint=None) -> np.ndarray:
    # 让跳频图案落在采样带宽内：否则会出现“跳不进去的静默段”，被追踪器误判成高频跳
    spacing = max(fs / 256.0, min(spacing, fs / 8.0))
    n_ch = max(3, min(int(n_ch), max(3, int(0.7 * fs / spacing))))
    hop_rate = max(20.0, min(hop_rate, fs / 2048.0))
    dwell = max(4, int(round(fs / hop_rate)))
    chan = rng.integers(-(n_ch // 2), n_ch // 2 + 1, size=n // dwell + 2)
    out = np.zeros(n, dtype=np.complex64)
    t = np.arange(n) / fs
    for k, c in enumerate(chan):
        a, b = k * dwell, min((k + 1) * dwell, n)
        if a >= n:
            break
        f = c * spacing
        if f > 0.45 * fs:
            continue
        out[a:b] = np.exp(2j * np.pi * f * t[a:b])
    return _norm(out)


def _ofdm(n, fs, rng, cp_ratio, n_active) -> np.ndarray:
    scs = 234375.0
    n_fft = max(64, int(round(fs / scs)))
    n_fft = min(n_fft, 4096)
    cp = max(2, int(round(cp_ratio * n_fft)))
    sym = n_fft + cp
    out = np.zeros(n, dtype=np.complex64)
    for a in range(0, n - sym, sym):
        k = rng.integers(0, 2, size=n_fft) * 2 - 1
        spec = np.zeros(n_fft, dtype=np.complex64)
        idx = rng.permutation(n_fft)[: min(n_active, n_fft)]
        spec[idx] = k[idx].astype(np.float32)
        x = np.fft.ifft(spec).astype(np.complex64) * np.sqrt(n_fft)
        out[a: a + sym] = np.concatenate([x[-cp:], x])
    return _norm(out)


def _pulse(n, fs, rng, pw_s, pri_s, bw_hz) -> np.ndarray:
    pw = max(8, int(round(pw_s * fs)))
    pri = max(pw + 4, int(round(pri_s * fs)))
    out = np.zeros(n, dtype=np.complex64)
    t = np.arange(pw) / fs
    k = bw_hz / max(pw_s, 1e-9)
    chirp = np.exp(2j * np.pi * 0.5 * k * t ** 2).astype(np.complex64)
    for a in range(0, n - pw, pri):
        out[a: a + pw] = chirp
    return _norm(out)


def _narrow_fm(n, fs, rng, mod_hz, dev_hz) -> np.ndarray:
    t = np.arange(n) / fs
    m = np.sin(2 * np.pi * mod_hz * t)
    ph = 2 * np.pi * dev_hz * np.cumsum(m) / fs
    return _norm(np.exp(1j * ph))


def _narrow_digital(n, fs, rng, baud) -> np.ndarray:
    sps = max(2, int(round(fs / max(baud, 1.0))))
    n_sym = n // sps + 1
    sym = rng.integers(0, 2, size=n_sym) * 2 - 1
    base = np.repeat(sym, sps)[:n]
    h = np.hanning(max(3, sps // 2))
    base = np.convolve(base, h / h.sum(), mode="same")
    return _norm(base.astype(np.complex64))


def _fsk(n, fs, rng, baud, h: float = 1.0) -> np.ndarray:
    """2FSK（连续相位）：音间隔 = h × 符号率；h=1 时两音正交。"""
    sps = max(2, int(round(fs / max(baud, 1.0))))
    n_sym = n // sps + 1
    sym = rng.integers(0, 2, size=n_sym) * 2 - 1
    fdev = 0.5 * float(h) * float(baud)
    f = np.repeat(sym, sps)[:n].astype(np.float64) * fdev
    ph = 2.0 * np.pi * np.cumsum(f) / float(fs)
    return _norm(np.exp(1j * ph).astype(np.complex64))


def _qpsk(n, fs, rng, baud) -> np.ndarray:
    """QPSK（±1±j，I/Q 各自过半符号 Hanning 平滑）。"""
    sps = max(2, int(round(fs / max(baud, 1.0))))
    n_sym = n // sps + 1
    a = rng.integers(0, 2, size=n_sym) * 2 - 1
    b = rng.integers(0, 2, size=n_sym) * 2 - 1
    base = np.repeat(a + 1j * b, sps)[:n]
    h = np.hanning(max(3, sps // 2))
    h = h / h.sum()
    re = np.convolve(base.real, h, mode="same")
    im = np.convolve(base.imag, h, mode="same")
    return _norm((re + 1j * im).astype(np.complex64))


def _signal(fam: str, n: int, fs: float, p: dict, rng, protocol_mod: bool = False) -> np.ndarray:
    if fam in ("link16", "havequick"):
        return _fh(n, fs, rng, float(p.get("hop_rate_hz", 500)), int(p.get("n_channels", 8)),
                   float(p.get("spacing_hz", max(0.02 * fs, 3e6))))
    if fam in ("starlink", "ordinary_ofdm"):
        return _ofdm(n, fs, rng, float(p.get("cp_ratio", 0.125)), int(p.get("n_active", 256)))
    if fam in ("spy6", "spy1d"):
        bw = float(p.get("chirp_bw_hz", 0.0) or 0.0)
        if bw <= 0:
            bw = max(10e6, 0.2 * fs)          # SPY 族的信道带宽 10–100 MHz
        return _pulse(n, fs, rng, float(p.get("pw_s", 20e-6)), float(p.get("pri_s", 200e-6)), bw)
    if fam in ("entel_fm", "ordinary_fm"):
        return _narrow_fm(n, fs, rng, float(p.get("mod_hz", 1000)), float(p.get("dev_hz", 3000)))
    if fam in ("link22", "link11", "link4a", "ordinary_digital"):
        baud = float(p.get("symbol_rate_bd", 1200))
        if protocol_mod:
            if fam == "link4a":
                return _fsk(n, fs, rng, baud)
            if fam == "link22":
                return _qpsk(n, fs, rng, baud)
        return _narrow_digital(n, fs, rng, baud)
    if fam == "ordinary_noise":
        return _norm((rng.normal(size=n) + 1j * rng.normal(size=n)).astype(np.complex64))
    if fam == "ordinary_tone":
        t = np.arange(n) / fs
        return _norm(np.exp(2j * np.pi * 0.1 * fs * t / fs))
    return _norm((rng.normal(size=n) + 1j * rng.normal(size=n)).astype(np.complex64))


def _add_noise(iq, snr_db, rng):
    sigma = (1.0 / (10 ** (snr_db / 10.0))) ** 0.5
    w = sigma * (rng.normal(size=iq.size) + 1j * rng.normal(size=iq.size)) / np.sqrt(2)
    return (iq + w).astype(np.complex64)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="参考生成器（结构正确的简化信号）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-snr", type=int, default=20)
    ap.add_argument("--duration-s", type=float, default=0.02)
    ap.add_argument("--families", default="")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--fs-cap", type=float, default=0.0, help="预览用：限制采样率上限（Hz）")
    ap.add_argument("--protocol-mod", action="store_true",
                    help="协议调制仿真：Link4A=2FSK、Link22=QPSK（默认关闭，保持 canonical 可复现）")
    args = ap.parse_args(argv)

    specs = load_specs()
    fams = [s.strip() for s in args.families.split(",") if s.strip()] or list(DEFAULT_FAMILIES)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    records = []
    for fam in fams:
        spec = specs.get(fam)
        if not spec:
            print(f"跳过未知族 {fam}")
            continue
        fs = float(spec.get("fs_hz_preferred") or spec.get("fs_hz_min") or 200e3)
        if args.fs_cap and fs > args.fs_cap:
            fs = float(args.fs_cap)
        label = spec.get("label", "high_value")
        n = int(round(fs * args.duration_s))
        for snr in SNRS:
            for _ in range(args.per_snr):
                p = _sample_params(rng, spec)
                fc = _fc(rng, spec)
                iq = _signal(fam, n, fs, p, rng, protocol_mod=bool(args.protocol_mod))
                iq = _add_noise(iq, snr, rng)
                rel = f"{fam}/{label}/{len(records):04d}.mat"
                path = os.path.join(args.out, rel)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                sio.savemat(path, {"iq": iq.reshape(-1, 1), "fs_hz": fs, "fc_hz": fc})
                records.append({"file": rel, "family": fam, "label": label, "fc_hz": fc,
                                "fs_hz": fs, "snr_db": snr, "duration_s": args.duration_s,
                                "params": p})
        print(f"{fam}: {args.per_snr * len(SNRS)} 段（fs={fs/1e6:g} MHz）")

    with open(os.path.join(args.out, "dataset.json"), "w", encoding="utf-8") as fh:
        json.dump({"schema": "memsad-dataset-v1",
                   "generator": "make_dataset 1.0" + (" + protocol-mod" if args.protocol_mod else ""),
                   "protocol_mod": bool(args.protocol_mod),
                   "seed": args.seed, "records": records}, fh, ensure_ascii=False, indent=2)
    print(f"\n写出 {args.out}\\dataset.json（{len(records)} 段）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
