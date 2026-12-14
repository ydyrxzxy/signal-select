"""合成数据引擎 v1。

设计要点（对应 v3.1 设计稿 §3 的简化可执行版）：
  * 族按“真实世界采样率”生成：FM 500 kHz、Starlink 240 MHz、GSM 类 2.166 MHz、
    宽带/窄带 OFDM 20 MHz……而不是统一缩放到低采样率，保证带宽/符号长度等
    绝对物理量与真实数据可比。
  * 损伤：时钟 ppm、CFO、相位噪声、IQ 失衡、AWGN（按带内信号功率定标）。
  * 标签：high_value / ordinary / unseen。
  * 多信号：同采样率下叠加，带 box（时间-频率-族）标签，供检测层评测。
"""
from __future__ import annotations

import numpy as np

TWO_PI = 2.0 * np.pi

# ---------------------------------------------------------------- 族规格
# fc_hz 支持 (lo, hi) 或 ((lo, hi), (lo, hi)) 多段
SPECS: dict[str, dict] = {
    "entel_fm": dict(
        fs=500e3, dur=0.02, label="high_value", name_zh="Entel DX544 25 kHz FM",
        fc_hz=(156e6, 163e6), bw_hz=(12e3, 16e3), tone_hz=(2.1e3, 3.0e3), dev_hz=(4.0e3, 5.0e3),
    ),
    "fm_voice": dict(
        fs=500e3, dur=0.02, label="ordinary", name_zh="VHF 模拟话音（民用）",
        fc_hz=(156e6, 174e6), bw_hz=(13e3, 22e3), tone_hz=(2.0e3, 4.0e3), dev_hz=(4.5e3, 7.0e3),
    ),
    "fm_broadcast": dict(
        fs=500e3, dur=0.02, label="ordinary", name_zh="调频广播",
        fc_hz=(88e6, 108e6), bw_hz=(67e3, 200e3), tone_hz=(3.5e3, 15e3), dev_hz=(30e3, 75e3),
    ),
    "starlink": dict(
        fs=(187.5e6, 240e6), dur=0.02, label="high_value", name_zh="Starlink 卫星下行",
        fc_hz=((10.7e9, 12.7e9), (17.8e9, 20.2e9)), bw_hz=(80e6, 240e6), scs_hz=234375.0,
    ),
    "gsm": dict(
        fs=2.166667e6, dur=0.02, label="ordinary", name_zh="GSM/公网数字",
        fc_hz=((890e6, 960e6), (1710e6, 1880e6)), bw_hz=(200e3, 300e3),
    ),
    "wifi": dict(
        fs=20e6, dur=0.02, label="ordinary", name_zh="民用宽带 OFDM",
        fc_hz=((2400e6, 2483e6), (5150e6, 5850e6)), bw_hz=(16e6, 19e6),
    ),
    "tone": dict(
        fs=500e3, dur=0.02, label="ordinary", name_zh="单/多音载波",
        fc_hz=(88e6, 174e6), bw_hz=(3e3, 18e3),
    ),
    "noise": dict(
        fs=500e3, dur=0.02, label="ordinary", name_zh="纯噪声",
        fc_hz=(88e6, 174e6), bw_hz=(100e3, 500e3),
    ),
    "qpsk_wide": dict(
        fs=256e6, dur=0.02, label="ordinary", name_zh="宽带单载波 QPSK（民用）",
        fc_hz=((10.7e9, 12.7e9),), bw_hz=(100e6, 150e6), baud_hz=(101e6, 120e6),
    ),
}

UNSEEN_SPECS: dict[str, dict] = {
    "chirp": dict(
        fs=20e6, dur=0.02, label="unseen", name_zh="线性调频（未见）",
        fc_hz=((100e6, 200e6),), bw_hz=(4e6, 12e6),
    ),
    "ppm_burst": dict(
        fs=8e6, dur=0.02, label="unseen", name_zh="脉冲位置调制（未见）",
        fc_hz=((400e6, 500e6),), bw_hz=(1e6, 4e6),
    ),
    "gfsk_hop": dict(
        fs=8e6, dur=0.02, label="unseen", name_zh="跳频 GFSK（未见）",
        fc_hz=((2400e6, 2480e6),), bw_hz=(2e6, 4e6),
    ),
}

ALL_SPECS = {**SPECS, **UNSEEN_SPECS}

# 旧名兼容（早期脚本用过）
ALIASES = {
    "fm_narrow": "entel_fm",
    "ofdm_wide": "starlink",
    "digital": "gsm",
    "ofdm_narrow": "wifi",
}


def _rand_fc(rng: np.random.Generator, spec: dict) -> float:
    fc = spec["fc_hz"]
    if isinstance(fc[0], (tuple, list)):
        band = fc[int(rng.integers(0, len(fc)))]
    else:
        band = fc
    return float(rng.uniform(band[0], band[1]))


def _ofdm(rng: np.random.Generator, fs: float, dur: float, n_fft: int,
          cp_frac: float, active: int, pilots: bool = True) -> np.ndarray:
    """频域构造 OFDM：QPSK + 循环前缀 + 每 8 个活动子载波插一个导频。"""
    n = int(round(fs * dur))
    cp = max(1, int(round(cp_frac * n_fft)))
    sym = n_fft + cp
    nsym = int(np.ceil(n / sym))
    active = max(8, min(active, n_fft - 8))
    lo = (n_fft - active) // 2

    X = np.zeros((nsym, n_fft), dtype=np.complex128)
    data = rng.integers(0, 4, size=(nsym, active))
    X[:, lo:lo + active] = np.exp(1j * data * (np.pi / 2))
    if pilots:
        for p in range(0, active, 8):
            X[:, lo + p] = 1.0 + 0.0j
    x = np.fft.ifft(X, axis=1)
    x = np.concatenate([x[:, -cp:], x], axis=1).reshape(-1)[:n]
    if len(x) < n:  # 极端情况补零
        x = np.concatenate([x, np.zeros(n - len(x), np.complex128)])
    return x


def _gen_fm(rng: np.random.Generator, fs: float, dur: float, spec: dict | None = None) -> tuple[np.ndarray, dict]:
    n = int(round(fs * dur))
    t = np.arange(n) / fs
    tr = (spec or {}).get("tone_hz", (2.0e3, 4.0e3))
    dr = (spec or {}).get("dev_hz", (3.0e3, 7.0e3))
    tone = rng.uniform(*tr)
    dev = rng.uniform(*dr)
    ph = rng.uniform(0, TWO_PI)
    x = np.exp(1j * (dev / tone) * np.sin(TWO_PI * tone * t + ph))
    return x, dict(tone_hz=tone, depth_hz=dev, bw_hz=2.0 * (tone + dev))


def _gen_tone(rng: np.random.Generator, fs: float, dur: float) -> tuple[np.ndarray, dict]:
    n = int(round(fs * dur))
    t = np.arange(n) / fs
    k = int(rng.integers(1, 6))
    x = np.zeros(n, np.complex128)
    for _ in range(k):
        f = rng.uniform(-9e3, 9e3)
        a = rng.uniform(0.3, 1.0)
        x += a * np.exp(1j * (TWO_PI * f * t + rng.uniform(0, TWO_PI)))
    return x, dict(n_tones=k, bw_hz=20e3)


def _gen_noise(rng: np.random.Generator, fs: float, dur: float) -> tuple[np.ndarray, dict]:
    n = int(round(fs * dur))
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    return x, dict(bw_hz=fs)


def _gen_digital(rng: np.random.Generator, fs: float, dur: float) -> tuple[np.ndarray, dict]:
    """GMSK 风格：随机 QPSK 符号 + 高斯成形（BT=0.3）。"""
    baud = rng.uniform(240e3, 290e3)
    n = int(round(fs * dur))
    nsym = max(4, int(dur * baud))
    syms = np.exp(1j * rng.integers(0, 4, nsym) * (np.pi / 2))
    sps = max(1, int(round(fs / baud)))
    up = np.zeros(nsym * sps, np.complex128)
    up[: nsym * sps : sps] = syms
    # BT=0.3 → 高斯脉冲时间标准差 0.44 符号（不要超过符号周期，否则会产生伪周期自相关）
    sigma = max(0.5, sps * 0.44)
    half = max(1, int(3 * sigma))
    kk = np.arange(-half, half + 1)
    pulse = np.exp(-0.5 * (kk / max(sigma, 1e-6)) ** 2)
    pulse /= pulse.sum()
    x = np.convolve(up, pulse, mode="same")
    if len(x) < n:
        x = np.concatenate([x, np.zeros(n - len(x), np.complex128)])
    return x[:n], dict(baud=baud, symbol_bw=baud, bw_hz=1.2 * baud)


def _gen_ofdm_narrow(rng: np.random.Generator, fs: float, dur: float) -> tuple[np.ndarray, dict]:
    n_fft = int(rng.choice([1024, 1536, 2048]))
    cp = float(rng.choice([0.0625, 0.125, 0.25]))
    active = int(n_fft * rng.uniform(0.82, 0.96))
    x = _ofdm(rng, fs, dur, n_fft, cp, active)
    return x, dict(n_fft=n_fft, cp_frac=cp, active=active, scs_hz=fs / n_fft,
                   bw_hz=active * fs / n_fft)


def _gen_ofdm_wide(rng: np.random.Generator, fs: float, dur: float, spec: dict | None = None) -> tuple[np.ndarray, dict]:
    scs_t = (spec or {}).get("scs_hz")
    if scs_t:
        n_fft = int(round(fs / scs_t))
    else:
        n_fft = int(rng.choice([512, 768, 1024, 1536, 2048]))
    cp = float(rng.choice([0.07, 0.125, 0.25]))
    active = int(n_fft * rng.uniform(0.42, 0.99))
    x = _ofdm(rng, fs, dur, n_fft, cp, active)
    scs = fs / n_fft
    return x, dict(n_fft=n_fft, cp_frac=cp, active=active, scs_hz=scs,
                   bw_hz=active * scs, sym_s=(n_fft + round(cp * n_fft)) / fs)


def _gen_qpsk_wide(rng: np.random.Generator, fs: float, dur: float, spec: dict | None = None) -> tuple[np.ndarray, dict]:
    """宽带单载波 QPSK（对应 MenSAD ordinary_hard）：Ku 频段、~101–120 Mbaud、RRC 成形。"""
    baud = rng.uniform(101e6, 120e6)
    n = int(round(fs * dur))
    sps = max(2, int(round(fs / baud)))
    nsym = max(8, int(np.ceil(n / sps)) + 4)
    syms = np.exp(1j * rng.integers(0, 4, nsym) * (np.pi / 2))
    up = np.zeros(nsym * sps, np.complex128)
    up[sps // 2::sps] = syms
    alpha = 0.25
    L = 4 * sps
    tau = np.arange(-L, L + 1, dtype=np.float64) / sps
    with np.errstate(divide="ignore", invalid="ignore"):
        sinc = np.where(np.abs(tau) < 1e-9, 1.0, np.sin(np.pi * tau) / (np.pi * tau))
        rc = np.cos(np.pi * alpha * tau) / (1.0 - (2.0 * alpha * tau) ** 2 + 1e-12)
    pulse = sinc * rc
    pulse = pulse / (np.sqrt(np.sum(pulse ** 2)) + 1e-12)
    x = np.convolve(up, pulse, mode="same")
    if len(x) < n:
        x = np.concatenate([x, np.zeros(n - len(x), np.complex128)])
    return x[:n], dict(baud=baud, symbol_bw=baud, bw_hz=1.25 * baud)


def _gen_chirp(rng: np.random.Generator, fs: float, dur: float) -> tuple[np.ndarray, dict]:
    n = int(round(fs * dur))
    t = np.arange(n) / fs
    bw = rng.uniform(-0.35, 0.35) * fs
    f0 = rng.uniform(-0.1, 0.1) * fs
    k = bw / max(dur, 1e-9)
    ph = TWO_PI * (f0 * t + 0.5 * k * t * t)
    return np.exp(1j * ph), dict(chirp_bw_hz=abs(bw))


def _gen_ppm_burst(rng: np.random.Generator, fs: float, dur: float) -> tuple[np.ndarray, dict]:
    n = int(round(fs * dur))
    x = np.zeros(n, np.complex128)
    prf = rng.uniform(8e3, 40e3)
    pw = rng.uniform(0.4e-6, 1.2e-6)
    t = int(rng.integers(0, max(1, int(fs / prf))))
    while t < n:
        k = int(pw * fs)
        if k > 0 and t + k <= n:
            x[t:t + k] += np.exp(1j * rng.uniform(0, TWO_PI))
        t += int(fs / prf)
    return x, dict(prf_hz=prf, pw_s=pw, bw_hz=4e6)


def _gen_gfsk_hop(rng: np.random.Generator, fs: float, dur: float) -> tuple[np.ndarray, dict]:
    n = int(round(fs * dur))
    baud = 1e6
    nsym = max(8, int(n / fs * baud))
    syms = rng.integers(0, 2, nsym) * 2.0 - 1.0
    sps = max(1, int(round(fs / baud)))
    up = np.zeros(nsym * sps, np.float64)
    up[: nsym * sps : sps] = syms
    sigma = max(0.5, sps * 0.44)
    half = int(3 * sigma)
    kk = np.arange(-half, half + 1)
    pulse = np.exp(-0.5 * (kk / sigma) ** 2)
    pulse /= pulse.sum()
    up = np.convolve(up, pulse, mode="same")
    ph = np.cumsum(up) * (np.pi / 2.0)
    hop = int(rng.integers(0, 3))
    f_hop = (hop - 1) * 1.2e6
    tt = np.arange(len(ph)) / fs
    x = np.exp(1j * (ph + TWO_PI * f_hop * tt))
    if len(x) < n:
        x = np.concatenate([x, np.zeros(n - len(x), np.complex128)])
    return x[:n], dict(hop=hop, hop_hz=f_hop, bw_hz=2.5e6)


_GEN = {
    "entel_fm": _gen_fm,
    "fm_voice": _gen_fm,
    "fm_broadcast": _gen_fm,
    "starlink": _gen_ofdm_wide,
    "gsm": _gen_digital,
    "wifi": _gen_ofdm_narrow,
    "tone": _gen_tone,
    "noise": _gen_noise,
    "qpsk_wide": _gen_qpsk_wide,
    "chirp": _gen_chirp,
    "ppm_burst": _gen_ppm_burst,
    "gfsk_hop": _gen_gfsk_hop,
}


# ---------------------------------------------------------------- 损伤
def _resample_ppm(x: np.ndarray, ppm: float) -> np.ndarray:
    """时钟 ppm：按 1+ppm*1e-6 的时间轴线性插值重采样。"""
    if abs(ppm) < 1e-12:
        return x
    n = len(x)
    t = np.arange(n, dtype=np.float64) * (1.0 + ppm * 1e-6)
    t = np.clip(t, 0, n - 1)
    re = np.interp(t, np.arange(n), x.real)
    im = np.interp(t, np.arange(n), x.imag)
    return re + 1j * im


def _phase_noise(x: np.ndarray, rng: np.random.Generator, rms_rad: float = 0.05) -> np.ndarray:
    if rms_rad <= 0:
        return x
    n = len(x)
    r = rng.standard_normal(n)
    # 相关长度上限 257 点（O(n*win) 可接受），避免大数组上直接卷积爆炸
    win = max(3, min(257, n // 50))
    kernel = np.hanning(win)
    kernel /= kernel.sum()
    ph = np.convolve(r, kernel, mode="same")
    ph = ph / (np.std(ph) + 1e-12) * rms_rad
    return x * np.exp(1j * ph)


def _iq_imbalance(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    g = 10 ** (rng.uniform(-0.5, 0.5) / 20.0)
    phi = np.deg2rad(rng.uniform(-3, 3))
    i = x.real
    q = x.imag * g
    re = i * np.cos(phi) - q * np.sin(phi)
    im = i * np.sin(phi) + q * np.cos(phi)
    return re + 1j * im


def _apply_cfo(x: np.ndarray, fs: float, cfo_hz: float) -> np.ndarray:
    if cfo_hz == 0:
        return x
    n = len(x)
    return x * np.exp(1j * TWO_PI * cfo_hz * np.arange(n) / fs)


def add_awgn(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    p = float(np.mean(np.abs(x) ** 2)) or 1.0
    pn = p / (10.0 ** (snr_db / 10.0))
    n = len(x)
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * np.sqrt(pn / 2.0)
    return x + noise


def add_awgn_band(x: np.ndarray, snr_db: float, rng: np.random.Generator,
                  fs: float, bw_hz: float) -> np.ndarray:
    """带内噪声：噪声只落在信号占用带 ±bw/2 内（与 MenSAD 生成器口径一致，SNR 按带内功率定标）。"""
    n = len(x)
    bw_frac = float(np.clip(bw_hz / fs, 0.002, 1.0))
    if bw_frac >= 0.999:
        return add_awgn(x, snr_db, rng)
    p = float(np.mean(np.abs(x) ** 2)) or 1.0
    pn = p / (10.0 ** (snr_db / 10.0))
    white = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.0)
    F = np.fft.fft(white)
    f = np.fft.fftfreq(n, 1.0 / fs)
    F[np.abs(f) > bw_hz * 0.5] = 0.0
    band_noise = np.fft.ifft(F)
    cur = float(np.mean(np.abs(band_noise) ** 2))
    if cur <= 0:
        return x
    band_noise = band_noise * np.sqrt(pn / cur)
    return x + band_noise


# ---------------------------------------------------------------- 入口
def make_record(family: str, snr_db: float, rng: np.random.Generator,
                dur: float | None = None, fs: float | None = None,
                impairments: bool = True) -> dict:
    """生成一条记录（含损伤与噪声）。返回 meta + iq。"""
    family = ALIASES.get(family, family)
    if family not in ALL_SPECS:
        raise KeyError(f"unknown family {family}")
    spec = ALL_SPECS[family]
    if fs is None:
        fsv = spec["fs"]
        fs = float(fsv[int(rng.integers(0, len(fsv)))] if isinstance(fsv, (tuple, list)) else fsv)
    dur = float(dur if dur is not None else spec["dur"])
    gen = _GEN[family]
    if family in ("entel_fm", "fm_voice", "fm_broadcast", "starlink", "qpsk_wide"):
        x, params = gen(rng, fs, dur, spec)
    else:
        x, params = gen(rng, fs, dur)
    x = np.asarray(x, dtype=np.complex128)
    # 归一化到单位功率，便于按 SNR 加噪
    p = float(np.mean(np.abs(x) ** 2))
    if p > 0:
        x = x / np.sqrt(p)

    if impairments:
        ppm = float(rng.uniform(-5.0, 5.0))
        x = _resample_ppm(x, ppm)
        bw = max(1e3, float(params.get("bw_hz", params.get("bw", fs * 0.5))))
        cfo = float(rng.normal(0.0, 0.03 * bw))
        x = _apply_cfo(x, fs, cfo)
        x = _phase_noise(x, rng, float(rng.uniform(0.0, 0.08)))
        x = _iq_imbalance(x, rng)
        params["ppm"] = ppm
        params["cfo_hz"] = cfo

    bw_band = float(params.get("bw_hz", params.get("chirp_bw_hz", fs)))
    x = add_awgn_band(x, float(snr_db), rng, fs, bw_band)
    fc = _rand_fc(rng, spec)
    return dict(
        iq=x.astype(np.complex128, copy=False), fs_hz=fs, fc_hz=fc, dur_s=dur,
        snr_db=float(snr_db), family=family, label=spec["label"],
        name_zh=spec["name_zh"], params=params, bw_hz=bw_band,
    )


def resample_to(x: np.ndarray, fs_in: float, fs_out: float, n_out: int) -> np.ndarray:
    """线性插值到目标采样率/长度（仅用于混叠评测，精度足够）。"""
    if abs(fs_in - fs_out) < 1e-6 and len(x) == n_out:
        return x
    t_out = np.arange(n_out) * (fs_in / fs_out)
    t_out = np.clip(t_out, 0, len(x) - 1)
    idx = np.arange(len(x))
    return np.interp(t_out, idx, x.real) + 1j * np.interp(t_out, idx, x.imag)


def mix_records(records: list[dict], rng: np.random.Generator, fs: float | None = None,
                n: int | None = None) -> dict:
    """把若干记录叠加为一条多信号记录（同 fs，默认取最大 fs）。"""
    if not records:
        raise ValueError("empty records")
    fs_out = float(fs or max(r["fs_hz"] for r in records))
    dur = max(r["dur_s"] for r in records)
    n_out = int(n or round(fs_out * dur))
    parts = []
    boxes = []
    for r in records:
        y = resample_to(r["iq"], r["fs_hz"], fs_out, n_out)
        g = rng.uniform(0.4, 1.0)
        parts.append(y * g)
        boxes.append(dict(family=r["family"], label=r["label"],
                          t=(0.0, min(r["dur_s"], dur)),
                          fc_hz=r["fc_hz"]))
    x = np.sum(parts, axis=0)
    return dict(iq=x.astype(np.complex128, copy=False), fs_hz=fs_out, fc_hz=records[0]["fc_hz"],
                dur_s=dur, snr_db=None, family="+".join(b["family"] for b in boxes),
                label="mixed", name_zh="多信号", params={}, boxes=boxes)
