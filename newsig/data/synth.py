"""合成数据引擎（与 MenSAD 民用数据生成器口径对齐）。

口径对齐说明（2026-12-14，v0.2.5 起）：旧版 v1 波形/损伤与 MenSAD
`生成民用数据.py` 存在域差异（实测开发集 Starlink flatness≈0.88–0.92、
ordinary_hard≈0.67–0.73；旧合成数据 starlink≈0.74、qpsk_wide≈0.86，顺序相反），
导致模型在低 SNR Starlink 上系统性错判为 qpsk_wide。本版按 MenSAD 生成器
算法重写：

* 波形：Starlink OFDM（size 800/1024、scs 156.25/234.375/312.5 kHz、CP 7%/12.5%/25%、
  占用 100–255 MHz、导频 3%–13%、DC 空置）；宽带单载波 QPSK（256 MHz 采样、
  101–120 Mbaud、傅里叶插值矩形频谱）；FM（调频指数 dev/tone）；GSM 类 GMSK
  （BT=0.3、dev=0.25×baud）；WiFi 类 OFDM（160 子载波、312.5 kHz 子载波间隔）；
  单音/多音；纯噪声。
* 损伤：时钟 ppm ±5、CFO ±10 ppm、Wiener 相位噪声（−80 dBc/Hz @10 kHz）、
  IQ 增益 ±0.5 dB、IQ 相位 ±3°、带内 AWGN（按带内信号功率定标）、电平
  随机 −20..0 dBFS、信号基础长度 round(fs·dur)+96 并线性重采样。
* 标签：high_value / ordinary / unseen（来自 taxonomy）。
* 多信号：同采样率下叠加，带 box（时间-频率-族）标签，供检测层评测。
"""
from __future__ import annotations

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample

from ..taxonomy import FAMILY_LABEL, FAMILY_ZH

TWO_PI = 2.0 * np.pi
PHASE_DENSITY = -80.0  # dBc/Hz @ 10 kHz，与 MenSAD 生成器一致

# ---------------------------------------------------------------- 族规格
# fc_hz 支持 (lo, hi) 或 ((lo, hi), (lo, hi)) 多段
SPECS: dict[str, dict] = {
    "entel_fm": dict(
        fs=500e3, dur=0.02,
        fc_hz=(156e6, 163e6), bw_hz=(12e3, 16e3), tone_hz=(2.1e3, 3.0e3), dev_hz=(4.0e3, 5.0e3),
    ),
    "fm_voice": dict(
        fs=500e3, dur=0.02,
        fc_hz=(156e6, 174e6), bw_hz=(13e3, 22e3), tone_hz=(2.0e3, 4.0e3), dev_hz=(4.5e3, 7.0e3),
    ),
    "fm_broadcast": dict(
        fs=500e3, dur=0.02,
        fc_hz=(88e6, 108e6), bw_hz=(67e3, 180e3), tone_hz=(3.5e3, 15e3), dev_hz=(30e3, 75e3),
    ),
    "starlink": dict(
        fs=(125e6, 187.5e6, 240e6, 250e6), dur=0.02,
        fc_hz=((10.7e9, 12.7e9), (17.8e9, 20.2e9)), bw_hz=(100e6, 255e6),
    ),
    "gsm": dict(
        fs=2.166667e6, dur=0.02,
        fc_hz=((890e6, 960e6), (1710e6, 1880e6)), bw_hz=(220e3, 300e3),
    ),
    "wifi": dict(
        fs=50e6, dur=0.02,
        fc_hz=((2400e6, 2483.5e6), (5150e6, 5850e6)), bw_hz=(20e6, 46e6),
    ),
    "tone": dict(
        fs=500e3, dur=0.02,
        fc_hz=(88e6, 108e6), bw_hz=(3e3, 18e3),
    ),
    "noise": dict(
        fs=500e3, dur=0.02,
        fc_hz=(88e6, 108e6), bw_hz=(500e3, 500e3),
    ),
    "qpsk_wide": dict(
        fs=256e6, dur=0.02,
        fc_hz=((10.7e9, 12.7e9),), bw_hz=(101e6, 120e6), baud_hz=(101e6, 120e6),
    ),
}

UNSEEN_SPECS: dict[str, dict] = {
    "chirp": dict(
        fs=20e6, dur=0.02,
        fc_hz=((100e6, 200e6),), bw_hz=(4e6, 12e6),
    ),
    "ppm_burst": dict(
        fs=8e6, dur=0.02,
        fc_hz=((400e6, 500e6),), bw_hz=(1e6, 4e6),
    ),
    "gfsk_hop": dict(
        fs=8e6, dur=0.02,
        fc_hz=((2400e6, 2480e6),), bw_hz=(2e6, 4e6),
    ),
}

ALL_SPECS = {**SPECS, **UNSEEN_SPECS}
# 中文名与数据标签统一来自 taxonomy，避免与 pipeline/metrics 等处漂移
for _name, _spec in ALL_SPECS.items():
    _spec["label"] = FAMILY_LABEL[_name]
    _spec["name_zh"] = FAMILY_ZH[_name]

# 旧名兼容（早期脚本用过）
ALIASES = {
    "fm_narrow": "entel_fm",
    "ofdm_wide": "starlink",
    "digital": "gsm",
    "ofdm_narrow": "wifi",
}

_STARLINK_SCS_CHOICES = (156250.0, 234375.0, 312500.0)


def _rand_fc(rng: np.random.Generator, spec: dict) -> float:
    fc = spec["fc_hz"]
    if isinstance(fc[0], (tuple, list)):
        band = fc[int(rng.integers(0, len(fc)))]
    else:
        band = fc
    return float(rng.uniform(band[0], band[1]))


# ---------------------------------------------------------------- OFDM / 生成器
def _ofdm(rng: np.random.Generator, n: int, size: int, cp: int,
          active: int, pilots: int) -> np.ndarray:
    """MenSAD 生成器 ofdm()：对称 QPSK 子载波、DC 空置、导频=1、循环前缀。"""
    cp = max(1, int(cp))
    ns = (n + size + cp - 1) // (size + cp)
    active = max(2, min(int(active), size - 2 - (size % 2)))
    half = active // 2
    bins = np.r_[np.arange(-half, 0), np.arange(1, half + 1)] % size
    grid = np.zeros((ns, size), np.complex64)
    symbols = ((2 * rng.integers(0, 2, (ns, active), dtype=np.int8) - 1)
               + 1j * (2 * rng.integers(0, 2, (ns, active), dtype=np.int8) - 1))
    if pilots > 0:
        pilot_idx = np.linspace(0, active - 1, int(min(pilots, active)), dtype=int)
        symbols[:, pilot_idx] = 1
    grid[:, bins] = symbols
    td = fft.ifft(grid, axis=1)
    return np.concatenate((td[:, -cp:], td), axis=1).reshape(-1)[:n].astype(np.complex64)


def _gen_fm(rng: np.random.Generator, fs: float, dur: float, spec: dict | None = None) -> tuple[np.ndarray, dict]:
    spec = spec or {}
    n = int(round(fs * dur)) + 96
    t = np.arange(n) / fs
    tr = spec.get("tone_hz", (2.0e3, 4.0e3))
    dr = spec.get("dev_hz", (3.0e3, 7.0e3))
    tone = float(rng.uniform(*tr))
    dev = float(rng.uniform(*dr))
    ph = rng.uniform(-np.pi, np.pi)
    x = np.exp(1j * (dev / tone) * np.sin(TWO_PI * tone * t + ph))
    return x.astype(np.complex64), dict(
        model="analog FM laboratory profile", tone_hz=tone, depth_hz=dev,
        bw_hz=float(2.0 * (tone + dev)), bw_basis="Carson estimate",
    )


def _gen_tone(rng: np.random.Generator, fs: float, dur: float,
              spec: dict | None = None) -> tuple[np.ndarray, dict]:
    spec = spec or {}
    n = int(round(fs * dur)) + 96
    bw = float(rng.uniform(*spec.get("bw_hz", (3e3, 18e3))))
    n_tones = int(rng.integers(1, 6))
    tones = rng.uniform(-0.45 * bw, 0.45 * bw, n_tones)
    t = np.arange(n) / fs
    x = np.zeros(n, np.complex128)
    for f in tones:
        x += np.exp(2j * np.pi * f * t + 1j * rng.uniform(0, TWO_PI))
    return x.astype(np.complex64), dict(
        model="CW or multitone", n_tones=n_tones,
        tone_offsets_hz=[float(v) for v in tones], bw_hz=bw,
    )


def _gen_noise(rng: np.random.Generator, fs: float, dur: float,
               spec: dict | None = None) -> tuple[np.ndarray, dict]:
    n = int(round(fs * dur))
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.0)
    return x.astype(np.complex64), dict(model="complex Gaussian receiver noise", bw_hz=float(fs))


def _gen_digital(rng: np.random.Generator, fs: float, dur: float,
                 spec: dict | None = None) -> tuple[np.ndarray, dict]:
    """GSM 类 GMSK：MenSAD 口径（baud=270833.33、dev=0.25×baud、BT=0.3、高斯成形）。"""
    spec = spec or {}
    baud = 270833.3333333333
    bw = float(rng.uniform(*spec.get("bw_hz", (220e3, 300e3))))
    n = int(round(fs * dur)) + 96
    idx = (np.arange(n) * baud / fs).astype(int)
    symbols = 2 * rng.integers(0, 2, int(idx[-1]) + 1, dtype=np.int8) - 1
    dev = baud * 0.25
    bt = 0.3
    sigma = float(np.sqrt(np.log(2.0)) * fs / (2.0 * np.pi * bt * baud))
    filt = gaussian_filter1d(symbols[idx].astype(np.float64), sigma)
    offsets = dev * filt
    x = np.exp(2j * np.pi * np.cumsum(offsets) / fs)
    return x.astype(np.complex64), dict(
        model="GSM-like GMSK", symbol_rate_bd=float(baud), dev_hz=float(dev),
        bt=bt, bw_hz=bw,
    )


def _gen_ofdm_narrow(rng: np.random.Generator, fs: float, dur: float,
                     spec: dict | None = None) -> tuple[np.ndarray, dict]:
    """MenSAD ordinary_ofdm 口径：160 子载波、scs=fs/160、CP 12.5/15/18.75%、active 64–144。"""
    size = 160
    scs = float(fs) / size
    cp_frac = float(rng.choice([0.125, 0.15, 0.1875]))
    cp = int(round(cp_frac * size))
    active = 2 * int(rng.integers(32, 73))
    pilots = max(1, int(round(rng.uniform(0.03, 0.13) * active)))
    n = int(round(fs * dur)) + 96
    x = _ofdm(rng, n, size, cp, active, pilots)
    bw = active * scs
    return x, dict(
        model="WiFi-like OFDM", n_fft=size, scs_hz=scs, n_active=int(active),
        cp_samples=cp, cp_ratio=cp / size, pilot_ratio=pilots / active,
        pilot_count=pilots, bw_hz=float(bw),
    )


def _starlink_layout(rng: np.random.Generator, fs_hint: float | None = None
                     ) -> tuple[float, int, float, float]:
    """返回 (fs, size, scs_hz, cp_frac)，口径同 MenSAD k%3 结构。"""
    if fs_hint is not None:
        fs_hint = float(fs_hint)
        size = 800
        scs = fs_hint / size
        if not any(abs(scs - c) < 1e-3 for c in _STARLINK_SCS_CHOICES):
            if abs(fs_hint - 240e6) < 1.0:
                size, scs = 1024, 234375.0
        cp_idx = 0 if size == 800 else int(rng.integers(1, 3))
    else:
        cp_idx = int(rng.integers(0, 3))
        if cp_idx == 0:
            scs = float(rng.choice(_STARLINK_SCS_CHOICES))
            size = 800
        else:
            scs, size = 234375.0, 1024
    cp_frac = (0.07, 0.125, 0.25)[cp_idx]
    return float(size * scs), int(size), float(scs), float(cp_frac)


def _gen_starlink(rng: np.random.Generator, dur: float, spec: dict,
                  layout: tuple[float, int, float, float]) -> tuple[np.ndarray, dict]:
    """MenSAD starlink 口径：活跃 100–255 MHz、导频 3–13%、fs=size×scs。"""
    fs, size, scs, cp_frac = layout
    cp = int(round(cp_frac * size))
    lo = int(np.ceil(100e6 / scs / 2.0))
    hi = min(size // 2 - 1, int(255e6 / scs / 2.0))
    active = 2 * int(rng.integers(lo, hi))
    pilots = max(1, int(round(rng.uniform(0.03, 0.13) * active)))
    n = int(round(fs * dur)) + 96
    x = _ofdm(rng, n, size, cp, active, pilots)
    bw = active * scs
    return x, dict(
        model="parameterized satellite OFDM", n_fft=int(size), scs_hz=scs,
        n_active=int(active), cp_samples=int(cp), cp_ratio=float(cp_frac),
        pilot_ratio=float(pilots / active), pilot_count=int(pilots), bw_hz=float(bw),
    )


def _gen_qpsk_wide(rng: np.random.Generator, fs: float, dur: float,
                   spec: dict | None = None) -> tuple[np.ndarray, dict]:
    """MenSAD ordinary_hard 口径：随机 ±1±j 符号经傅里叶插值成矩形频谱单载波 QPSK。"""
    spec = spec or {}
    baud = float(rng.uniform(*spec.get("baud_hz", (101e6, 120e6))))
    n = int(round(fs * dur)) + 96
    ns = int(np.ceil(n * baud / fs))
    symbols = ((2 * rng.integers(0, 2, ns, dtype=np.int8) - 1)
               + 1j * (2 * rng.integers(0, 2, ns, dtype=np.int8) - 1))
    x = resample(symbols.astype(np.complex64), n)
    baud_eff = ns * fs / n
    return np.asarray(x, np.complex64), dict(
        model="single-carrier bandlimited QPSK", symbol_rate_bd=float(baud_eff),
        shaping="Fourier interpolation, rectangular spectrum", bw_hz=float(baud_eff),
    )


def _gen_chirp(rng: np.random.Generator, fs: float, dur: float,
               spec: dict | None = None) -> tuple[np.ndarray, dict]:
    n = int(round(fs * dur)) + 96
    t = np.arange(n) / fs
    bw = rng.uniform(-0.35, 0.35) * fs
    f0 = rng.uniform(-0.1, 0.1) * fs
    k = bw / max(dur, 1e-9)
    ph = TWO_PI * (f0 * t + 0.5 * k * t * t)
    return np.exp(1j * ph).astype(np.complex64), dict(chirp_bw_hz=float(abs(bw)), bw_hz=float(abs(bw)))


def _gen_ppm_burst(rng: np.random.Generator, fs: float, dur: float,
                   spec: dict | None = None) -> tuple[np.ndarray, dict]:
    n = int(round(fs * dur)) + 96
    x = np.zeros(n, np.complex128)
    prf = rng.uniform(8e3, 40e3)
    pw = rng.uniform(0.4e-6, 1.2e-6)
    t = int(rng.integers(0, max(1, int(fs / prf))))
    while t < n:
        k = int(pw * fs)
        if k > 0 and t + k <= n:
            x[t:t + k] += np.exp(1j * rng.uniform(0, TWO_PI))
        t += int(fs / prf)
    return x.astype(np.complex64), dict(prf_hz=prf, pw_s=pw, bw_hz=4e6)


def _gen_gfsk_hop(rng: np.random.Generator, fs: float, dur: float,
                  spec: dict | None = None) -> tuple[np.ndarray, dict]:
    n = int(round(fs * dur)) + 96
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
    return x[:n].astype(np.complex64), dict(hop=hop, hop_hz=f_hop, bw_hz=2.5e6)


_GEN = {
    "entel_fm": _gen_fm,
    "fm_voice": _gen_fm,
    "fm_broadcast": _gen_fm,
    "gsm": _gen_digital,
    "wifi": _gen_ofdm_narrow,
    "tone": _gen_tone,
    "qpsk_wide": _gen_qpsk_wide,
    "chirp": _gen_chirp,
    "ppm_burst": _gen_ppm_burst,
    "gfsk_hop": _gen_gfsk_hop,
}


# ---------------------------------------------------------------- 损伤（MenSAD segment 口径）
def _resample_ppm(x: np.ndarray, ppm: float) -> np.ndarray:
    """时钟 ppm：按 1+ppm*1e-6 的时间轴线性插值重采样（旧版接口保留）。"""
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
    """带内噪声：噪声只落在信号占用带 ±bw/2 内（与 MenSAD 生成器口径一致）。"""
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


def _impair_and_noise(rng: np.random.Generator, base: np.ndarray, fs: float, fc: float,
                      dur: float, bw_hz: float, snr_db: float) -> tuple[np.ndarray, dict]:
    """按 MenSAD segment() 顺序施加：ppm 重采样、Wiener 相位噪声+CFO、IQ 失衡、带内噪声、电平。"""
    n = int(round(fs * dur))
    base = np.asarray(base, np.complex64)
    if len(base) < n + 2:
        base = np.concatenate([base, np.zeros(n + 2 - len(base), np.complex64)])
    ppm = float(rng.uniform(-5.0, 5.0))
    cfo = float(rng.uniform(-10.0, 10.0) * fc / 1e6)
    gain = float(rng.uniform(-0.5, 0.5))
    phase_deg = float(rng.uniform(-3.0, 3.0))
    t = np.arange(n, dtype=np.float64)
    pos = 40.0 + t * (1.0 + ppm * 1e-6)
    j = pos.astype(np.int64)
    frac = (pos - j).astype(np.float32)
    x = (base[j] * (1 - frac) + base[j + 1] * frac).astype(np.complex64)
    diffusion = 2.0 * (2.0 * np.pi * 10000.0) ** 2 * (10.0 ** (PHASE_DENSITY / 10.0))
    theta = (np.cumsum(rng.normal(0.0, np.sqrt(diffusion / fs), n))
             + TWO_PI * cfo * t / fs + rng.uniform(-np.pi, np.pi))
    x = (x * np.exp(1j * theta)).astype(np.complex64)
    x = ((10.0 ** (gain / 20.0)) * x.real
         + 1j * np.exp(1j * np.deg2rad(phase_deg)) * x.imag).astype(np.complex64)
    freq = np.fft.fftfreq(n, 1.0 / fs)
    mask = np.abs(freq - cfo) <= (float(bw_hz) / 2.0)
    if not np.any(mask):
        mask = np.ones(n, bool)
    spectrum = np.fft.fft(x)
    ps = float(np.vdot(spectrum[mask], spectrum[mask]).real)
    noise_freq = np.zeros(n, np.complex64)
    k = int(mask.sum())
    noise_freq[mask] = ((rng.standard_normal(k) + 1j * rng.standard_normal(k)) / np.sqrt(2.0)).astype(np.complex64)
    pn = float(np.vdot(noise_freq, noise_freq).real)
    if ps > 0 and pn > 0:
        noise_freq *= np.sqrt(ps / (pn * 10.0 ** (snr_db / 10.0)))
        mix = x + np.fft.ifft(noise_freq)
    else:
        mix = x.astype(np.complex128)
    target = float(rng.uniform(-20.0, 0.0))
    p = float(np.mean(np.abs(mix) ** 2))
    if p > 0:
        mix = mix * (10.0 ** (target / 20.0) / np.sqrt(p))
    info = dict(
        ppm=ppm, cfo_hz=cfo, iq_gain_imb_db=gain, iq_phase_imb_deg=phase_deg,
        level_dbfs_rms=target, phase_noise_dbc_hz=PHASE_DENSITY,
        phase_noise_offset_hz=10000.0, snr_applicable=True,
        noise_location="in-band after signal impairments",
    )
    return mix.astype(np.complex128, copy=False), info


# ---------------------------------------------------------------- 入口
def make_record(family: str, snr_db: float, rng: np.random.Generator,
                dur: float | None = None, fs: float | None = None,
                impairments: bool = True) -> dict:
    """生成一条记录（含损伤与噪声）。返回 meta + iq。"""
    family = ALIASES.get(family, family)
    if family not in ALL_SPECS:
        raise KeyError(f"unknown family {family}")
    spec = ALL_SPECS[family]
    dur = float(dur if dur is not None else spec["dur"])
    fc = _rand_fc(rng, spec)

    if family == "noise":
        fs = float(fs if fs is not None else spec["fs"])
        n = int(round(fs * dur))
        x = ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.0)).astype(np.complex64)
        target = float(rng.uniform(-20.0, 0.0))
        p = float(np.mean(np.abs(x) ** 2))
        if p > 0:
            x = x * (10.0 ** (target / 20.0) / np.sqrt(p))
        params = dict(
            model="complex Gaussian receiver noise", bw_hz=float(fs),
            measured_snr_db=None, snr_applicable=False,
            noise_location="receiver output", level_dbfs_rms=target,
        )
        return dict(
            iq=x.astype(np.complex128, copy=False), fs_hz=float(fs), fc_hz=fc, dur_s=dur,
            snr_db=float(snr_db), family=family, label=spec["label"],
            name_zh=spec["name_zh"], params=params, bw_hz=float(fs),
        )

    if family == "starlink":
        layout = _starlink_layout(rng, fs)
        fs = layout[0]
        base, params = _gen_starlink(rng, dur, spec, layout)
    else:
        fsv = spec["fs"]
        if fs is None:
            fs = float(fsv[int(rng.integers(0, len(fsv)))] if isinstance(fsv, (tuple, list)) else fsv)
        else:
            fs = float(fs)
        base, params = _GEN[family](rng, fs, dur, spec)

    params = dict(params)
    if "bw_hz" not in params:
        bwv = spec.get("bw_hz", fs * 0.5)
        params["bw_hz"] = float(bwv[1] if isinstance(bwv, (tuple, list)) else bwv)
    bw = max(1e3, float(params["bw_hz"]))

    if impairments:
        iq, info = _impair_and_noise(rng, base, fs, fc, dur, bw, float(snr_db))
        params.update(info)
    else:
        n = int(round(fs * dur))
        iq = np.asarray(base, np.complex128)[:n]

    return dict(
        iq=iq, fs_hz=float(fs), fc_hz=float(fc), dur_s=dur,
        snr_db=float(snr_db), family=family, label=spec["label"],
        name_zh=spec["name_zh"], params=params, bw_hz=float(bw),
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
