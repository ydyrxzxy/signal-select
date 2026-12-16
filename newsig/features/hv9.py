"""hv9 口径特征（v0.3）：9 族高价值信号识别用特征向量。

与 civil 口径（39 维）相比，hv9 增加：
  * 元数据：fs / fc（《数据生成要求》把频段与采样率列为族定义的组成部分）；
  * 稳健谱特征：谱线集中度、噪声底之上超额带宽/超额 SNR、p10/p90 占据特征
    （不依赖 -20 dB 主带；低 SNR 下窄带 b95 会饱和到 0.94 fs，故新增稳健量）；
  * 脉冲包络：块能量统计、脉冲个数/脉宽/PRI/占空、包络谱峰（雷达脉冲与 PRI）；
  * STFT 时频/跳频：TF 熵/集中度/通量/活跃度、跳频速率、跳数、驻留抖动
    （Link 16 与 HaveQuick 的跳速差一个量级）；
  * 梳状 CP 证据（复用 features/comb.py，Starlink OFDM CP）；
  * 谱宏特征（复用 features/spectrum.py 的 18 维，同一份 Welch PSD 计算）。
  * 调制阶数/谱峰结构（v0.4 起）：c2/c4 累积量区分 BPSK / QPSK / 2FSK，
    平滑 PSD 的次峰间距/比值区分 2FSK 双音与 QPSK 单主瓣
    （配合协议仿真数据，解决高带 Link4A 与 Link22 仅凭 82 维无法区分的问题）。

所有特征对短记录（≥0.1 ms）与 fs 缺失容错；fc 缺失时 fc_mhz=-1、has_fc=0，
由规则层与模型其余特征兜底。
"""
from __future__ import annotations

import numpy as np

from . import comb as comb_mod
from . import spectrum as spec_mod

_EPS = 1e-30

META_KEYS = ["fs_mhz", "log_fs", "fc_mhz", "has_fc"]

SPECTRUM_KEYS = [
    "b20_hz", "b95_hz", "b99_hz", "bw_band_hz",
    "b20_frac", "b95_frac", "b99_frac", "bw_band_frac",
    "flatness", "entropy", "pmr_db", "n_peaks",
    "snr_est_db", "duty", "env_cv", "env_kurt",
    "floor_db", "total_pow_db",
]

PSD_KEYS = [
    "psd_med_db", "psd_p10_p50_db", "psd_p90_p50_db", "psd_p99_p50_db",
    "psd_max_p50_db", "psd_p90_p10_db", "psd_p95_p05_db", "psd_p80_p20_db",
    "psd_excess_frac", "psd_excess_snr_db", "psd_bw95_hz", "psd_bw50_hz",
    "psd_excess_bins_frac", "psd_line_conc", "psd_top3_conc",
    "psd_excess_w_frac", "psd_excess_w_snr_db", "psd_occ15_frac", "psd_occ30_frac",
    "psd_peak_off_hz", "psd_centroid_hz",
]

ENV_KEYS = [
    "env_blk_cv", "env_blk_kurt", "env_blk_peak", "env_blk_p99", "env_blk_duty",
    "pulse_n", "pulse_w_med_ms", "pulse_w_cv", "pulse_pri_med_ms", "pulse_pri_cv",
    "pulse_duty", "env_spec_peak_hz", "env_spec_peak_db",
]

TF_KEYS = [
    "tf_entropy", "tf_max_frac", "tf_flux", "tf_p99_p50_db", "tf_occ_frac",
    "tf_active_frac", "hop_rate_hz", "hop_n_chan", "hop_jump_frac",
    "hop_dwell_cv", "dom_bin_std", "dom_bin_range",
]

COMB_KEYS = [
    "comb_ok", "comb_sig", "comb_sig1", "comb_conc", "comb_k", "comb_good",
    "comb_u_us", "comb_scs_khz", "comb_peak", "comb_kflat",
    "comb_sig_min", "comb_sig_med", "comb_sig_max", "comb_sig_top3",
]

MOD_KEYS = [
    "mod_c2", "mod_c4",
    "mod_peak_sep_frac", "mod_peak_sep_hz", "mod_peak2_ratio", "mod_peak_off_frac",
]

FEATURE_NAMES = (META_KEYS + SPECTRUM_KEYS + PSD_KEYS + ENV_KEYS + TF_KEYS + COMB_KEYS
                 + MOD_KEYS)


# --------------------------------------------------------------------------- 辅助
def _db(x: float, ref: float = 1.0) -> float:
    return float(10.0 * np.log10(max(float(x), _EPS) / max(float(ref), _EPS)))


def _psd_features(f: np.ndarray, p: np.ndarray) -> dict:
    """稳健谱特征：中位数噪声底、超额分布、双底（median/p10）占据。"""
    n = len(p)
    med = max(float(np.median(p)), _EPS)
    q05, q10, q20, q80, q90, q95, q99 = (float(v) for v in np.percentile(p, [5, 10, 20, 80, 90, 95, 99]))
    psum = max(float(p.sum()), _EPS)
    df = float(abs(f[1] - f[0])) if n > 1 else 1.0

    out: dict[str, float] = {
        "psd_med_db": _db(med),
        "psd_p10_p50_db": _db(q10, med),
        "psd_p90_p50_db": _db(q90, med),
        "psd_p99_p50_db": _db(q99, med),
        "psd_max_p50_db": _db(float(p.max()), med),
        "psd_p90_p10_db": _db(q90, q10),
        "psd_p95_p05_db": _db(q95, q05),
        "psd_p80_p20_db": _db(q80, q20),
    }

    # 以中位数为底的超额分布（窄带：中位数=噪声；宽带全带占据时超额趋 0，
    # 此时由下面的 p10 底特征兜底）。
    pos = np.clip(p - med, 0.0, None)
    pos_sum = float(pos.sum())
    out["psd_excess_frac"] = pos_sum / psum
    out["psd_excess_snr_db"] = _db(pos_sum, med * n)

    def _width(frac: float) -> float:
        tot = float(pos.sum())
        if tot <= 0:
            return 0.0
        k = int(np.argmax(pos))
        target = frac * tot
        acc = float(pos[k])
        l = r = k
        while acc < target and (l > 0 or r < n - 1):
            gl = float(pos[l - 1]) if l > 0 else -1.0
            gr = float(pos[r + 1]) if r < n - 1 else -1.0
            if gr >= gl:
                r += 1
                acc += float(pos[r])
            else:
                l -= 1
                acc += float(pos[l])
        return float(r - l) * df

    out["psd_bw95_hz"] = _width(0.95)
    out["psd_bw50_hz"] = _width(0.50)
    out["psd_excess_bins_frac"] = float(np.mean(p > 2.0 * med))
    out["psd_line_conc"] = float(pos.max() / max(pos_sum, _EPS))
    top3 = np.partition(pos, -3)[-3:].sum() if n >= 3 else pos_sum
    out["psd_top3_conc"] = float(top3 / max(pos_sum, _EPS))

    # 以 p10 为底的占据特征：对宽带族（Starlink 保护带 / SPY 频带占据）低 SNR 敏感；
    # 纯噪声 p10≈0.7×中位数，超额比约 -4 dB；被占带 signal/noise 越低越接近 -15 dB。
    fl = max(q10, _EPS)
    posw = np.clip(p - fl, 0.0, None)
    sumw = float(posw.sum())
    out["psd_excess_w_frac"] = sumw / psum
    out["psd_excess_w_snr_db"] = _db(sumw, fl * n)
    out["psd_occ15_frac"] = float(np.mean(p > 1.15 * fl))
    out["psd_occ30_frac"] = float(np.mean(p > 1.30 * fl))
    # 谱峰位置与功率加权谱心（Hz，相对基带中心）：纯音/单音干扰偏到 ±0.1 fs，
    # FM/窄带数字/脉冲族集中在 0 附近；供 entel_fm↔ordinary_tone 等区分使用。
    out["psd_peak_off_hz"] = float(abs(f[int(np.argmax(p))]))
    out["psd_centroid_hz"] = float((p * f).sum() / psum)
    return out


def _envelope_features(x: np.ndarray, fs: float) -> dict:
    """块能量脉冲特征 + 包络谱峰（PRI / 包络周期）。"""
    n = len(x)
    out: dict[str, float] = {}
    nb = int(min(4096, max(256, 2 ** int(np.floor(np.log2(max(64, n // 128)))))))
    nb = int(min(nb, max(1, n)))
    b = max(1, n // nb)
    e = np.mean(np.abs(x[: nb * b]).reshape(nb, b) ** 2, axis=1)
    em = float(e.mean()) or 1.0
    floor_e = max(float(np.median(e)), _EPS)
    d = max(float(np.percentile(e, 99)), _EPS)

    out["env_blk_cv"] = float(e.std() / em)
    out["env_blk_kurt"] = float(np.mean((e / em) ** 2))
    out["env_blk_peak"] = float(e.max() / floor_e)
    out["env_blk_p99"] = float(d / floor_e)

    thr = 1.15 * floor_e
    above = e > thr
    out["env_blk_duty"] = float(np.mean(above))
    idx = np.flatnonzero(above)
    n_pulse = 0
    w_med = w_cv = pri_med = pri_cv = 0.0
    duty = 0.0
    if len(idx):
        splits = np.flatnonzero(np.diff(idx) > 1)
        starts = np.r_[idx[0], idx[splits + 1]]
        ends = np.r_[idx[splits], idx[-1]]
        widths = (ends - starts + 1).astype(np.float64)
        keep = widths >= 2  # 单块尖峰视为噪声起伏
        widths = widths[keep]
        starts = starts[keep]
        ends = ends[keep]
        if len(widths):
            n_pulse = int(len(widths))
            block_s = b / float(fs)
            w_ms = widths * block_s * 1e3
            w_med = float(np.median(w_ms))
            w_cv = float(w_ms.std() / max(w_ms.mean(), _EPS))
            duty = float(np.sum(widths) / nb)
            if len(starts) >= 2:
                gaps = (starts[1:] - ends[:-1]).astype(np.float64) * block_s * 1e3
                if len(gaps):
                    pri_med = float(np.median(gaps + w_ms[: len(gaps)]))
                    pri_cv = float((gaps + w_ms[: len(gaps)]).std() / max((gaps + w_ms[: len(gaps)]).mean(), _EPS))
    out["pulse_n"] = float(n_pulse)
    out["pulse_w_med_ms"] = w_med
    out["pulse_w_cv"] = w_cv
    out["pulse_pri_med_ms"] = pri_med
    out["pulse_pri_cv"] = pri_cv
    out["pulse_duty"] = duty

    # 包络谱：块能量去均值后的 |FFT|²；PRI 线对应强峰。
    en = e - e.mean()
    if nb >= 8:
        f_env = np.fft.rfftfreq(nb, d=b / float(fs))
        pe = np.abs(np.fft.rfft(en)) ** 2
        pe[0] = 0.0
        k = int(np.argmax(pe))
        med_pe = max(float(np.median(pe[1:])), _EPS)
        out["env_spec_peak_hz"] = float(f_env[k])
        out["env_spec_peak_db"] = _db(float(pe[k]), med_pe * len(pe))
    else:
        out["env_spec_peak_hz"] = 0.0
        out["env_spec_peak_db"] = 0.0
    return out


def _tf_features(x: np.ndarray, fs: float) -> dict:
    """STFT 时频特征：TF 熵/集中度/通量、跳频速率/跳数/驻留抖动。"""
    n = len(x)
    nfft = 256
    hop = 128 if n <= 600_000 else 256
    if n < nfft:
        x = np.pad(x, (0, nfft - n))
        n = len(x)
    nfr = 1 + (n - nfft) // hop
    idx = np.arange(0, nfft)[None, :] + hop * np.arange(nfr)[:, None]
    win = np.hanning(nfft).astype(np.float64)
    xf = x[idx] * win
    S = np.abs(np.fft.fft(xf, axis=1)) ** 2  # (nfr, nfft) 复数 IQ：全带双边谱
    S = np.fft.fftshift(S, axes=1)
    tot = max(float(S.sum()), _EPS)
    out: dict[str, float] = {}

    q = S.ravel() / tot
    out["tf_entropy"] = float(-(q * np.log(q + 1e-30)).sum() / np.log(max(S.size, 2)))
    out["tf_max_frac"] = float(S.max() / tot)
    med_cell = max(float(np.median(S)), _EPS)
    out["tf_p99_p50_db"] = _db(float(np.percentile(S, 99)), med_cell)
    out["tf_occ_frac"] = float(np.mean(S > 2.0 * med_cell))
    if nfr >= 2:
        Pn = S / (S.sum(axis=1, keepdims=True) + _EPS)
        out["tf_flux"] = float(np.abs(np.diff(Pn, axis=0)).sum(axis=1).mean())
    else:
        out["tf_flux"] = 0.0

    # 活跃帧用“帧内谱峰”判定：连续信号（FH/窄带/FM/OFDM）每帧都有明显谱峰，
    # 脉冲族只有脉冲覆盖的帧有峰；帧总能量对连续信号几乎恒定，无法判活跃。
    pk = S.max(axis=1)
    med_pk = max(float(np.median(pk)), _EPS)
    act = pk > 2.5 * med_pk
    out["tf_active_frac"] = float(np.mean(act))
    if int(act.sum()) < 3:
        act = np.ones(nfr, dtype=bool)
        out["tf_active_frac"] = 1.0

    # 帧内稳健中心频率（fs 归一化，[-0.5, 0.5)）：取谱峰邻域 ±3 频点的质心
    # （覆盖 Hann 主瓣泄漏），不被远端噪声频点拉偏；跳频/扫频表现为帧间质心跳变。
    grid = (np.arange(nfft, dtype=np.float64) - nfft / 2.0) / float(nfft)
    kpk = np.argmax(S, axis=1)
    offs = np.arange(-3, 4)
    kk = np.clip(kpk[:, None] + offs[None, :], 0, nfft - 1)
    val = np.take_along_axis(S, kk, axis=1)
    vmax = val.max(axis=1, keepdims=True)
    val = np.where(val >= 0.05 * vmax, val, 0.0)
    cc = (val * grid[kk]).sum(axis=1) / (val.sum(axis=1) + _EPS)

    frame_dt = hop / float(fs)
    n_act = int(act.sum())
    act_time = max(n_act * frame_dt, 1e-9)
    jump_thr = max(0.004, 2.0 / nfft)  # 跳变阈值：0.4% fs（≥ 2 个频点）
    d = np.diff(cc)
    act2 = act[1:] & act[:-1]
    jumps = (np.abs(d) > jump_thr) & act2
    out["hop_rate_hz"] = float(jumps.sum() / act_time)
    out["hop_jump_frac"] = float(jumps.sum() / max(int(act2.sum()), 1))
    chan = np.round(cc * 64.0).astype(np.int64)
    chan_act = chan[act]
    out["hop_n_chan"] = float(len(np.unique(chan_act)))
    runs: list[int] = []
    if len(chan_act):
        split = np.flatnonzero(np.diff(chan_act) != 0)
        st = np.r_[0, split + 1]
        en = np.r_[split, len(chan_act) - 1]
        runs = (en - st + 1).astype(np.float64).tolist()
    if len(runs) >= 2:
        ra = np.asarray(runs)
        out["hop_dwell_cv"] = float(ra.std() / max(ra.mean(), _EPS))
    else:
        out["hop_dwell_cv"] = 0.0
    cc_act = cc[act]
    out["dom_bin_std"] = float(cc_act.std()) if len(cc_act) > 1 else 0.0
    out["dom_bin_range"] = float(cc_act.max() - cc_act.min()) if len(cc_act) else 0.0
    return out


def _mod_features(x: np.ndarray, fs: float, f: np.ndarray, p: np.ndarray) -> dict:
    """调制/谱峰结构特征（v0.4，6 维）：瞬时统计 c2/c4 + 平滑 PSD 双峰结构。

    * ``mod_c2 = |E[x²]| / E[|x|²]``：BPSK≈1；QPSK / 2FSK / FM / OFDM ≈0；
    * ``mod_c4 = |E[x⁴]| / E[|x|²]²``：BPSK≈1、QPSK≈1、2FSK/FM/OFDM ≈0；
      (c2, c4) 三元组把 BPSK / QPSK / 2FSK 分开；
    * 平滑 PSD 主峰之外（±6 bin）的次峰：2FSK 有对称双音（sep≈音间隔）、
      QPSK/BPSK 单主瓣（次峰远且低）；``mod_peak_off_frac`` 为峰值偏离基带的程度。
    """
    x = np.asarray(x, dtype=np.complex128).reshape(-1)
    m = max(float(np.mean(np.abs(x) ** 2)), _EPS)
    out: dict[str, float] = {
        "mod_c2": float(abs(np.mean(x * x)) / m),
        "mod_c4": float(abs(np.mean(x ** 4)) / (m * m)),
    }
    n = len(p)
    if n >= 8:
        k = np.ones(5, np.float64) / 5.0
        sm = np.convolve(p.astype(np.float64), k, mode="same")
        i0 = int(np.argmax(sm))
        mask = np.abs(np.arange(n) - i0) > 6
        if bool(mask.any()):
            j = int(np.argmax(np.where(mask, sm, -1.0)))
            sep = abs(float(f[j] - f[i0]))
            ratio = float(sm[j] / max(float(sm[i0]), _EPS))
        else:
            sep = 0.0
            ratio = 0.0
        out["mod_peak_sep_frac"] = float(sep / max(float(fs), 1e-9))
        out["mod_peak_sep_hz"] = float(sep)
        out["mod_peak2_ratio"] = float(ratio)
        out["mod_peak_off_frac"] = float(abs(float(f[i0])) / max(float(fs), 1e-9))
    else:
        for key in ("mod_peak_sep_frac", "mod_peak_sep_hz", "mod_peak2_ratio", "mod_peak_off_frac"):
            out[key] = 0.0
    return out


def extract_hv9(iq: np.ndarray, fs: float, fc_hz: float | None = None, *,
                with_comb: bool = True) -> dict:
    """提取 hv9 特征，返回 {'feats': dict, 'parts': {...}}。"""
    x = np.asarray(iq, dtype=np.complex128).reshape(-1)
    fs = float(fs)
    if fs <= 0:
        raise ValueError("fs must be positive")
    f, p = spec_mod.welch_psd(x, fs)
    sp = spec_mod.spectrum_features_from_psd(f, p, x, fs)

    feats: dict[str, float] = {
        "fs_mhz": fs / 1e6,
        "log_fs": float(np.log10(fs)),
        "fc_mhz": (float(fc_hz) / 1e6) if fc_hz is not None else -1.0,
        "has_fc": 1.0 if fc_hz is not None else 0.0,
    }
    for k in SPECTRUM_KEYS:
        feats[k] = float(sp[k])
    feats.update(_psd_features(f, p))
    feats.update(_envelope_features(x, fs))
    feats.update(_tf_features(x, fs))
    feats.update(_mod_features(x, fs, f, p))

    cb = comb_mod.scan(x, fs, with_alt=False) if with_comb else {"ok": False}
    feats["comb_ok"] = 1.0 if cb.get("ok") else 0.0
    for k in COMB_KEYS[1:]:
        src = k[len("comb_"):]
        feats[k] = float(cb.get(src, 0.0)) if cb.get("ok") else 0.0

    for k in FEATURE_NAMES:
        v = float(feats.get(k, 0.0))
        if not np.isfinite(v):
            v = 0.0
        feats[k] = v
    return {"feats": feats, "parts": {"spectrum": sp, "comb": cb, "n": len(x), "fs_hz": fs, "fc_hz": fc_hz}}


def vector(feats: dict) -> np.ndarray:
    return np.asarray([float(feats.get(k, 0.0)) for k in FEATURE_NAMES], np.float64)
