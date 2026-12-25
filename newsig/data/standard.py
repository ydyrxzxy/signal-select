"""Paired synthetic IQ for the high-SNR binary screening experiment."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from . import gen_hv9 as gen
from ..features.hv9 import extract_hv9, vector

# Independent RNG streams. Validation and test include levels unseen in training.
SPLITS = {
    "train": (51001, (5, 8, 12, 20), 24),
    "validation": (52002, (5, 7, 15, 22), 6),
    "regression": (53003, (5, 6, 10, 18), 12),
    "test": (55005, (5, 6, 10, 18), 20),
}
specs = lru_cache(maxsize=1)(gen.load_specs)


def jobs(split):
    seed, levels, repeats = SPLITS[split]
    for i, family in enumerate(gen.HV9_FAMILIES):
        for snr in levels:
            for j in range(repeats):
                yield seed, i, family, snr, j


def _negative(fs, n, rng):
    # Match receiver settings, including inside target bands. Do not assign
    # a positive SNR to noise alone. Negative waveforms have their own data.
    choices = ["ordinary_fm", "ordinary_digital", "ordinary_tone"]
    if fs >= 20e6:
        choices.append("ordinary_ofdm")
    family = str(rng.choice(choices))
    if family == "ordinary_tone":
        x = np.exp(2j * np.pi * rng.uniform(-.35, .35) * np.arange(n))
    elif family == "ordinary_digital":
        x = gen._narrow_digital(n, fs, rng, rng.uniform(max(9600, fs / 128), fs / 4))
    else:
        x = gen._signal(family, n, fs, gen._sample_params(rng, specs()[family]), rng)
    return family, x


def pair(job):
    seed, i, family, snr, j = job
    rng = np.random.default_rng([seed, i, snr, j])
    spec = specs()[family]
    minimum = spec["fs_hz_min"]
    fs = float(rng.choice([minimum, minimum * 1.25, spec.get("fs_hz_preferred") or minimum]))
    fc = gen._fc(rng, spec)
    n = min(240000, round(fs * rng.uniform(.02, .04)))
    signal = gen._signal(family, n, fs, gen._sample_params(rng, spec), rng)
    for truth, x in ((family, signal), _negative(fs, n, rng)):
        # Random gain, phase and carrier offset. Scale finite realizations to
        # the specified power ratio, including at the 5 dB boundary.
        offset = rng.uniform(-.002, .002)
        x = gen._norm(x) * np.exp(1j * (rng.uniform(-np.pi, np.pi) + 2*np.pi*offset*np.arange(n)))
        noise = gen._norm(rng.normal(size=n) + 1j * rng.normal(size=n))
        iq = (x + noise * 10**(-snr / 20)) * 10**rng.uniform(-1, 1)
        yield truth, iq.astype(np.complex64), fs, fc


def _features(job):
    rows = []
    for truth, iq, fs, fc in pair(job):
        rows.append((truth, job[3], vector(extract_hv9(iq, fs, fc)["feats"])))
    seed, i, _, snr, j = job
    if seed == SPLITS["train"][0] and j % 6 == 0:
        rng = np.random.default_rng([seed, i, snr, j, 1])
        noise = rng.normal(size=iq.size) + 1j * rng.normal(size=iq.size)
        rows.append(("ordinary_noise", np.nan, vector(extract_hv9(noise, fs, fc)["feats"])))
    return rows


def _native(job):
    """Separate 20 ms reference distribution, using original receiver settings."""
    seed, i, family, snr, j = job
    rng = np.random.default_rng([seed, i, snr, j])
    spec = specs()[family]
    fs = spec.get("fs_hz_preferred") or spec["fs_hz_min"]
    fc = gen._fc(rng, spec)
    x = gen._signal(family, round(.02 * fs), fs, gen._sample_params(rng, spec), rng)
    iq = gen._add_noise(x, snr, rng)
    return [(family, snr, vector(extract_hv9(iq, fs, fc)["feats"]))]


def build(split, workers=4):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if split in ("native", "native_regression"):
            seed, repeats = (56006, 6) if split == "native" else (54004, 3)
            tasks = ((seed, i, family, snr, j)
                     for i, family in enumerate(gen.DEFAULT_FAMILIES) if family != "ordinary_noise"
                     for snr in SPLITS["test"][1] for j in range(repeats))
            groups = pool.map(_native, tasks)
        else:
            groups = pool.map(_features, jobs(split), chunksize=2)
        rows = [r for group in groups for r in group]
    y, snr, x = zip(*rows)
    return np.stack(x), np.array(y), np.array(snr)

