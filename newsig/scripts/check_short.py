"""Independent complex white noise controls for the short-input evidence guard."""
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ..hv9.clean import load_clean, short_score


def main():
    seed = 20261224
    rng = np.random.default_rng(seed)
    n, samples, fs = 512, 320000, 240e6
    an = load_clean()
    passed = evaluated = accepted = 0
    with threadpool_limits(limits=1):
        for i in range(n):
            iq = (rng.normal(size=samples)+1j*rng.normal(size=samples))*10**rng.uniform(-2, 1)
            score = short_score(iq)
            passed += int(score >= 1)
            # A vetoed sample cannot be auto-accepted. Exercise the entire pipeline
            # on the first 32 samples and all samples that clear the guard.
            if i < 32 or score >= 1:
                out = an.analyze(iq, fs)
                evaluated += 1
                accepted += int(out["is_high_value"])
    result = dict(seed=seed, n=n, samples=samples, fs=fs, passed_guard=passed,
                  full_inferences=evaluated, auto_accepted=accepted)
    print(result)
    Path("reports/cleaning_noise.json").write_text(json.dumps(result, indent=2), "utf-8")


if __name__ == "__main__":
    main()
