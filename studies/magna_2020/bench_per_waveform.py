"""Per-waveform cost of the Magna study settings: two transforms, a compare, a fit.

Synthetic 20 s windows at 100 Hz, the paper's window length and the UU sample
rate, with one BLAS thread so the figure is per core. Response removal, window
cutting and file I/O are not included; ``bench_response.py`` times the first.

    uv run python studies/magna_2020/bench_per_waveform.py 500

The SNR settings are the study file's ``[snr]`` and ``[smoothing]`` values,
except ``assert_bandwidths`` and ``bands``: ``SpectrumPair.compare`` does not
take them, because nothing applies the three-band gate yet (gap G1 in
``docs/notes/magna-reproduction.md``).
"""

from __future__ import annotations

import os
import sys
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np  # noqa: E402  (after the thread pins, on purpose)

from specmod.api import compare_spectra, estimate_spectrum, fit_spectrum  # noqa: E402

FS = 100.0
SECONDS = 20.0
MULTITAPER = {
    "estimator": "multitaper",
    "time_bandwidth": 3.0,
    "n_tapers": 5,
    "adaptive": True,
    "normalize_to_variance": True,
}
SNR = {
    "threshold": 3.0,
    "f_min": 0.001,
    "f_max": 200.0,
    "n_bins": 151,
    "rotate_noise": True,
    "noise_model": "boost",
    "resolution_floor": False,
}


def main(count: int) -> None:
    rng = np.random.default_rng(0)
    n = int(FS * SECONDS)
    t = np.arange(n) / FS
    dt = 1 / FS

    def record(fc: float) -> np.ndarray:
        # A band-limited pulse in noise: enough structure for the fit to work.
        shifted = t - 5.0
        pulse = np.exp(-((shifted * fc) ** 2)) * np.sin(2 * np.pi * fc * shifted)
        return pulse * 1e-5 + rng.normal(0, 1e-8, n)

    spent = {"transform": 0.0, "compare": 0.0, "fit": 0.0}
    fitted = 0
    start = time.perf_counter()
    for i in range(count):
        a = time.perf_counter()
        signal = estimate_spectrum(record(rng.uniform(1, 10)), dt, **MULTITAPER)
        noise = estimate_spectrum(rng.normal(0, 1e-8, n), dt, **MULTITAPER)
        b = time.perf_counter()
        pair = compare_spectra(signal, noise, **SNR)
        c = time.perf_counter()
        fit_spectrum(pair, id=str(i), method="powell")
        fitted += 1
        d = time.perf_counter()
        spent["transform"] += b - a
        spent["compare"] += c - b
        spent["fit"] += d - c
    total = time.perf_counter() - start

    print(f"{count} waveforms, {fitted} fitted, {total:.2f} s, {count / total:.2f}/s")
    for stage, seconds in spent.items():
        print(f"  {stage:9s} {1000 * seconds / count:7.2f} ms/waveform")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
