"""Per-channel cost of response removal on a 360 s record, the Magna fetch window.

Real StationXML responses from the shipped PNR event, applied to synthetic 360 s
records at each channel's own rate, with one BLAS thread. Channels whose
response epoch ends inside the lengthened record are skipped.

    uv run python -W ignore studies/magna_2020/bench_response.py
"""

from __future__ import annotations

import os
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np  # noqa: E402  (after the thread pins, on purpose)
from obspy import Stream, read, read_inventory  # noqa: E402

EVENT = "tutorial/data/events/20190826T073047.000000Z"
SECONDS = 360
REPEATS = 5


def main() -> None:
    inventory = read_inventory(f"{EVENT}/stations/inventory.xml")
    rng = np.random.default_rng(0)
    records = Stream()
    for trace in read(f"{EVENT}/waveforms/*"):
        long = trace.copy()
        samples = int(SECONDS * long.stats.sampling_rate)
        long.data = rng.integers(-(2**15), 2**15, samples).astype(np.int32)
        try:
            long.copy().remove_response(inventory, output="VEL")
        except ValueError:
            continue
        records.append(long)

    start = time.perf_counter()
    for _ in range(REPEATS):
        stream = records.copy()
        stream.detrend("demean")
        stream.taper(0.05)
        stream.remove_response(inventory, output="VEL", pre_filt=[0.05, 0.1, 40, 45])
    elapsed = time.perf_counter() - start

    count = REPEATS * len(records)
    rates = sorted({trace.stats.sampling_rate for trace in records})
    print(f"{count} records, {1000 * elapsed / count:.2f} ms each, rates {rates} Hz")


if __name__ == "__main__":
    main()
