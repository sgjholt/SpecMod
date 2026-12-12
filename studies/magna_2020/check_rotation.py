"""Rotation to radial and transverse, end to end, on the shipped PNR event.

    uv run python -W ignore studies/magna_2020/check_rotation.py

Checks the chain the Magna plan's step 4 uses: ``with_distance`` sets each
trace's back azimuth, ObsPy's ``rotate("NE->RT")`` reads it, and the
transverse is then windowed and transformed like any other channel. Prints
what it finds; the plan quotes these lines.

The PNR inventory has no channel azimuths, so ``rotate("->ZNE")`` cannot be
checked here. The pilot runs this against Magna's own inventory, which has
them.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import obspy

import specmod.preprocess as pre
from specmod.datasets import PNR_2019
from specmod.pipeline import spectrum_set_from_streams


def main() -> None:
    event, paths = PNR_2019, PNR_2019.directory(Path.cwd())
    warnings.simplefilter("ignore")
    inventory = obspy.read_inventory(str(paths.inventory))
    stream = obspy.read(paths.waveform_glob("*HH[ENZ]*"))
    stream = pre.with_distance(
        stream,
        event.latitude,
        event.longitude,
        event.depth_km,
        obspy.UTCDateTime(event.origin),
        inventory=inventory,
        dtype="mseed",
    )
    stream.remove_response(inventory, output="VEL")

    horizontals = stream.select(channel="HH[EN]").copy()
    rotated = horizontals.copy()
    rotated.rotate("NE->RT")  # each trace's back azimuth, from with_distance
    channels = sorted({tr.stats.channel for tr in rotated})
    print(f"{len(horizontals)} horizontals -> {len(rotated)} traces, {channels}")

    station = horizontals[0].stats.station
    one = horizontals.select(station=station).copy()
    explicit = one.copy()
    explicit.rotate("NE->RT", back_azimuth=one[0].stats.back_azimuth)
    same = np.allclose(
        rotated.select(station=station, channel="HHT")[0].data,
        explicit.select(channel="HHT")[0].data,
    )
    print(f"{station}: rotating by each trace's back azimuth = explicit: {same}")

    n = one.select(channel="HHN")[0].data
    e = one.select(channel="HHE")[0].data
    r = explicit.select(channel="HHR")[0].data
    t = explicit.select(channel="HHT")[0].data
    conserved = np.isclose((n**2 + e**2).sum(), (r**2 + t**2).sum())
    print(f"N^2 + E^2 = R^2 + T^2: {conserved}")

    azimuths = {
        channel.azimuth
        for network in inventory
        for site in network
        for channel in site
        if channel.code in ("HHE", "HHN")
    }
    print(f"inventory azimuths of HHE/HHN: {sorted(map(str, azimuths))}")

    transverse = pre.with_picks(rotated.select(channel="HHT"), str(paths.picks_file()))
    transverse = obspy.Stream([tr for tr in transverse if "s_time" in tr.stats])
    signal = pre.s_window(transverse)
    noise = pre.get_noise_p(transverse, signal)
    spectra = spectrum_set_from_streams(signal=signal, noise=noise, event="pnr")
    print(f"transverse: {len(spectra)} pairs, {len(spectra.passing())} pass")


if __name__ == "__main__":
    main()
