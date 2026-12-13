"""The medium at each Magna event's source, for its moment and Mw.

The paper takes the shear-wave velocity and density in its moment equation
from the Western-US model of Herrmann *et al.* (2011) at each event's source
depth. ``model/WUS.model96`` is that model as SLU publishes it; its README
says where it came from. An event without a catalogue depth falls back to
the constants of the April 2020 draft and of ``brune_fit.py``, rho = 2800
kg/m^3 and beta = 3500 m/s. Every event in ``CombinedCatalogFinal.csv`` has a
depth, so the fallback is never used for the paper's catalogue.

The other constants are the paper's: ``R_0 = 1000 m``, ``F = 2`` and
``Theta = 0.55``, which are :class:`~specmod.magnitude.MediumConstants`'s
defaults.

    from medium import event_magnitude
    event = event_magnitude(staged, depth_km=11.9, spreading=g_of_r,
                            station_corrections=s_j)
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any

from specmod import magnitude
from specmod.magnitude import LayeredMedium, MediumConstants, MomentMagnitude
from specmod.spreading import SpreadingModel

#: The WUS model, as read from the moment-tensor page of the Magna mainshock.
WUS_MODEL = Path(__file__).resolve().parent / "model" / "WUS.model96"

#: For an event with no catalogue depth.
FALLBACK = MediumConstants(density=2800.0, velocity=3500.0)

#: Herrmann, Benz and Ammon (2011), the paper's source for V_S and rho.
CITATION = (
    "Herrmann, R. B., H. Benz, and C. J. Ammon (2011). Monitoring the "
    "earthquake source process in North America, Bull. Seismol. Soc. Am. "
    "101, 2609-2625, doi: 10.1785/0120110095"
)


@cache
def wus() -> LayeredMedium:
    """The Western-US layered model, read once."""
    return LayeredMedium.from_model96(WUS_MODEL, name="WUS")


def constants_at(depth_km: float | None) -> MediumConstants:
    """The constants the paper uses for a source at ``depth_km``."""
    constants, _ = magnitude.source_constants(wus(), depth_km, fallback=FALLBACK)
    return constants


def event_magnitude(
    staged: Any,
    *,
    depth_km: float | None,
    spreading: SpreadingModel | None = None,
    station_corrections: Mapping[str, float] | None = None,
) -> MomentMagnitude:
    """Event Mw as the paper computes it: the median over every station.

    The medium is WUS at ``depth_km``, or :data:`FALLBACK` without one. No
    outlier rejection and no station minimum: the catalogue reports events
    from one station.
    """
    return magnitude.event_magnitude(
        staged,
        constants=FALLBACK,
        medium=wus(),
        source_depth_km=depth_km,
        spreading=spreading,
        distance_measure="rhyp",
        statistic="median",
        outlier_sigma=0,
        min_stations=1,
        station_corrections=station_corrections,
    )
