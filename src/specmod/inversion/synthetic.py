"""Synthetic plateau tables for testing an inversion set-up.

:func:`synthetic_plateaus` predicts each station's plateau from events of
known Mw, a :math:`G(R)`, site terms and the medium, and adds the errors a
spectral fit has: a reported standard error per plateau, different for each
fit, and scatter the fit does not report (radiation pattern, path). The
table has the columns :func:`~specmod.inversion.invert_plateau` reads by
default, so an inversion of it can be checked against the truth.

:func:`local_network` and :func:`regional_network` are two complete cases,
one at local and one at regional distances, used by the tests and the guide.
Their curves and numbers are made up for the purpose; they describe no real
region.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..magnitude import LayeredMedium, MediumConstants
from .geo import geodesic_distance_km

__all__ = [
    "Synthetic",
    "around",
    "local_network",
    "regional_network",
    "synthetic_plateaus",
]

Curve = Callable[[NDArray[np.float64]], NDArray[np.float64]]


@dataclass(frozen=True)
class Synthetic:
    """A synthetic case and its truth.

    ``table`` has one row per observation: ``event``, ``network``,
    ``station``, ``id`` (``NET.STA..HHZ``), ``depth_km``, ``repi`` and
    ``rhyp`` (km, ``repi`` along the WGS84 geodesic), ``llpsp`` (the
    observed ``log10`` plateau), ``llpsp-stderr`` (the fit's reported
    error, ``nan`` where the fit reported none) and ``phase`` when phases
    were asked for. ``events`` has ``event``, ``longitude``, ``latitude``,
    ``depth_km`` and ``mw``; ``stations`` has ``network``, ``station``,
    ``longitude``, ``latitude`` and ``correction`` (summing to zero).
    ``log10_g`` is the true curve, one per phase when there are phases.
    ``known_mw`` holds the events given as known.
    """

    table: Any
    events: Any
    stations: Any
    log10_g: Curve | Mapping[str, Curve]
    known_mw: dict[str, float]
    phase_offsets: Mapping[str, float] | None = None

    def true_log10_g(
        self, distance_km: ArrayLike, phase: str | None = None
    ) -> NDArray[np.float64]:
        """The true :math:`\\log_{10} G` at ``distance_km``, with the phase's
        offset added: the curve an inversion by phase recovers."""
        r = np.asarray(distance_km, dtype=np.float64)
        if isinstance(self.log10_g, Mapping):
            if phase is None:
                raise ValueError(f"name a phase: {sorted(self.log10_g)}")
            offset = 0.0 if self.phase_offsets is None else self.phase_offsets[phase]
            return self.log10_g[phase](r) + offset
        return self.log10_g(r)


def around(
    lon: float,
    lat: float,
    n: int,
    *,
    radius_km: float,
    rng: np.random.Generator,
    min_km: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``n`` points spread evenly over the area within ``radius_km`` (and
    beyond ``min_km``) of a point, along WGS84 geodesics."""
    import pyproj  # noqa: PLC0415

    geod = pyproj.Geod(ellps="WGS84")
    distance = np.sqrt(rng.uniform(min_km**2, radius_km**2, n)) * 1000.0
    azimuth = rng.uniform(-180.0, 180.0, n)
    lons, lats, _ = geod.fwd(np.full(n, lon), np.full(n, lat), azimuth, distance)
    return np.asarray(lons), np.asarray(lats)


def _log10_k(
    depth_km: NDArray[np.float64],
    constants: MediumConstants | None,
    medium: LayeredMedium | None,
) -> NDArray[np.float64]:
    from ..magnitude import source_constants  # noqa: PLC0415
    from .plateau import _log10_k as log10_k  # noqa: PLC0415

    if medium is None:
        return np.full(depth_km.size, log10_k(constants))
    return np.array(
        [
            log10_k(source_constants(medium, float(d), fallback=constants)[0])
            for d in depth_km
        ]
    )


def synthetic_plateaus(
    events: Any,
    stations: Any,
    log10_g: Curve | Mapping[str, Curve],
    *,
    constants: MediumConstants | None = None,
    medium: LayeredMedium | None = None,
    stderr_median: float = 0.05,
    stderr_spread: float = 0.6,
    scatter: float = 0.1,
    unreported: float = 0.0,
    detected: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.bool_]]
    | None = None,
    phase_offsets: Mapping[str, float] | None = None,
    seed: int | None = None,
) -> Any:
    """Plateaus for every event-station pair, with a fit's errors.

    ``events`` needs ``event``, ``longitude``, ``latitude``, ``depth_km`` and
    ``mw``; ``stations`` needs ``network``, ``station``, ``longitude``,
    ``latitude`` and ``correction``. Each plateau is

    ``log10 M0 - log10 K + g(R) + S_j + e + u``

    with ``R`` the hypocentral distance, ``e`` drawn from the reported error
    (log-normal about ``stderr_median``, ``stderr_spread`` the standard
    deviation of its natural log) and ``u`` unreported scatter of standard
    deviation ``scatter``. A fraction ``unreported`` of the rows has no
    reported error, as a Powell fit gives. ``detected(mw, rhyp)`` keeps only
    the pairs it is true for. With ``phase_offsets`` (phase to a constant
    added to its plateaus), each pair has one row per phase, and ``log10_g``
    maps each phase to its curve.
    """
    import pandas as pd  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    e = events.reset_index(drop=True)
    s = stations.reset_index(drop=True)
    pairs = e.merge(s, how="cross", suffixes=("_event", "_station"))
    repi = geodesic_distance_km(
        pairs["longitude_event"],
        pairs["latitude_event"],
        pairs["longitude_station"],
        pairs["latitude_station"],
    )
    depth = pairs["depth_km"].to_numpy(dtype=np.float64)
    rhyp = np.hypot(repi, depth)
    mw = pairs["mw"].to_numpy(dtype=np.float64)
    keep = np.ones(len(pairs), dtype=bool) if detected is None else detected(mw, rhyp)
    pairs, repi, rhyp, depth, mw = (
        pairs[keep].reset_index(drop=True),
        repi[keep],
        rhyp[keep],
        depth[keep],
        mw[keep],
    )
    base = pd.DataFrame(
        {
            "event": pairs["event"].astype(str),
            "network": pairs["network"].astype(str),
            "station": pairs["station"].astype(str),
            "id": pairs["network"].astype(str)
            + "."
            + pairs["station"].astype(str)
            + "..HHZ",
            "depth_km": depth,
            "repi": repi,
            "rhyp": rhyp,
        }
    )
    source = 1.5 * mw + 9.1 - _log10_k(depth, constants, medium)
    site = pairs["correction"].to_numpy(dtype=np.float64)

    phases: Sequence[str | None] = (
        [None] if phase_offsets is None else sorted(phase_offsets)
    )
    frames = []
    for phase in phases:
        if phase is None:
            if isinstance(log10_g, Mapping):
                raise ValueError("log10_g maps phases to curves; give phase_offsets")
            curve, offset = log10_g, 0.0
        else:
            if not isinstance(log10_g, Mapping):
                raise ValueError(
                    "with phase_offsets, log10_g maps each phase to a curve"
                )
            assert phase_offsets is not None
            curve, offset = log10_g[phase], float(phase_offsets[phase])
        n = len(base)
        stderr = np.clip(
            stderr_median * np.exp(stderr_spread * rng.standard_normal(n)), 0.005, 1.0
        )
        noise = stderr * rng.standard_normal(n) + scatter * rng.standard_normal(n)
        frame = base.assign(
            llpsp=source + curve(rhyp) + site + offset + noise,
            **{"llpsp-stderr": np.where(rng.random(n) < unreported, np.nan, stderr)},
        )
        if phase is not None:
            frame["phase"] = phase
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _stations(
    networks: Mapping[str, tuple[int, float]],
    centre: tuple[float, float],
    rng: np.random.Generator,
    site_sd: float,
) -> Any:
    """Stations numbered ``S01``, ``S02``... in each network, so codes repeat
    across networks."""
    import pandas as pd  # noqa: PLC0415

    rows = []
    for network, (count, radius) in networks.items():
        lon, lat = around(*centre, count, radius_km=radius, rng=rng)
        for i in range(count):
            rows.append(
                {
                    "network": network,
                    "station": f"S{i + 1:02d}",
                    "longitude": float(lon[i]),
                    "latitude": float(lat[i]),
                }
            )
    frame = pd.DataFrame(rows)
    correction = site_sd * rng.standard_normal(len(frame))
    frame["correction"] = correction - correction.mean()
    return frame


def _events(
    n: int,
    centre: tuple[float, float],
    rng: np.random.Generator,
    *,
    radius_km: float,
    depth_km: tuple[float, float],
    mw: tuple[float, float],
) -> Any:
    import pandas as pd  # noqa: PLC0415

    lon, lat = around(*centre, n, radius_km=radius_km, rng=rng)
    return pd.DataFrame(
        {
            "event": [f"ev{i:03d}" for i in range(n)],
            "longitude": lon,
            "latitude": lat,
            "depth_km": rng.uniform(*depth_km, n),
            "mw": rng.uniform(*mw, n),
        }
    )


def _known(events: Any, count: int) -> dict[str, float]:
    """``count`` events spread over the magnitude range."""
    ordered = events.sort_values("mw").reset_index(drop=True)
    picks = np.linspace(0, len(ordered) - 1, count).round().astype(int)
    return {str(ordered["event"][i]): float(ordered["mw"][i]) for i in picks}


def _piecewise(hinges_km: Sequence[float], slopes: Sequence[float]) -> Curve:
    """``log10 G`` linear in ``log10 R`` with ``slopes`` between hinges,
    ``-log10 R`` up to the first hinge scaled by ``slopes[0]``."""
    hinges = np.log10(np.asarray(hinges_km, dtype=np.float64))

    def curve(r: NDArray[np.float64]) -> NDArray[np.float64]:
        x = np.log10(np.asarray(r, dtype=np.float64))
        value = slopes[0] * x
        for hinge, before, after in zip(hinges, slopes[:-1], slopes[1:], strict=True):
            value = value + (after - before) * np.maximum(x - hinge, 0.0)
        return np.asarray(value, dtype=np.float64)

    return curve


def local_network(seed: int = 0, *, n_events: int = 150) -> Synthetic:
    """A local network: two networks of 25 stations within 80 km, events of
    Mw 1 to 3.5 at 2 to 15 km depth within 40 km, distances to about 110 km.

    :math:`\\log_{10} G` falls as ``R^-1.1`` to 40 km, flattens to
    ``R^-0.3`` to 70 km and falls as ``R^-0.9`` beyond. Small events are
    recorded only nearby (``Mw >= 1.6 log10 R - 1.4``). Six events are known.
    """
    rng = np.random.default_rng(seed)
    centre = (10.0, 45.0)
    stations = _stations({"LA": (15, 40.0), "LB": (10, 80.0)}, centre, rng, 0.15)
    events = _events(
        n_events, centre, rng, radius_km=40.0, depth_km=(2.0, 15.0), mw=(1.0, 3.5)
    )
    curve = _piecewise([40.0, 70.0], [-1.1, -0.3, -0.9])
    table = synthetic_plateaus(
        events,
        stations,
        curve,
        detected=lambda mw, r: mw >= 1.6 * np.log10(r) - 1.4,
        seed=seed + 1,
    )
    return Synthetic(table, events, stations, curve, _known(events, 6))


def regional_network(
    seed: int = 0,
    *,
    n_events: int = 100,
    phases: bool = False,
) -> Synthetic:
    """A regional network: four networks reaching 1,200 km, with station codes
    repeated across networks; events of Mw 3 to 5.5 at 5 to 25 km depth within
    400 km; distances from about 10 to 1,600 km.

    :math:`\\log_{10} G` falls as ``R^-1`` to 100 km and as ``R^-0.5``
    beyond. Smaller events are recorded only nearer
    (``Mw >= 1.5 log10 R - 0.8``). Eight events are known. With
    ``phases=True`` each pair has an ``S`` row on that curve and a ``P`` row
    on one falling as ``R^-1.2`` to 150 km and ``R^-0.8`` beyond, 0.4 lower.
    """
    rng = np.random.default_rng(seed)
    centre = (10.0, 45.0)
    stations = _stations(
        {"RA": (20, 250.0), "RB": (15, 600.0), "RC": (15, 1200.0), "RD": (10, 900.0)},
        centre,
        rng,
        0.2,
    )
    events = _events(
        n_events, centre, rng, radius_km=400.0, depth_km=(5.0, 25.0), mw=(3.0, 5.5)
    )
    s_curve = _piecewise([100.0], [-1.0, -0.5])
    detected = lambda mw, r: mw >= 1.5 * np.log10(r) - 0.8  # noqa: E731
    if not phases:
        table = synthetic_plateaus(
            events, stations, s_curve, detected=detected, seed=seed + 1
        )
        return Synthetic(table, events, stations, s_curve, _known(events, 8))
    curves = {"S": s_curve, "P": _piecewise([150.0], [-1.2, -0.8])}
    offsets = {"S": 0.0, "P": -0.4}
    table = synthetic_plateaus(
        events,
        stations,
        curves,
        detected=detected,
        phase_offsets=offsets,
        seed=seed + 1,
    )
    return Synthetic(table, events, stations, curves, _known(events, 8), offsets)
