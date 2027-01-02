"""Synthetic plateau and spectral tables for testing an inversion set-up.

:func:`synthetic_plateaus` predicts each station's plateau from events of
known Mw, a :math:`G(R)`, site terms and the medium, and adds the errors a
spectral fit has: a reported standard error per plateau, different for each
fit, and scatter the fit does not report (radiation pattern, path). The
table has the columns :func:`~specmod.inversion.invert_plateau` reads by
default, so an inversion of it can be checked against the truth.

:func:`local_network` and :func:`regional_network` are two complete cases,
one at local and one at regional distances, used by the tests and the guide.
:func:`synthetic_spectra`, :func:`local_spectra` and :func:`regional_spectra`
give spectral amplitudes at many frequencies, from known source spectra,
:math:`G(R)`, :math:`Q(f)` and site responses, for
:func:`~specmod.inversion.git.invert_git`. Their curves and numbers are made
up for the purpose; they describe no real region.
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
    "SyntheticSpectra",
    "around",
    "brune_corner_hz",
    "local_network",
    "local_spectra",
    "regional_network",
    "regional_spectra",
    "synthetic_plateaus",
    "synthetic_spectra",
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


def _log10_conversion(
    depth_km: NDArray[np.float64],
    constants: MediumConstants | None,
    medium: LayeredMedium | None,
) -> NDArray[np.float64]:
    from ..magnitude import source_constants  # noqa: PLC0415
    from .plateau import _log10_conversion as log10_conversion  # noqa: PLC0415

    if medium is None:
        return np.full(depth_km.size, log10_conversion(constants))
    return np.array(
        [
            log10_conversion(source_constants(medium, float(d), fallback=constants)[0])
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

    ``log10 M0 - log10(4 pi rho beta^3 R0 / (R_thetaphi F)) + g(R) + S_j + e + u``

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
    source = 1.5 * mw + 9.1 - _log10_conversion(depth, constants, medium)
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


#: log10(e), for attenuation written as log10 of exp(-pi f t).
_LOG10_E = float(np.log10(np.e))


def brune_corner_hz(
    m0: ArrayLike, stress_drop_pa: ArrayLike, velocity_m_s: float = 3500.0
) -> NDArray[np.float64]:
    """Brune (1970) corner frequency, ``0.4906 beta (stress drop / M0)^(1/3)``
    in SI units."""
    ratio = np.asarray(stress_drop_pa, dtype=np.float64) / np.asarray(
        m0, dtype=np.float64
    )
    return np.asarray(0.4906 * velocity_m_s * np.cbrt(ratio), dtype=np.float64)


@dataclass(frozen=True)
class SyntheticSpectra:
    """A synthetic spectral data set and its truth.

    ``table`` has one row per record and frequency: ``event``, ``network``,
    ``station``, ``id``, ``depth_km``, ``repi``, ``rhyp``, ``frequency`` and
    ``log10_amplitude`` (displacement, m s). Rows below the signal-to-noise
    cut at their frequency are left out, as a spectral fit would leave them.
    ``events`` has ``event``, ``longitude``, ``latitude``, ``depth_km``,
    ``mw``, ``m0`` and ``fc``; ``stations`` has ``network``, ``station``,
    ``longitude``, ``latitude``, ``level``, ``slope``, ``kappa`` and
    ``reference`` (the stations whose response is given as known).
    """

    table: Any
    events: Any
    stations: Any
    frequencies: NDArray[np.float64]
    log10_g: Curve
    q0: float
    eta: float
    velocity_km_s: float
    known_mw: dict[str, float]
    falloff: float = 2.0
    medium: LayeredMedium | None = None

    def quality(self, f: ArrayLike) -> NDArray[np.float64]:
        """:math:`Q(f) = Q_0 f^\\eta`."""
        return np.asarray(self.q0 * np.asarray(f, dtype=np.float64) ** self.eta)

    def true_path(self, r_km: ArrayLike, f: ArrayLike) -> NDArray[np.float64]:
        """:math:`\\log_{10} G(R) - \\pi f R \\log_{10} e / (Q(f) \\beta)`."""
        r = np.asarray(r_km, dtype=np.float64)
        freq = np.asarray(f, dtype=np.float64)
        anelastic = (
            np.pi * freq * r * _LOG10_E / (self.quality(freq) * self.velocity_km_s)
        )
        return np.asarray(self.log10_g(r) - anelastic)

    def true_site(self, label: str, f: ArrayLike) -> NDArray[np.float64]:
        """:math:`\\log_{10} Z_j(f)`: level, slope per decade from 1 Hz, and
        :math:`e^{-\\pi\\kappa f}`, for the site label ``NET.STA``."""
        row = self._station(label)
        freq = np.asarray(f, dtype=np.float64)
        return np.asarray(
            row["level"]
            + row["slope"] * np.log10(freq)
            - np.pi * row["kappa"] * freq * _LOG10_E
        )

    def true_source(self, event: str, f: ArrayLike) -> NDArray[np.float64]:
        """The displacement source spectrum as the path and site leave it,
        ``log10 M0 - log10(4 pi rho beta^3 R0 / (R_thetaphi F))
        - log10(1 + (f / fc)^falloff)``, the second term the moment conversion
        constant with ``R0`` = 1 km and the density and velocity at the
        event's source depth in ``medium`` when there is one."""
        row = self.events.set_index("event").loc[event]
        freq = np.asarray(f, dtype=np.float64)
        log10_conversion = _log10_conversion(
            np.array([float(row["depth_km"])]), None, self.medium
        )[0]
        return np.asarray(
            np.log10(row["m0"])
            - log10_conversion
            - np.log10(1 + (freq / row["fc"]) ** self.falloff)
        )

    def reference_sites(self) -> dict[str, Callable[[float], float]]:
        """The reference stations' true responses, for ``site_reference``."""
        out: dict[str, Callable[[float], float]] = {}
        for label in self._labels()[self.stations["reference"].to_numpy()]:
            out[str(label)] = self._response(str(label))
        return out

    def _response(self, label: str) -> Callable[[float], float]:
        def response(f: float) -> float:
            return float(self.true_site(label, f))

        return response

    def _labels(self) -> NDArray[Any]:
        return np.asarray(self.stations["network"] + "." + self.stations["station"])

    def _station(self, label: str) -> Any:
        match = self.stations[self._labels() == label]
        if match.empty:
            raise KeyError(f"no station {label!r}")
        return match.iloc[0]


def synthetic_spectra(
    events: Any,
    stations: Any,
    frequencies: ArrayLike,
    log10_g: Curve,
    *,
    q0: float,
    eta: float,
    velocity_km_s: float = 3.5,
    noise: float = 0.1,
    noise_level: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    snr: float = 3.0,
    known_mw: dict[str, float] | None = None,
    falloff: float = 2.0,
    medium: LayeredMedium | None = None,
    seed: int | None = None,
) -> SyntheticSpectra:
    """Spectral amplitudes for every event-station pair at every frequency.

    ``events`` needs ``event``, ``longitude``, ``latitude``, ``depth_km``,
    ``mw`` and ``fc``; ``stations`` needs ``network``, ``station``,
    ``longitude``, ``latitude``, ``level``, ``slope``, ``kappa`` and
    ``reference``. Each amplitude is the true source, path and site in
    ``log10``, plus Gaussian noise of standard deviation ``noise``. A record
    is kept at a frequency where its true amplitude is at least ``snr``
    times ``10**noise_level(f)``. The source spectra fall off as
    ``f^-falloff`` above the corner (2 for Brune). With ``medium``, each
    source's moment conversion constant takes the density and velocity at its
    depth; otherwise the :class:`~specmod.magnitude.MediumConstants` defaults.
    """
    import pandas as pd  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    e = events.reset_index(drop=True).assign(m0=lambda t: 10 ** (1.5 * t["mw"] + 9.1))
    s = stations.reset_index(drop=True)
    pairs = e.merge(s, how="cross", suffixes=("_event", "_station"))
    repi = geodesic_distance_km(
        pairs["longitude_event"],
        pairs["latitude_event"],
        pairs["longitude_station"],
        pairs["latitude_station"],
    )
    rhyp = np.hypot(repi, pairs["depth_km"].to_numpy(dtype=np.float64))
    freqs = np.asarray(frequencies, dtype=np.float64)
    truth = SyntheticSpectra(
        table=None,
        events=e[["event", "longitude", "latitude", "depth_km", "mw", "m0", "fc"]],
        stations=s,
        frequencies=freqs,
        log10_g=log10_g,
        q0=q0,
        eta=eta,
        velocity_km_s=velocity_km_s,
        known_mw=dict(known_mw or {}),
        falloff=falloff,
        medium=medium,
    )
    log10_conversion = _log10_conversion(
        pairs["depth_km"].to_numpy(dtype=np.float64), None, medium
    )
    frames = []
    for f in freqs:
        source = (
            np.log10(pairs["m0"].to_numpy())
            - log10_conversion
            - np.log10(1 + (f / pairs["fc"].to_numpy()) ** falloff)
        )
        site = (
            pairs["level"].to_numpy()
            + pairs["slope"].to_numpy() * np.log10(f)
            - np.pi * pairs["kappa"].to_numpy() * f * _LOG10_E
        )
        clean = source + truth.true_path(rhyp, f) + site
        keep = clean - noise_level(np.array([f]))[0] >= np.log10(snr)
        frames.append(
            pd.DataFrame(
                {
                    "event": pairs["event"].astype(str),
                    "network": pairs["network"].astype(str),
                    "station": pairs["station"].astype(str),
                    "id": pairs["network"].astype(str)
                    + "."
                    + pairs["station"].astype(str)
                    + "..HHZ",
                    "depth_km": pairs["depth_km"].to_numpy(),
                    "repi": repi,
                    "rhyp": rhyp,
                    "frequency": f,
                    "log10_amplitude": clean + noise * rng.standard_normal(len(pairs)),
                }
            )[keep]
        )
    table = pd.concat(frames, ignore_index=True)
    return SyntheticSpectra(
        table=table,
        events=truth.events,
        stations=truth.stations,
        frequencies=freqs,
        log10_g=log10_g,
        q0=q0,
        eta=eta,
        velocity_km_s=velocity_km_s,
        known_mw=truth.known_mw,
        falloff=falloff,
        medium=medium,
    )


def _site_curves(stations: Any, rng: np.random.Generator, *, references: int) -> Any:
    """Level, slope and kappa per station; the first ``references`` are rock
    sites (flat, kappa 0.005 s)."""
    n = len(stations)
    level = 0.15 * rng.standard_normal(n)
    slope = 0.1 * rng.standard_normal(n)
    kappa = rng.uniform(0.01, 0.04, n)
    reference = np.zeros(n, dtype=bool)
    reference[:references] = True
    level[:references] = 0.0
    slope[:references] = 0.0
    kappa[:references] = 0.005
    return stations.drop(columns=["correction"]).assign(
        level=level, slope=slope, kappa=kappa, reference=reference
    )


def _with_corners(events: Any, rng: np.random.Generator) -> Any:
    """Corner frequencies from a stress drop log-normal about 3 MPa."""
    m0 = 10 ** (1.5 * events["mw"].to_numpy() + 9.1)
    stress = 3e6 * 10 ** (0.2 * rng.standard_normal(len(events)))
    return events.assign(fc=brune_corner_hz(m0, stress))


def local_spectra(
    seed: int = 0,
    *,
    n_events: int = 80,
    falloff: float = 2.0,
    mw: tuple[float, float] = (1.5, 3.5),
    medium: LayeredMedium | None = None,
) -> SyntheticSpectra:
    """A local network's spectra: the stations of :func:`local_network`,
    events of Mw 1.5 to 3.5 (``mw``) within 40 km, 14 frequencies from 0.5 to 25 Hz.

    :math:`G(R)` as in :func:`local_network`, :math:`Q(f) = 100 f^{0.7}`,
    :math:`\\beta` 3.5 km/s. Sites: level and slope per decade scattered by
    0.15 and 0.1, kappa 0.01 to 0.04 s; LA.S01 to LA.S03 are rock sites
    (flat, kappa 0.005 s) whose responses are given as known. Corner
    frequencies follow a 3 MPa Brune stress drop, scattered by 0.2 in
    ``log10``. Noise 0.1; a record is dropped at a frequency where it is
    within a factor 3 of the noise. ``falloff`` is the source spectra's
    high-frequency falloff, 2 for Brune. ``medium`` gives the density and
    velocity at each source's depth, as in :func:`synthetic_spectra`.
    """
    rng = np.random.default_rng(seed)
    centre = (10.0, 45.0)
    stations = _site_curves(
        _stations({"LA": (15, 40.0), "LB": (10, 80.0)}, centre, rng, 0.0),
        rng,
        references=3,
    )
    events = _with_corners(
        _events(n_events, centre, rng, radius_km=40.0, depth_km=(2.0, 15.0), mw=mw),
        rng,
    )
    return synthetic_spectra(
        events,
        stations,
        np.geomspace(0.5, 25.0, 14),
        _piecewise([40.0, 70.0], [-1.1, -0.3, -0.9]),
        q0=100.0,
        eta=0.7,
        noise_level=lambda f: -8.3 - 1.0 * np.log10(f),
        known_mw=_known(events, 6),
        falloff=falloff,
        medium=medium,
        seed=seed + 1,
    )


def regional_spectra(
    seed: int = 0,
    *,
    n_events: int = 60,
    falloff: float = 2.0,
    mw: tuple[float, float] = (3.0, 5.5),
    medium: LayeredMedium | None = None,
) -> SyntheticSpectra:
    """A regional network's spectra: the stations of :func:`regional_network`,
    events of Mw 3 to 5.5 (``mw``) within 400 km, 12 frequencies from 0.2 to 10 Hz.

    :math:`G(R)` as in :func:`regional_network`, :math:`Q(f) = 300 f^{0.5}`,
    :math:`\\beta` 3.5 km/s; sites and corners as in :func:`local_spectra`,
    with RA.S01 to RA.S03 the rock references.
    """
    rng = np.random.default_rng(seed)
    centre = (10.0, 45.0)
    stations = _site_curves(
        _stations(
            {
                "RA": (20, 250.0),
                "RB": (15, 600.0),
                "RC": (15, 1200.0),
                "RD": (10, 900.0),
            },
            centre,
            rng,
            0.0,
        ),
        rng,
        references=3,
    )
    events = _with_corners(
        _events(n_events, centre, rng, radius_km=400.0, depth_km=(5.0, 25.0), mw=mw),
        rng,
    )
    return synthetic_spectra(
        events,
        stations,
        np.geomspace(0.2, 10.0, 12),
        _piecewise([100.0], [-1.0, -0.5]),
        q0=300.0,
        eta=0.5,
        noise_level=lambda f: -9.6 - 1.0 * np.log10(f),
        known_mw=_known(events, 8),
        falloff=falloff,
        medium=medium,
        seed=seed + 1,
    )
