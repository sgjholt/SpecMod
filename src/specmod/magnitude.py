"""Seismic moment and moment magnitude from a fitted long-period plateau.

The final step of the Edwards et al. (2010) spectral method. The fit supplies
``Omega``, the long-period **displacement** plateau in ``m s`` — ``llpsp`` is
its base-10 logarithm — and each channel supplies a distance.

    M0 = 4 pi rho beta**3 R_0 (Omega / G(R)) / (Theta F S)    [N m]
    Mw = (2/3) (log10 M0 - 9.1)

``S`` is a station correction, 1 unless :func:`station_moments` is given one.

Units
-----

``rho`` in kg/m^3, ``beta`` in m/s, ``R_0`` in **metres**, ``Omega`` in ``m s``
give ``M0`` in newton-metres. ``G(R)`` is :mod:`specmod.spreading`, whose
distance is in **kilometres**. These are two different distances and both units
are correct; they cancel only at spreading exponent 1.

Constants
---------

Defaults are the S-wave values of Holt (2019) Ch. 1 §1.4 and Ch. 2 §2.2, all
taken **at the source**:

===================== ========== =============================================
``density``           2700       kg/m^3
``velocity``          3500       m/s, cubed here
``radiation_pattern`` 0.55       average SH pattern over the focal sphere
``free_surface``      2          vertically incident SH
``reference_dist...`` 1000       metres
===================== ========== =============================================

``0.55`` is the **SH** average and pairs with ``free_surface = 2``; the
textbook 0.63 is the RMS over total S, a different quantity. No partition
factor is applied.

Use :func:`seismic_moment` and :func:`moment_magnitude` for arrays,
:func:`station_moments` to append ``m0`` and ``mw`` to a fit table, and
:func:`event_magnitude` for an event value aggregated over stations, as the
mean of station Mw (Holt 2019) or their median (Holt *et al.*, Magna). A
:class:`LayeredMedium`, read from a ``model96`` file with
:meth:`LayeredMedium.from_model96`, gives the constants at an event's source
depth; :func:`source_constants` falls back to a scalar set when the depth is
missing.

The absolute calibration is unverified — see §4.7 of
``docs/REFACTOR_PLAN.md``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .spreading import PowerLaw, SpreadingModel

__all__ = [
    "STATISTICS",
    "LayeredMedium",
    "MediumConstants",
    "MomentMagnitude",
    "event_magnitude",
    "moment_magnitude",
    "seismic_moment",
    "source_constants",
    "station_moments",
]

#: Hanks and Kanamori (1979), for ``M0`` in N m. Use 16.1 for dyne cm.
_HK79_CONSTANT = 9.1

#: How :func:`event_magnitude` aggregates station Mw.
STATISTICS = ("mean", "median")


@dataclass(frozen=True)
class MediumConstants:
    """Medium properties at the source, and the geometry of the measurement.

    Values are those at the rupture, not at the station and not a crustal
    average. ``velocity`` enters cubed.
    """

    #: kg/m^3.
    density: float = 2700.0
    #: m/s, shear-wave velocity at the source.
    velocity: float = 3500.0
    #: Average SH radiation pattern over the focal sphere (Boatwright, 1978).
    radiation_pattern: float = 0.55
    #: Free-surface factor; 2 for vertically incident SH.
    free_surface: float = 2.0
    #: Metres. The distance at which the source spectrum is defined.
    reference_distance_m: float = 1000.0

    def __post_init__(self) -> None:
        for name in (
            "density",
            "velocity",
            "radiation_pattern",
            "free_surface",
            "reference_distance_m",
        ):
            value = getattr(self, name)
            if not value > 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if self.velocity < 100.0:
            raise ValueError(
                f"velocity={self.velocity} looks like km/s, not m/s. It is "
                f"cubed here, so the error would be a factor of 1e9 in M0 and "
                f"six magnitude units in Mw."
            )


@dataclass(frozen=True)
class LayeredMedium:
    """A layered velocity model, giving :class:`MediumConstants` at a depth.

    For a study that takes the medium at each event's source depth rather than
    one value for all of them, as the Magna paper does with the Western-US
    model of Herrmann *et al.* (2011). Each layer runs from its top to the next
    layer's top, and the last continues downward. No model is shipped: its
    values come from the study.
    """

    #: Kilometres below the surface, increasing, the first at the surface or
    #: above it.
    tops_km: tuple[float, ...]
    #: Shear-wave velocity of each layer, m/s.
    velocity: tuple[float, ...]
    #: Density of each layer, kg/m^3.
    density: tuple[float, ...]
    name: str = "layered"

    def __post_init__(self) -> None:
        n = len(self.tops_km)
        if not n or len(self.velocity) != n or len(self.density) != n:
            raise ValueError(
                f"got {n} layer tops, {len(self.velocity)} velocities and "
                f"{len(self.density)} densities; each layer needs one of each"
            )
        tops = np.asarray(self.tops_km, dtype=np.float64)
        if np.any(tops[1:] <= tops[:-1]):
            raise ValueError("layer tops must increase with depth")
        if tops[0] > 0:
            raise ValueError(
                f"the first layer starts at {tops[0]} km, so a source shallower "
                f"than that has no medium; start it at 0 km or above"
            )
        # The checks MediumConstants makes, made once for every layer.
        for v, rho in zip(self.velocity, self.density, strict=True):
            MediumConstants(density=rho, velocity=v)

    @classmethod
    def from_model96(cls, path: str | Path, *, name: str | None = None) -> Self:
        """Read a flat, isotropic ``model96`` file in km, km/s and g/cm^3.

        ``model96`` is the model format of Herrmann's *Computer Programs in
        Seismology*: a header naming the model's symmetry, units and earth
        flattening, then one row per layer, ``H(KM) VP VS RHO ...``, where
        ``H`` is the layer's **thickness** and a last thickness of zero is the
        half-space. Only ``H``, ``VS`` and ``RHO`` are read, converted to
        layer tops in km, m/s and kg/m^3. ``name`` defaults to the file's stem.
        """
        path = Path(path)
        lines = [line.strip() for line in path.read_text().splitlines()]
        if len(lines) < 5 or lines[2] != "ISOTROPIC" or lines[3] != "KGS":
            raise ValueError(
                f"{path} is not an isotropic model96 file in KGS units: lines "
                f"3 and 4 must read ISOTROPIC and KGS"
            )
        if lines[4] != "FLAT EARTH":
            raise ValueError(
                f"{path} is a {lines[4].lower()} model; depths are only "
                f"meaningful as read from a flat one"
            )
        header = next(
            (i for i, line in enumerate(lines) if line.startswith("H(KM)")), None
        )
        if header is None:
            raise ValueError(f"{path} has no 'H(KM) VP(KM/S) VS(KM/S) ...' header")
        rows = [line.split() for line in lines[header + 1 :] if line]
        if not rows:
            raise ValueError(f"{path} has no layers")
        thickness = [Decimal(row[0]) for row in rows]
        if any(h <= 0 for h in thickness[:-1]):
            raise ValueError(
                f"{path} has a layer of zero thickness above its last; only "
                f"the half-space, the last row, may have zero thickness"
            )
        tops = [Decimal(0)]
        for h in thickness[:-1]:
            tops.append(tops[-1] + h)
        # Decimal keeps "2.0089" km/s as 2008.9 m/s, not 2008.8999999999999.
        return cls(
            tops_km=tuple(float(top) for top in tops),
            velocity=tuple(float(Decimal(row[2]) * 1000) for row in rows),
            density=tuple(float(Decimal(row[3]) * 1000) for row in rows),
            name=path.stem if name is None else name,
        )

    def at(self, depth_km: float, **fixed: float) -> MediumConstants:
        """The constants at ``depth_km``; ``fixed`` sets the other fields.

        A depth exactly on a layer top takes the layer below it.
        """
        if not np.isfinite(depth_km):
            raise ValueError(f"source depth must be finite, got {depth_km}")
        index = int(np.searchsorted(self.tops_km, depth_km, side="right")) - 1
        index = max(index, 0)
        return MediumConstants(
            density=self.density[index], velocity=self.velocity[index], **fixed
        )


def source_constants(
    medium: LayeredMedium | None,
    depth_km: float | None,
    *,
    fallback: MediumConstants | None = None,
) -> tuple[MediumConstants, str]:
    """The constants at an event's source, and where they came from.

    ``medium`` at ``depth_km`` when there are both, with ``fallback``'s other
    fields (radiation pattern, free surface, reference distance). Otherwise
    ``fallback`` itself, the scalar set :class:`MediumConstants` defaults to
    when it is ``None``. The string says which: ``"WUS at 11.9 km"``, or
    ``"constant"``, or ``"constant (no source depth)"`` when a medium was
    given and the depth was missing.
    """
    base = fallback if fallback is not None else MediumConstants()
    missing = depth_km is None or not np.isfinite(depth_km)
    if medium is None:
        if not missing:
            raise ValueError(
                f"a source depth ({depth_km} km) was given without a layered "
                f"medium to look it up in, so it would be ignored"
            )
        return base, "constant"
    if missing:
        return base, "constant (no source depth)"
    assert depth_km is not None
    constants = medium.at(
        depth_km,
        radiation_pattern=base.radiation_pattern,
        free_surface=base.free_surface,
        reference_distance_m=base.reference_distance_m,
    )
    return constants, f"{medium.name} at {depth_km:g} km"


def seismic_moment(
    omega: ArrayLike,
    distance_km: ArrayLike,
    *,
    constants: MediumConstants | None = None,
    spreading: SpreadingModel | None = None,
) -> NDArray[np.float64]:
    """Scalar seismic moment in **N m**, from plateaus and their distances.

    ``omega`` is the long-period displacement plateau in ``m s`` — the fit's
    ``llpsp`` is its base-10 logarithm. ``distance_km`` is source-to-site, in
    kilometres, one per plateau.
    """
    medium = constants if constants is not None else MediumConstants()
    model: SpreadingModel = spreading if spreading is not None else PowerLaw()

    plateau = np.asarray(omega, dtype=np.float64)
    r = np.asarray(distance_km, dtype=np.float64)
    if plateau.shape != r.shape:
        raise ValueError(
            f"got {plateau.size} plateaus and {r.size} distances; "
            f"each plateau needs its own distance"
        )
    if np.any(plateau <= 0):
        raise ValueError(
            "the plateau must be positive and linear, not logarithmic. The "
            "fit reports log10(Omega) as `llpsp`; raise it to the power of ten "
            "before passing it here."
        )

    # Correct the observed plateau back to the reference distance, then apply
    # the source term. The reference distance is in metres because it sits
    # beside kg/m^3 and m/s; the spreading model's distance is in kilometres.
    at_source = plateau / model(r)
    source_term = (
        4.0
        * math.pi
        * medium.density
        * medium.velocity**3
        * medium.reference_distance_m
    )
    out: NDArray[np.float64] = (
        source_term * at_source / (medium.radiation_pattern * medium.free_surface)
    )
    return out


def moment_magnitude(m0: ArrayLike) -> NDArray[np.float64]:
    """Hanks and Kanamori (1979), for ``m0`` in **N m**."""
    moment = np.asarray(m0, dtype=np.float64)
    if np.any(moment <= 0):
        raise ValueError("seismic moment must be positive to take its logarithm")
    out: NDArray[np.float64] = (2.0 / 3.0) * (np.log10(moment) - _HK79_CONSTANT)
    return out


@dataclass(frozen=True)
class MomentMagnitude:
    """An event magnitude and the station estimates behind it.

    Per-station values are kept so :meth:`spread` can report how well
    constrained the event value is.
    """

    value: float
    m0: float
    stations: tuple[str, ...]
    station_magnitudes: tuple[float, ...]
    excluded: dict[str, str] = field(default_factory=dict)
    constants: MediumConstants = field(default_factory=MediumConstants)
    spreading_model: str = "power_law"
    distance_measure: str = "rhyp"
    #: How the station values became ``value``: ``"mean"`` or ``"median"``.
    statistic: str = "mean"
    #: Sample standard deviation of the station Mw (``ddof=1``), and its
    #: standard error, ``std / sqrt(n)``. Both ``nan`` from one station.
    std: float = float("nan")
    std_err: float = float("nan")
    #: Whether station corrections were applied before aggregating.
    station_corrected: bool = False
    #: Where ``constants`` came from, as :func:`source_constants` names it.
    medium: str = "constant"
    #: The source depth the medium was read at, km; ``nan`` when none was.
    source_depth_km: float = float("nan")
    #: Always ``"Mw"``. Carried so the number cannot be read without its scale.
    unit: str = "Mw"

    def spread(self) -> dict[str, float]:
        """How much the stations disagreed, in magnitude units."""
        if not self.station_magnitudes:
            return {}
        values = np.asarray(self.station_magnitudes, dtype=np.float64)
        return {
            "n": float(values.size),
            "min": float(values.min()),
            "max": float(values.max()),
            "median": float(np.median(values)),
            "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        }


def station_moments(
    table: Any,
    *,
    constants: MediumConstants | None = None,
    spreading: SpreadingModel | None = None,
    distance_measure: str = "rhyp",
    plateau_column: str = "llpsp",
    station_corrections: Mapping[str, float] | None = None,
) -> Any:
    """Per-station ``M0`` and ``Mw`` from a fit table.

    Takes a table rather than a :class:`~specmod.staged.StagedFit`, so either
    stage or a flatfile read from disk all work. Returns a copy with ``m0`` and
    ``mw`` appended; the input is not modified.

    ``station_corrections`` maps a station to a correction ``S`` in
    ``log10`` units, which divides each ``M0``: ``log10 M0`` falls by ``S``.
    A key is ``"NET.STA"`` or the station code alone; a trace takes its
    ``NET.STA`` key where there is one, so two networks' stations of the same
    code can differ. A key naming two co-sited stations, ``"COY/UT01"``,
    applies to both. A
    station the mapping lacks gets no ``M0``, since an uncorrected value in a
    corrected set is not comparable. The ``station_correction`` column holds
    what was applied.
    """
    import pandas as pd  # noqa: PLC0415

    for column in (plateau_column, distance_measure, "id"):
        if column not in table.columns:
            raise ValueError(
                f"the fit table has no {column!r} column, so a magnitude "
                f"cannot be computed from it. Available: "
                f"{sorted(table.columns)}"
            )

    out = table.copy()
    usable = out[plateau_column].notna() & out[distance_measure].notna()
    m0 = np.full(len(out), np.nan)
    if usable.any():
        m0[usable.to_numpy()] = seismic_moment(
            np.power(10.0, out.loc[usable, plateau_column].to_numpy(dtype=np.float64)),
            out.loc[usable, distance_measure].to_numpy(dtype=np.float64),
            constants=constants,
            spreading=spreading,
        )
    if station_corrections is not None:
        lookup = _station_lookup(station_corrections)
        applied = np.array([_correction_for(lookup, str(i)) for i in out["id"]])
        m0 = m0 / np.power(10.0, applied)
        out["station_correction"] = applied
    out["m0"] = m0
    finite = ~np.isnan(m0)
    mw = np.full(len(out), np.nan)
    if finite.any():
        mw[finite] = moment_magnitude(m0[finite])
    out["mw"] = mw
    return pd.DataFrame(out)


def event_magnitude(
    staged: Any,
    *,
    constants: MediumConstants | None = None,
    spreading: SpreadingModel | None = None,
    distance_measure: str = "rhyp",
    outlier_sigma: float = 2.5,
    min_stations: int = 3,
    statistic: Literal["mean", "median"] = "mean",
    station_corrections: Mapping[str, float] | None = None,
    medium: LayeredMedium | None = None,
    source_depth_km: float | None = None,
) -> MomentMagnitude:
    """Event ``Mw`` from its station estimates.

    ``constants`` sets the medium. With a layered ``medium`` and the event's
    ``source_depth_km``, density and velocity come from the layer at that
    depth instead, and ``constants`` is the fallback for an event with no
    depth: see :func:`source_constants`. The result records which was used.

    The defaults follow Holt (2019) §2.2: the sample mean of station
    magnitudes, excluding anything beyond ``outlier_sigma`` standard
    deviations, and no event value at all on fewer than ``min_stations``.
    Rejection is a single pass, not iterated to convergence.

    The Magna paper takes the **median** of station Mw over every station,
    with ``station_corrections`` applied: pass ``statistic="median"``,
    ``outlier_sigma=0`` and ``min_stations=1``. Its catalogue reports values
    from a single station.

    Either way the result carries the standard deviation and standard error of
    the station values it used. Averaging in magnitude rather than in ``M0``
    makes the mean a geometric mean of moments.
    """
    if statistic not in STATISTICS:
        raise ValueError(
            f"statistic={statistic!r} is not one of {', '.join(map(repr, STATISTICS))}"
        )
    at_source, medium_source = source_constants(
        medium, source_depth_km, fallback=constants
    )
    model: SpreadingModel = spreading if spreading is not None else PowerLaw()

    table = station_moments(
        staged.table,
        constants=at_source,
        spreading=model,
        distance_measure=distance_measure,
        station_corrections=station_corrections,
    )
    contributing = set(getattr(staged, "contributing", ()) or ())
    if contributing:
        table = table[table["id"].isin(contributing)]
    uncorrected_ids: dict[str, str] = {}
    if station_corrections is not None:
        uncorrected = table["station_correction"].isna() & table["m0"].isna()
        for id in table.loc[uncorrected, "id"]:
            uncorrected_ids[str(id)] = (
                f"no station correction for {_station_code(str(id))}"
            )
    table = table[table["mw"].notna()]

    ids = tuple(str(i) for i in table["id"])
    values = table["mw"].to_numpy(dtype=np.float64)
    if values.size < max(min_stations, 1):
        raise ValueError(
            f"{values.size} station magnitude(s) available, below "
            f"min_stations={max(min_stations, 1)}. Holt (2019) declines to "
            f"report an event value from fewer than three stations, which "
            f"cannot average out the radiation pattern."
        )

    keep = np.ones(values.size, dtype=bool)
    rejected: dict[str, str] = {}
    if values.size > 1 and outlier_sigma > 0:
        sigma = float(values.std(ddof=1))
        if sigma > 0:
            deviation = np.abs(values - values.mean())
            keep = deviation <= outlier_sigma * sigma
            for id, value, kept in zip(ids, values, keep, strict=True):
                if not kept:
                    rejected[id] = f"Mw {value:.2f}, beyond {outlier_sigma} sigma"

    if keep.sum() < min_stations:
        # Rejecting below the floor means the scatter, not a few bad stations,
        # is the problem. Report the unrejected set rather than nothing.
        keep = np.ones(values.size, dtype=bool)
        rejected = {}
    excluded = {**uncorrected_ids, **rejected}

    kept_ids = tuple(i for i, k in zip(ids, keep, strict=True) if k)
    kept_values = values[keep]
    if statistic == "median":
        event_mw = float(np.median(kept_values))
    else:
        event_mw = float(kept_values.mean())
    m0 = float(np.power(10.0, 1.5 * event_mw + _HK79_CONSTANT))
    # `ddof=1`, as pandas computes it, which is what the Magna catalogue's
    # columns are: one station gives no spread rather than a spread of zero.
    n = kept_values.size
    std = float(kept_values.std(ddof=1)) if n > 1 else float("nan")

    return MomentMagnitude(
        value=event_mw,
        m0=m0,
        stations=kept_ids,
        station_magnitudes=tuple(float(v) for v in kept_values),
        excluded=excluded,
        constants=at_source,
        spreading_model=getattr(model, "name", "power_law"),
        distance_measure=distance_measure,
        statistic=statistic,
        std=std,
        std_err=std / math.sqrt(n) if n > 1 else float("nan"),
        station_corrected=station_corrections is not None,
        medium=medium_source,
        source_depth_km=(
            float(source_depth_km)
            if medium is not None and source_depth_km is not None
            else float("nan")
        ),
    )


def _station_code(id: str) -> str:
    """``"STA"`` from ``"NET.STA.LOC.CHA"``; a bare code is returned as it is."""
    parts = id.split(".")
    return parts[1] if len(parts) >= 2 else id


def _network_station(id: str) -> str:
    """``"NET.STA"`` from ``"NET.STA.LOC.CHA"``; a bare code is returned as it
    is."""
    parts = id.split(".")
    return f"{parts[0]}.{parts[1]}" if len(parts) >= 2 else id


def _correction_for(lookup: Mapping[str, float], id: str) -> float:
    """The correction for trace ``id``: by ``NET.STA`` first, then by the
    station code alone."""
    for key in (_network_station(id), _station_code(id)):
        if key in lookup:
            return lookup[key]
    return float("nan")


def _station_lookup(corrections: Mapping[str, float]) -> dict[str, float]:
    """Each station code to its correction, splitting ``"COY/UT01"`` keys."""
    lookup: dict[str, float] = {}
    for key, value in corrections.items():
        for part in str(key).split("/"):
            code = part.strip()
            if code in lookup and lookup[code] != float(value):
                raise ValueError(
                    f"station {code!r} has two corrections, {lookup[code]} and "
                    f"{float(value)}"
                )
            lookup[code] = float(value)
    return lookup
