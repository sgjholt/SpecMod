"""Source, path and site spectra at each frequency: the generalised inversion.

Each observation is one record's spectral amplitude at one frequency:

.. math::

    \\log_{10} A_{ij}(f) = \\log_{10} E_i(f) + \\log_{10} P(R_{ij}, f)
        + \\log_{10} Z_j(f)

with :math:`E_i` the source spectrum of event :math:`i`, :math:`P` the path
at the hypocentral distance :math:`R_{ij}`, non-parametric (values at distance
nodes, interpolated between them, smoothed), and :math:`Z_j` the site
response of station :math:`j` (Castro *et al.*, 1990; the form of Morasca
*et al.*, 2025, doi:10.1785/0220250042). Each frequency is its own problem.

Two levels are free at each frequency: a constant moved between every
:math:`E_i` and :math:`P`, and one moved between every :math:`E_i` and
:math:`Z_j`. :math:`P(R_\\text{ref}, f) = 1` fixes the first, so :math:`E_i`
is the spectrum at the reference distance. A site reference fixes the second:
the mean of every site term, the mean over named stations, or named stations'
known responses.

:func:`fit_sources` fits an omega-squared model to each :math:`E_i` for
:math:`M_0`, :math:`M_w` and the corner frequency; :func:`fit_attenuation`
fits :math:`G(R)` and :math:`Q(f)` to the path terms.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..magnitude import MediumConstants, moment_magnitude, seismic_moment
from .core import (
    Constraint,
    Problem,
    Solution,
    Term,
    UnderdeterminedError,
    hard,
    soft,
)
from .explore import NODES_PER_DECADE, _groups, distance_nodes
from .plateau import (
    _SIGMA,
    _SITE_LABEL,
    SMOOTHING_SPAN,
    LCurve,
    _penalty_norm,
    _prepared,
    _scale,
    _smoothing,
    pick_smoothing,
)
from .solvers import Algorithm, Misfit
from .terms import codes, indexed, interpolated, value_at

__all__ = [
    "AttenuationFit",
    "GeneralisedInversion",
    "SiteReference",
    "SourceFit",
    "fit_attenuation",
    "fit_sources",
    "git_problem",
    "invert_git",
]

SOURCE = "source"
PATH = "path"
SITE = "site"
FIELD = "field"
_ROW = "_row"

#: A site reference: ``"sum"`` (the mean of every site term is zero), a site
#: label (that station's term is zero), or a mapping from site label to its
#: known ``log10`` response, a number or a function of frequency (the mean
#: over those stations of term minus known response is zero).
SiteReference = str | Mapping[str, float | Callable[[float], float]]


def _reference_rows(
    reference: SiteReference, stations: Sequence[Hashable], frequency: float
) -> tuple[NDArray[np.int64], NDArray[np.float64], str]:
    """The stations the reference averages over, their known values at
    ``frequency``, and a description."""
    position = {label: i for i, label in enumerate(stations)}
    if isinstance(reference, str):
        if reference == "sum":
            return (
                np.arange(len(stations), dtype=np.int64),
                np.zeros(len(stations)),
                f"mean of all {len(stations)} site terms = 0",
            )
        reference = {reference: 0.0}
    present = [label for label in reference if label in position]
    if not present:
        raise ValueError(
            f"no reference station recorded at {frequency:g} Hz "
            f"(reference: {sorted(reference)})"
        )
    values = []
    for label in present:
        known = reference[label]
        values.append(float(known(frequency)) if callable(known) else float(known))
    if len(present) == 1 and values[0] == 0.0:
        text = f"site term of {present[0]} = 0"
    else:
        text = f"mean over {len(present)} reference stations of (site - known) = 0"
    return (
        np.array([position[label] for label in present], dtype=np.int64),
        np.asarray(values, dtype=np.float64),
        text,
    )


def _frequency_mask(
    table: Any, frequency: float, frequency_column: str
) -> NDArray[np.bool_]:
    values = table[frequency_column].to_numpy(dtype=np.float64)
    return np.asarray(np.isclose(values, frequency, rtol=1e-9, atol=0.0))


def _at_frequency(table: Any, frequency: float, frequency_column: str) -> Any:
    """The rows at ``frequency``, with their positions in ``table``."""
    mask = _frequency_mask(table, frequency, frequency_column)
    return table[mask].assign(**{_ROW: np.flatnonzero(mask)})


def git_problem(
    table: Any,
    frequency: float,
    *,
    smoothing: float,
    nodes_km: ArrayLike,
    reference_km: float,
    site_reference: SiteReference = "sum",
    event_column: str = "event",
    station_column: str = "station",
    network_column: str | None = "network",
    station_aliases: Mapping[str, str] | None = None,
    distance_column: str = "rhyp",
    frequency_column: str = "frequency",
    amplitude_column: str = "log10_amplitude",
    sigma_column: str | None = None,
    missing_sigma: Literal["raise", "median", "drop", "equal"] = "raise",
    sigma_floor: float = 0.0,
    interpolation: Literal["log_distance", "distance"] = "log_distance",
    smoothing_operator: Literal["dtd", "differences", "curvature"] = "curvature",
    smoothing_coordinate: Literal["index", "log_distance"] | None = None,
    smoothing_form: Literal["rows", "integral"] = "integral",
    field_lengths: ArrayLike | None = None,
    field_prior: Callable[[str], Constraint] | float | None = None,
    terms: Sequence[Term] = (),
    constraints: Sequence[Constraint] = (),
) -> tuple[Problem, Any, str]:
    """One frequency's inversion as a :class:`~specmod.inversion.Problem`, the
    rows it uses, and the site reference in words.

    Blocks are ``"source"`` (:math:`\\log_{10} E_i` per event), ``"path"``
    (:math:`\\log_{10} P` per distance node), ``"site"`` (:math:`\\log_{10}
    Z_j` per site label) and, with ``field_lengths``, ``"field"`` (one value
    per cell). The keywords are described in the guide's table.
    """
    if interpolation not in ("log_distance", "distance"):
        raise ValueError(f"unknown interpolation {interpolation!r}")
    rows = _at_frequency(table, frequency, frequency_column)
    frame = _prepared(
        rows,
        event_column=event_column,
        station_column=station_column,
        distance_column=distance_column,
        plateau_column=amplitude_column,
        network_column=network_column,
        station_aliases=station_aliases,
        sigma_column=sigma_column,
        missing_sigma=missing_sigma,
        sigma_floor=sigma_floor,
    )
    if frame.empty:
        raise ValueError(f"no records at {frequency:g} Hz")
    nodes = np.asarray(nodes_km, dtype=np.float64)
    distance = frame[distance_column].to_numpy(dtype=np.float64)
    outside = (distance < nodes[0]) | (distance > nodes[-1])
    if outside.any():
        raise ValueError(
            f"{int(outside.sum())} records at {frequency:g} Hz lie outside the "
            f"nodes ({nodes[0]:.4g} to {nodes[-1]:.4g} km)"
        )
    log_distance = interpolation == "log_distance"
    event_code, events = codes(frame[event_column])
    station_code, stations = codes(frame[_SITE_LABEL])
    data: dict[str, NDArray[Any]] = {
        "event": event_code,
        "station": station_code,
        "distance": distance,
    }
    parameters: dict[str, Sequence[Hashable]] = {
        SOURCE: events,
        PATH: tuple(float(n) for n in nodes),
        SITE: stations,
    }
    built = [
        Term("source", indexed(SOURCE, "event")),
        Term("path", interpolated(PATH, nodes, "distance", log=log_distance)),
        Term("site", indexed(SITE, "station")),
    ]
    members, known, description = _reference_rows(site_reference, stations, frequency)

    def reference(params: Any) -> jax.Array:
        return jnp.asarray(jnp.mean(params[SITE][members] - jnp.asarray(known)))[None]

    sigma = (
        frame[_SIGMA].to_numpy(dtype=np.float64) if _SIGMA in frame.columns else None
    )
    data_weight = float(len(frame) if sigma is None else np.sum(1.0 / sigma**2))
    limits: list[Constraint] = [
        hard(
            "path reference", value_at(PATH, nodes, reference_km, 0.0, log=log_distance)
        ),
        hard("site reference", reference),
        *_smoothing(
            PATH,
            group=None,
            nodes=nodes,
            factor=smoothing,
            operator=smoothing_operator,
            coordinate=smoothing_coordinate,
            form=smoothing_form,
            log_distance=log_distance,
            data_weight=data_weight,
        ),
    ]
    if field_lengths is not None:
        lengths = np.asarray(field_lengths, dtype=np.float64)
        if lengths.shape[0] != len(table):
            raise ValueError(
                f"field_lengths has {lengths.shape[0]} rows; the table has {len(table)}"
            )
        here = lengths[frame[_ROW].to_numpy()]
        parameters[FIELD] = tuple(range(here.shape[1]))
        matrix = here

        def on_paths(params: Any, _: Any) -> jax.Array:
            return jnp.asarray(jnp.asarray(matrix) @ params[FIELD])

        built.append(Term("field", on_paths))
        weight = here.sum(axis=0)
        if not np.any(weight > 0):
            raise ValueError(f"no path at {frequency:g} Hz crosses a field cell")

        def field_mean(params: Any) -> jax.Array:
            total = jnp.asarray(jnp.asarray(weight) @ params[FIELD])
            return total[None] / float(weight.sum())

        limits.append(hard("field mean", field_mean))
        if field_prior is None:
            raise ValueError(
                "field_lengths needs field_prior: a damping sigma or a prior"
            )
        if callable(field_prior):
            limits.append(field_prior(FIELD))
        else:
            limits.append(soft("field damping", lambda p: p[FIELD], float(field_prior)))

    start = float(np.mean(frame[amplitude_column].to_numpy(dtype=np.float64)))
    problem = Problem(
        parameters=parameters,
        terms=[*built, *terms],
        data=data,
        observed=frame[amplitude_column].to_numpy(dtype=np.float64),
        sigma=sigma,
        constraints=[*limits, *constraints],
        initial={SOURCE: start},
    )
    return problem, frame, description


@dataclass(frozen=True)
class GeneralisedInversion:
    """The inversion's spectra as tables, with what each frequency did.

    ``frequencies`` has one row per frequency: ``frequency``, ``records``,
    ``events``, ``stations``, ``status`` (``"solved"`` or why not) and
    ``misfit``. ``sources`` has ``event``, ``frequency``, ``log10_e`` and
    ``stderr``; ``paths`` has ``frequency``, ``distance_km``, ``log10_p``,
    ``stderr`` and ``covered`` (the node lies within that frequency's
    distances); ``sites`` has ``station``, ``frequency``, ``log10_z`` and
    ``stderr``; ``field``, with ``field_lengths``, has ``frequency``, ``cell``,
    ``value`` and ``stderr``. Only solved frequencies have rows. The source
    spectra are at ``reference_km``, where the path is 1.
    ``site_reference`` says what fixed the site level at each frequency.
    """

    frequencies: Any
    sources: Any
    paths: Any
    sites: Any
    reference_km: float
    site_reference: Mapping[float, str]
    smoothing: float
    interpolation: Literal["log_distance", "distance"]
    l_curve: LCurve | None = None
    field: Any = None
    solutions: Mapping[float, Solution] = dataclass_field(default_factory=dict)

    def source_spectrum(self, event: Hashable) -> Any:
        """``frequency``, ``log10_e`` and ``stderr`` for one event."""
        rows = self.sources[self.sources["event"] == event]
        if rows.empty:
            raise KeyError(f"no source spectrum for event {event!r}")
        return rows[["frequency", "log10_e", "stderr"]].reset_index(drop=True)

    def site_response(self, station: str) -> Any:
        """``frequency``, ``log10_z`` and ``stderr`` for one site label."""
        rows = self.sites[self.sites["station"] == station]
        if rows.empty:
            raise KeyError(f"no site response for {station!r}")
        return rows[["frequency", "log10_z", "stderr"]].reset_index(drop=True)


def _status(frame: Any, event_column: str, min_records: int) -> str | None:
    """Why a frequency cannot be solved, or ``None``."""
    if len(frame) < min_records:
        return f"too few records ({len(frame)} < {min_records})"
    groups = _groups(frame[event_column].tolist(), frame[_SITE_LABEL].tolist())
    if len(groups) > 1:
        sizes = ", ".join(f"{len(e)} events/{len(s)} stations" for e, s in groups)
        return f"not connected: {len(groups)} groups ({sizes})"
    return None


def _frequency_tables(
    frequency: float,
    solution: Solution,
    distance: NDArray[np.float64],
    nodes: NDArray[np.float64],
) -> tuple[Any, Any, Any, Any]:
    """One frequency's source, path, site and field tables."""
    import pandas as pd  # noqa: PLC0415

    def block(name: str, value: str, label: str) -> Any:
        return pd.DataFrame(
            {
                label: solution.labels[name],
                "frequency": frequency,
                value: solution.parameters[name],
                "stderr": solution.stderr[name],
            }
        )

    path = pd.DataFrame(
        {
            "frequency": frequency,
            "distance_km": nodes,
            "log10_p": solution.parameters[PATH],
            "stderr": solution.stderr[PATH],
            "covered": (nodes >= distance.min()) & (nodes <= distance.max()),
        }
    )
    cells = (
        block(FIELD, "value", "cell")[["frequency", "cell", "value", "stderr"]]
        if FIELD in solution.parameters
        else None
    )
    return (
        block(SOURCE, "log10_e", "event"),
        path,
        block(SITE, "log10_z", "station"),
        cells,
    )


def _report(
    frequency: float,
    frame: Any,
    event_column: str,
    solution: Solution | None,
    why: str | None,
) -> dict[str, Any]:
    """One row of the frequency table."""
    return {
        "frequency": frequency,
        "records": len(frame),
        "events": int(frame[event_column].nunique()) if len(frame) else 0,
        "stations": int(frame[_SITE_LABEL].nunique())
        if _SITE_LABEL in frame.columns
        else 0,
        "status": "solved" if solution is not None else why,
        "misfit": float(solution.misfit) if solution is not None else np.nan,
    }


def _prepare_all(
    table: Any,
    frequencies: Sequence[float],
    options: Mapping[str, Any],
    min_records: int,
) -> dict[float, tuple[Any, str | None]]:
    """Each frequency's usable rows, and why it cannot be solved, if so."""
    prepared: dict[float, tuple[Any, str | None]] = {}
    event_column = options.get("event_column", "event")
    for f in frequencies:
        rows = _at_frequency(table, f, options.get("frequency_column", "frequency"))
        try:
            frame = _prepared(
                rows,
                event_column=event_column,
                station_column=options.get("station_column", "station"),
                distance_column=options.get("distance_column", "rhyp"),
                plateau_column=options.get("amplitude_column", "log10_amplitude"),
                network_column=options.get("network_column", "network"),
                station_aliases=options.get("station_aliases"),
            )
        except ValueError as error:
            prepared[f] = (rows, str(error))
            continue
        prepared[f] = (frame, _status(frame, event_column, min_records))
    return prepared


def _wanted(
    table: Any, frequencies: Sequence[float] | None, column: str
) -> list[float]:
    """The frequencies to solve, each of which the table must have."""
    available = np.unique(table[column].to_numpy(dtype=np.float64))
    if frequencies is None:
        return [float(f) for f in available]
    wanted = sorted(float(f) for f in frequencies)
    absent = [
        f for f in wanted if not np.any(np.isclose(available, f, rtol=1e-9, atol=0.0))
    ]
    if absent:
        raise ValueError(
            f"no rows at {absent} Hz; the table's frequencies are "
            f"{np.round(available, 4).tolist()}"
        )
    return wanted


def invert_git(
    table: Any,
    *,
    frequencies: Sequence[float] | None = None,
    smoothing: float | Literal["auto"] = "auto",
    smoothing_frequency: float | None = None,
    smoothing_factors: Sequence[float] | None = None,
    nodes_km: ArrayLike | None = None,
    n_nodes: int | None = None,
    nodes_per_decade: float = NODES_PER_DECADE,
    reference_km: float | None = None,
    site_reference: SiteReference = "sum",
    min_records: int = 10,
    misfit: Misfit | str = "least_squares",
    algorithm: Algorithm | str = "direct",
    **options: Any,
) -> GeneralisedInversion:
    """Source, path and site spectra at each frequency of ``table``.

    ``table`` has one row per record and frequency (columns as in the guide).
    Each frequency is solved on its own, with the records it has; a frequency
    whose records fall into groups sharing no event or station, or that has
    fewer than ``min_records``, or whose levels the constraints do not fix,
    gets a ``status`` saying so and no values.

    Nodes are shared by every frequency: ``nodes_km``, or ``distance_nodes``
    over all distances. ``reference_km`` (default: the first node) is where
    the path is 1. ``smoothing="auto"`` picks the factor from an L-curve at
    ``smoothing_frequency`` (default: the frequency with the most records) and
    holds it at every frequency; with the default integral form one factor
    means the same smoothness at each. ``misfit`` and ``algorithm`` go to
    :meth:`~specmod.inversion.Problem.solve`; the other options are
    :func:`git_problem`'s keywords.
    """
    import pandas as pd  # noqa: PLC0415

    frequency_column = options.get("frequency_column", "frequency")
    distance_column = options.get("distance_column", "rhyp")
    event_column = options.get("event_column", "event")
    interpolation = options.get("interpolation", "log_distance")
    all_distances = table[distance_column].to_numpy(dtype=np.float64)
    nodes = (
        distance_nodes(all_distances, n_nodes, per_decade=nodes_per_decade)
        if nodes_km is None
        else np.asarray(nodes_km, dtype=np.float64)
    )
    reference = float(nodes[0] if reference_km is None else reference_km)
    wanted = _wanted(table, frequencies, frequency_column)
    common = {
        **options,
        "nodes_km": nodes,
        "reference_km": reference,
        "site_reference": site_reference,
    }

    prepared = _prepare_all(table, wanted, options, min_records)

    curve: LCurve | None = None
    if smoothing == "auto":
        solvable = [f for f, (frame, why) in prepared.items() if why is None]
        if not solvable:
            raise ValueError(
                "no frequency can be solved, so none to pick the smoothing at"
            )
        at = (
            max(solvable, key=lambda f: len(prepared[f][0]))
            if smoothing_frequency is None
            else float(smoothing_frequency)
        )
        curve = _scan(
            table,
            at,
            factors=smoothing_factors,
            misfit=misfit,
            algorithm=algorithm,
            options=common,
        )
        factor = curve.pick
    else:
        factor = float(smoothing)

    reports: list[dict[str, Any]] = []
    sources: list[Any] = []
    paths: list[Any] = []
    sites: list[Any] = []
    fields: list[Any] = []
    solutions: dict[float, Solution] = {}
    described: dict[float, str] = {}
    for f in wanted:
        frame, why = prepared[f]
        solution = None
        if why is None:
            try:
                problem, frame, described[f] = git_problem(
                    table, f, smoothing=factor, **common
                )
                solution = problem.solve(misfit, algorithm)
            except UnderdeterminedError as error:
                why = "undetermined: " + str(error).splitlines()[0]
            except ValueError as error:
                why = str(error)
        reports.append(_report(f, frame, event_column, solution, why))
        if solution is None:
            continue
        solutions[f] = solution
        parts = _frequency_tables(
            f, solution, frame[distance_column].to_numpy(dtype=np.float64), nodes
        )
        for store, part in zip((sources, paths, sites, fields), parts, strict=True):
            if part is not None:
                store.append(part)

    def stacked(parts: list[Any], columns: list[str]) -> Any:
        return (
            pd.concat(parts, ignore_index=True)
            if parts
            else pd.DataFrame(columns=columns)
        )

    return GeneralisedInversion(
        frequencies=pd.DataFrame(reports),
        sources=stacked(sources, ["event", "frequency", "log10_e", "stderr"]),
        paths=stacked(
            paths, ["frequency", "distance_km", "log10_p", "stderr", "covered"]
        ),
        sites=stacked(sites, ["station", "frequency", "log10_z", "stderr"]),
        reference_km=reference,
        site_reference=described,
        smoothing=factor,
        interpolation=interpolation,
        l_curve=curve,
        field=stacked(fields, ["frequency", "cell", "value", "stderr"])
        if fields
        else None,
        solutions=solutions,
    )


def _scan(
    table: Any,
    frequency: float,
    *,
    factors: Sequence[float] | None,
    misfit: Misfit | str,
    algorithm: Algorithm | str,
    options: Mapping[str, Any],
) -> LCurve:
    """The L-curve at one frequency, over factors around the smoothing scale."""
    import pandas as pd  # noqa: PLC0415

    problem, _, _ = git_problem(table, frequency, smoothing=1.0, **options)
    scale = _scale(problem, [PATH])
    if factors is None:
        low, high, count = SMOOTHING_SPAN
        factors = tuple(float(f) for f in scale * np.geomspace(low, high, count))
    rows = []
    for factor in sorted(float(f) for f in factors):
        problem, _, _ = git_problem(table, frequency, smoothing=factor, **options)
        solution = problem.solve(misfit, algorithm)
        mse = float(np.mean(solution.residuals**2))
        rows.append(
            {
                "smoothing": factor,
                "relative": factor / scale,
                "mse": mse,
                "misfit": math.sqrt(mse),
                "roughness": _penalty_norm(solution, problem),
            }
        )
    curve = pd.DataFrame(rows)
    pick = pick_smoothing(curve)
    if pick in (curve["smoothing"].iloc[0], curve["smoothing"].iloc[-1]):
        warnings.warn(
            f"the L-curve pick at {frequency:g} Hz, {pick:.3g}, is at the end of "
            f"the factors scanned; widen them or choose a factor by eye",
            stacklevel=3,
        )
    return LCurve(table=curve, pick=pick, scale=scale)


MOTION_POWER = {"displacement": 0, "velocity": 1, "acceleration": 2}


@dataclass(frozen=True)
class SourceFit:
    """An omega-squared model fitted to each event's source spectrum.

    ``table`` has one row per event: ``event``, ``log10_omega`` (the
    long-period level of :math:`E_i`, displacement, at the reference
    distance) with ``log10_omega_stderr``, ``m0``, ``mw`` with ``mw_stderr``,
    ``fc`` with ``fc_stderr``, ``frequencies`` (how many were fitted) and
    ``misfit`` (root mean square residual over those, in ``log10``). With
    ``known_mw``, ``offset`` is the mean of known minus fitted ``log10 M0``
    over the known events, ``offset_spread`` its standard deviation, and
    ``mw_calibrated`` is ``mw`` shifted by it.
    """

    table: Any
    solution: Solution
    offset: float = float("nan")
    offset_spread: float = float("nan")
    known: int = 0


def fit_sources(
    result: GeneralisedInversion,
    *,
    motion: Literal["displacement", "velocity", "acceleration"] = "displacement",
    gamma: float = 2.0,
    constants: MediumConstants | None = None,
    spreading: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
    events: Sequence[Hashable] | None = None,
    frequency_range: tuple[float, float] | None = None,
    known_mw: Mapping[Hashable, float] | None = None,
    attenuation: AttenuationFit | None = None,
    misfit: Misfit | str = "least_squares",
    algorithm: Algorithm | str = "direct",
) -> SourceFit:
    """Fit ``log10 E_i(f) = log10 Omega_i + n log10(2 pi f)
    - log10(1 + (f / fc_i)^gamma)`` to each event's source spectrum.

    ``motion`` sets ``n`` (0 for displacement spectra). Each value is weighted
    by its standard error from the inversion. :math:`M_0` is
    ``seismic_moment(Omega, reference_km)`` with ``constants`` and
    ``spreading`` (by default ``1/R``): the source spectrum is at the
    reference distance, so its level holds the spreading to it.

    The source spectrum also holds the anelastic decay over the reference
    distance; ``attenuation`` (from :func:`fit_attenuation`) removes it
    first.

    ``known_mw`` measures how far the site reference leaves the long-period
    level off: the mean of known minus fitted ``log10 M0`` over the known
    events. It is reported, and applied to every event as ``mw_calibrated``.
    It holds below the known events' corner frequencies, where their spectra
    are flat; it cannot correct the reference's error at higher frequencies,
    and leaves every ``fc`` as fitted.
    """
    import pandas as pd  # noqa: PLC0415

    if motion not in MOTION_POWER:
        raise ValueError(
            f"motion must be one of {sorted(MOTION_POWER)}, got {motion!r}"
        )
    rows = result.sources[np.isfinite(result.sources["stderr"])]
    if frequency_range is not None:
        low, high = frequency_range
        rows = rows[(rows["frequency"] >= low) & (rows["frequency"] <= high)]
    if events is not None:
        rows = rows[rows["event"].isin(set(events))]
    if rows.empty:
        raise ValueError("no source spectrum values to fit")
    event_code, labels = codes(rows["event"])
    frequency = rows["frequency"].to_numpy(dtype=np.float64)
    observed = rows["log10_e"].to_numpy(dtype=np.float64)
    if attenuation is not None:
        observed = observed - attenuation.reference_path(frequency)
    power = MOTION_POWER[motion]

    def model(params: Any, data: Any) -> jax.Array:
        level = params["log10_omega"][data["event"]]
        corner = 10.0 ** params["log10_fc"][data["event"]]
        shape = jnp.log10(1.0 + (data["frequency"] / corner) ** gamma)
        motion_term = power * jnp.log10(2.0 * jnp.pi * data["frequency"])
        return jnp.asarray(level + motion_term - shape)

    low_end = rows.sort_values("frequency").groupby("event").head(2)
    start_level = low_end.groupby("event")["log10_e"].mean() - power * np.log10(
        2 * np.pi * low_end.groupby("event")["frequency"].mean()
    )
    problem = Problem(
        parameters={"log10_omega": labels, "log10_fc": labels},
        terms=[Term("omega-squared", model)],
        data={"event": event_code, "frequency": frequency},
        observed=observed,
        sigma=rows["stderr"].to_numpy(dtype=np.float64),
        initial={
            "log10_omega": [float(start_level[e]) for e in labels],
            "log10_fc": float(np.log10(np.median(frequency))),
        },
    )
    solution = problem.solve(misfit, algorithm)
    level = solution.parameters["log10_omega"]
    level_err = solution.stderr["log10_omega"]
    log_fc = solution.parameters["log10_fc"]
    log_fc_err = solution.stderr["log10_fc"]
    m0 = seismic_moment(
        10.0**level,
        np.full(level.size, result.reference_km),
        constants=constants,
        spreading=spreading,  # type: ignore[arg-type]
    )
    residual = pd.Series(solution.residuals * problem.sigma).groupby(event_code)
    table = pd.DataFrame(
        {
            "event": labels,
            "log10_omega": level,
            "log10_omega_stderr": level_err,
            "m0": m0,
            "mw": moment_magnitude(m0),
            "mw_stderr": (2.0 / 3.0) * level_err,
            "fc": 10.0**log_fc,
            "fc_stderr": 10.0**log_fc * math.log(10.0) * log_fc_err,
            "frequencies": np.bincount(event_code, minlength=len(labels)),
            "misfit": np.sqrt(
                residual.apply(lambda r: float(np.mean(r**2)))
            ).to_numpy(),
        }
    )
    offset = spread = float("nan")
    known = 0
    if known_mw:
        present = [e for e in known_mw if e in set(labels)]
        if not present:
            raise KeyError(
                f"no known event has a fitted spectrum: {sorted(known_mw, key=str)}"
            )
        fitted = table.set_index("event").loc[present, "m0"].to_numpy()
        target = np.array([1.5 * float(known_mw[e]) + 9.1 for e in present])
        differences = target - np.log10(fitted)
        offset = float(np.mean(differences))
        spread = (
            float(np.std(differences, ddof=1)) if len(present) > 1 else float("nan")
        )
        known = len(present)
        table["mw_calibrated"] = table["mw"] + (2.0 / 3.0) * offset
    return SourceFit(
        table=table, solution=solution, offset=offset, offset_spread=spread, known=known
    )


@dataclass(frozen=True)
class AttenuationFit:
    """:math:`G(R)` and :math:`Q(f)` fitted to the path terms.

    ``spreading`` has ``distance_km``, ``log10_g`` and ``stderr`` at the path
    nodes, zero at the reference distance; ``slopes`` has each segment's
    ``low_km``, ``high_km``, ``slope`` (of ``log10 G`` against ``log10 R``)
    and ``stderr``; ``quality`` has ``frequency``, ``inverse_q`` with
    ``stderr``, and ``q``. ``velocity_km_s`` is the velocity the fit used.
    """

    spreading: Any
    slopes: Any
    quality: Any
    velocity_km_s: float
    reference_km: float
    solution: Solution

    def reference_path(self, frequency: ArrayLike) -> NDArray[np.float64]:
        """The anelastic decay from the source to the reference distance,
        ``-pi f R_ref log10(e) / (Q(f) beta)``, at the fitted frequencies."""
        f = np.asarray(frequency, dtype=np.float64)
        inverse_q = np.interp(
            f,
            self.quality["frequency"].to_numpy(),
            self.quality["inverse_q"].to_numpy(),
        )
        factor = math.pi * f * self.reference_km * math.log10(math.e)
        return np.asarray(-factor * inverse_q / self.velocity_km_s)


def _segments(
    distance: NDArray[np.float64], reference: float, hinges: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Columns whose combination with the slopes gives ``log10 G(R) -
    log10 G(R_ref)``, continuous and linear in ``log10 R`` between hinges."""
    x = np.log10(distance)
    x0 = math.log10(reference)
    columns = [x - x0]
    for hinge in np.log10(hinges):
        columns.append(np.maximum(x - hinge, 0.0) - max(x0 - hinge, 0.0))
    return np.column_stack(columns)


def fit_attenuation(
    result: GeneralisedInversion,
    *,
    velocity_km_s: float = 3.5,
    hinges_km: Sequence[float] = (),
    covered_only: bool = True,
    misfit: Misfit | str = "least_squares",
    algorithm: Algorithm | str = "direct",
) -> AttenuationFit:
    """Fit ``log10 P(R, f) = log10 G(R) - pi f (R - R_ref) log10(e) / (Q(f)
    beta)`` to the path terms.

    :math:`G` is frequency-independent: a power law, or power laws joined at
    ``hinges_km``, each segment's slope fitted, one at the reference distance.
    :math:`1/Q` takes one value per frequency. A free value of :math:`G` at
    each node would trade off exactly with a :math:`Q` proportional to
    frequency, since both are linear in distance, so :math:`G` is written with
    few slopes. Each path value is weighted by its standard error; the values
    at one frequency are correlated through the smoothing, which these weights
    ignore, so the standard errors are approximate. ``covered_only`` leaves
    out nodes beyond a frequency's distances.
    """
    import pandas as pd  # noqa: PLC0415

    rows = result.paths[np.isfinite(result.paths["stderr"])]
    if covered_only:
        rows = rows[rows["covered"]]
    reference = result.reference_km
    rows = rows[~np.isclose(rows["distance_km"], reference)]
    rows = rows[rows["stderr"] > 0]
    hinges = np.sort(np.asarray(hinges_km, dtype=np.float64))
    freq_code, freq_labels = codes(rows["frequency"])
    frequency = rows["frequency"].to_numpy(dtype=np.float64)
    distance = rows["distance_km"].to_numpy(dtype=np.float64)
    anelastic = -math.pi * frequency * (distance - reference) * math.log10(math.e)
    anelastic = anelastic / velocity_km_s
    design = _segments(distance, reference, hinges)
    edges = np.concatenate(
        [
            [result.paths["distance_km"].min()],
            hinges,
            [result.paths["distance_km"].max()],
        ]
    )
    segment_labels = [f"{lo:g}-{hi:g} km" for lo, hi in itertools.pairwise(edges)]

    problem = Problem(
        parameters={"slope": segment_labels, "inverse_q": freq_labels},
        terms=[
            Term("spreading", lambda p, d: jnp.asarray(d["design"]) @ p["slope"]),
            Term(
                "anelastic",
                lambda p, d: d["anelastic"] * p["inverse_q"][d["frequency"]],
            ),
        ],
        data={"frequency": freq_code, "anelastic": anelastic, **{"design": design}},
        observed=rows["log10_p"].to_numpy(dtype=np.float64),
        sigma=rows["stderr"].to_numpy(dtype=np.float64),
        initial={"slope": -1.0},
    )
    solution = problem.solve(misfit, algorithm)
    nodes = np.sort(result.paths["distance_km"].unique())
    at_nodes = _segments(nodes, reference, hinges)
    lo, hi = problem._block("slope")
    covariance = solution.covariance[lo:hi, lo:hi]
    inverse_q = solution.parameters["inverse_q"]
    with np.errstate(divide="ignore"):
        q = np.where(inverse_q > 0, 1.0 / inverse_q, np.inf)
    return AttenuationFit(
        spreading=pd.DataFrame(
            {
                "distance_km": nodes,
                "log10_g": at_nodes @ solution.parameters["slope"],
                "stderr": np.sqrt(
                    np.einsum("ij,jk,ik->i", at_nodes, covariance, at_nodes)
                ),
            }
        ),
        slopes=pd.DataFrame(
            {
                "low_km": edges[:-1],
                "high_km": edges[1:],
                "slope": np.cumsum(solution.parameters["slope"]),
                "stderr": np.sqrt(
                    np.diag(
                        np.tril(np.ones((hi - lo, hi - lo)))
                        @ covariance
                        @ np.tril(np.ones((hi - lo, hi - lo))).T
                    )
                ),
            }
        ),
        quality=pd.DataFrame(
            {
                "frequency": freq_labels,
                "inverse_q": inverse_q,
                "stderr": solution.stderr["inverse_q"],
                "q": q,
            }
        ),
        velocity_km_s=velocity_km_s,
        reference_km=reference,
        solution=solution,
    )
