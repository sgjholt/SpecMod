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

from ..magnitude import (
    LayeredMedium,
    MediumConstants,
    seismic_moment,
    source_constants,
)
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
    ``depths`` is each event's source depth in km, from the table's depth
    column where it has one, for :func:`fit_sources` with a medium.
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
    depths: Mapping[Hashable, float] = dataclass_field(default_factory=dict)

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


def _reference_count(reference: SiteReference, frame: Any) -> int:
    """How many stations a frequency's site reference averages over."""
    if _SITE_LABEL not in frame.columns:
        return 0
    present = set(frame[_SITE_LABEL])
    if isinstance(reference, str):
        return len(present) if reference == "sum" else int(reference in present)
    return sum(1 for label in reference if label in present)


def _check_reference(
    reference: SiteReference, prepared: Mapping[float, tuple[Any, str | None]]
) -> None:
    """Refuse reference stations the table never has; warn when a sum
    reference averages over different stations at different frequencies."""
    sets = [
        frozenset(frame[_SITE_LABEL])
        for frame, why in prepared.values()
        if why is None and _SITE_LABEL in frame.columns
    ]
    if not sets:
        return
    seen = frozenset().union(*sets)
    if isinstance(reference, str) and reference == "sum":
        if len(set(sets)) > 1:
            sizes = sorted({len(s) for s in sets})
            warnings.warn(
                f"the sum reference averages over different stations at "
                f"different frequencies ({sizes[0]} to {sizes[-1]} stations): "
                f"its level can step between frequencies. The frequency table's "
                f"reference_stations column gives the count at each",
                stacklevel=3,
            )
        return
    labels = [reference] if isinstance(reference, str) else list(reference)
    missing = [label for label in labels if label not in seen]
    if missing:
        raise ValueError(
            f"reference stations not in the table at any frequency: {missing}. "
            f"Site labels are NET.STA, for instance {sorted(seen)[:3]}"
        )


def _near(frame: Any, nodes: NDArray[np.float64], distance: float, column: str) -> int:
    """Records between the nodes either side of ``distance``: those that
    inform the path there."""
    if column not in frame.columns or not len(frame):
        return 0
    position = int(np.searchsorted(nodes, distance))
    low = nodes[max(position - 1, 0)]
    high = nodes[min(position + 1, nodes.size - 1)]
    r = frame[column].to_numpy(dtype=np.float64)
    return int(((r >= low) & (r <= high)).sum())


def _reference_distance(
    prepared: Mapping[float, tuple[Any, str | None]],
    nodes: NDArray[np.float64],
    column: str,
    records: int,
) -> float:
    """The smallest node with at least ``records`` records between its
    neighbouring nodes at every frequency that can be solved."""
    frames = [frame for frame, why in prepared.values() if why is None]
    if not frames:
        return float(nodes[0])
    for node in nodes:
        if min(_near(frame, nodes, float(node), column) for frame in frames) >= records:
            return float(node)
    raise ValueError(
        f"no node has {records} records between its neighbours at every "
        f"frequency; pass reference_km, or a smaller reference_records"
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
    reference_records: int = 20,
    site_reference: SiteReference = "sum",
    min_records: int = 10,
    depth_column: str = "depth_km",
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
    over all distances. ``reference_km`` is where the path is 1; by default
    the smallest node with at least ``reference_records`` records between its
    neighbouring nodes at every frequency that can be solved, so the path is
    pinned where the data hold it. ``result.reference_km`` is the distance
    used, and the frequency table's ``reference_records`` the count at each.
    ``smoothing="auto"`` picks the factor from an L-curve at
    ``smoothing_frequency`` (default: the frequency with the most records) and
    holds it at every frequency; with the default integral form one factor
    means the same smoothness at each. ``misfit`` and ``algorithm`` go to
    :meth:`~specmod.inversion.Problem.solve`; the other options are
    :func:`git_problem`'s keywords. Each event's source depth is kept from
    ``depth_column`` where the table has it, as ``result.depths``.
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
    wanted = _wanted(table, frequencies, frequency_column)
    prepared = _prepare_all(table, wanted, options, min_records)
    _check_reference(site_reference, prepared)
    reference = (
        _reference_distance(prepared, nodes, distance_column, reference_records)
        if reference_km is None
        else float(reference_km)
    )
    common = {
        **options,
        "nodes_km": nodes,
        "reference_km": reference,
        "site_reference": site_reference,
    }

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
        reports.append(
            {
                **_report(f, frame, event_column, solution, why),
                "reference_records": _near(frame, nodes, reference, distance_column),
                "reference_stations": _reference_count(site_reference, frame),
            }
        )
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
        depths=_depths(table, event_column, depth_column),
    )


def _depths(table: Any, event_column: str, depth_column: str) -> dict[Hashable, float]:
    """Each event's source depth, where the table has a finite one."""
    if depth_column not in table.columns:
        return {}
    first = table.groupby(event_column)[depth_column].first()
    return {e: float(d) for e, d in first.items() if np.isfinite(d)}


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

#: How far beyond an event's band the corner-frequency grid reaches, as a
#: factor on either side.
FC_GRID_REACH = 3.0


@dataclass(frozen=True)
class SourceFit:
    """An omega-squared model fitted to each event's source spectrum.

    ``table`` has one row per event: ``event``, ``log10_omega`` (the
    long-period level of :math:`E_i`, displacement, at the reference
    distance) with ``log10_omega_stderr``, ``m0``, ``mw`` with ``mw_stderr``,
    ``fc`` with ``fc_stderr``, ``fc_lower`` and ``fc_upper`` (where the fit is
    within ``fc_interval`` in chi-square of its best), ``fc_status``,
    ``frequencies`` and ``misfit``. ``fc_status`` is ``"resolved"`` when that
    interval closes inside the corner grid (a third of the lowest frequency
    fitted to three times the highest); ``"above band"`` when it stays open upward
    (``fc`` is ``nan`` and ``fc_lower`` a lower limit); ``"below band"`` when
    it stays open downward (``fc_upper`` an upper limit, and ``mw`` is
    ``nan``, the level being unresolved); ``"unresolved"`` when open both
    ways. With ``known_mw``, ``offset`` is the mean of known minus fitted
    ``log10 M0`` over the known events, ``offset_spread`` its standard
    deviation, and ``mw_calibrated`` is ``mw`` shifted by it. ``correction``,
    with the shared correction on, has ``frequency``, ``c`` and ``stderr``.
    """

    table: Any
    solution: Solution | None
    offset: float = float("nan")
    offset_spread: float = float("nan")
    known: int = 0
    correction: Any = None


def _shape(
    frequency: NDArray[np.float64], log_fc: NDArray[np.float64], gamma: float
) -> NDArray[np.float64]:
    """``log10(1 + (f / fc)^gamma)`` for every corner (rows) and frequency."""
    ratio = frequency[None, :] / 10.0 ** log_fc[:, None]
    return np.asarray(np.log10(1.0 + ratio**gamma))


def _profile(
    y: NDArray[np.float64],
    weight: NDArray[np.float64],
    frequency: NDArray[np.float64],
    grid: NDArray[np.float64],
    gamma: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Chi-square and the best level at each corner of ``grid``, the level
    solved exactly for each. ``y`` has the motion term and any correction
    taken off."""
    shape = _shape(frequency, grid, gamma)
    level = ((y[None, :] + shape) * weight).sum(axis=1) / weight.sum()
    chi2 = (((y[None, :] + shape - level[:, None]) ** 2) * weight).sum(axis=1)
    return chi2, level


def _corner_grid(frequency: NDArray[np.float64]) -> NDArray[np.float64]:
    low = math.log10(frequency.min() / FC_GRID_REACH)
    high = math.log10(frequency.max() * FC_GRID_REACH)
    return np.linspace(low, high, 241)


def _interval(
    chi2: NDArray[np.float64], grid: NDArray[np.float64], width: float
) -> tuple[float, float, bool, bool]:
    """The corners within ``width`` of the best chi-square, and whether that
    range stays open at the bottom or the top of the grid."""
    inside = np.flatnonzero(chi2 <= chi2.min() + width)
    low, high = int(inside.min()), int(inside.max())
    return float(grid[low]), float(grid[high]), low == 0, high == grid.size - 1


def _grid_fits(
    rows: Any,
    correction: NDArray[np.float64],
    frequency_code: NDArray[np.int64],
    *,
    gamma: float,
    power: int,
    width: float,
    fixed: Mapping[Hashable, float] | None = None,
) -> dict[Hashable, dict[str, Any]]:
    """Each event's corner and level by grid search, given the correction;
    an event in ``fixed`` keeps that level and fits its corner alone."""
    fits: dict[Hashable, dict[str, Any]] = {}
    fixed = fixed or {}
    for event, part in rows.groupby("event", sort=True):
        index = part.index.to_numpy()
        f = part["frequency"].to_numpy(dtype=np.float64)
        y = (
            part["log10_e"].to_numpy(dtype=np.float64)
            - power * np.log10(2 * np.pi * f)
            - correction[frequency_code[index]]
        )
        weight = 1.0 / part["stderr"].to_numpy(dtype=np.float64) ** 2
        grid = _corner_grid(f)
        if event in fixed:
            level = np.full(grid.size, float(fixed[event]))
            shape = _shape(f, grid, gamma)
            chi2 = (((y[None, :] + shape - level[:, None]) ** 2) * weight).sum(axis=1)
        else:
            chi2, level = _profile(y, weight, f, grid, gamma)
        best = int(np.argmin(chi2))
        low, high, open_low, open_high = _interval(chi2, grid, width)
        if open_low and open_high:
            status = "unresolved"
        elif open_high:
            status = "above band"
        elif open_low:
            status = "below band"
        else:
            status = "resolved"
        fits[event] = {
            "log_fc": float(grid[best]),
            "level": float(level[best]),
            "low": low,
            "high": high,
            "status": status,
            "f_low": float(f.min()),
            "fixed": event in fixed,
        }
    return fits


def _alternate(
    rows: Any,
    frequency_code: NDArray[np.int64],
    n_frequencies: int,
    *,
    gamma: float,
    power: int,
    shared: bool,
    width: float,
    fixed: Mapping[Hashable, float] | None = None,
) -> tuple[dict[Hashable, dict[str, Any]], NDArray[np.float64]]:
    """Grid fits per event, alternated with the shared correction's weighted
    mean residual per frequency (zero at the lowest), to convergence."""
    correction = np.zeros(n_frequencies)
    fits = _grid_fits(
        rows,
        correction,
        frequency_code,
        gamma=gamma,
        power=power,
        width=width,
        fixed=fixed,
    )
    if not shared:
        return fits, correction
    f = rows["frequency"].to_numpy(dtype=np.float64)
    weight = 1.0 / rows["stderr"].to_numpy(dtype=np.float64) ** 2
    for _ in range(100):
        level = rows["event"].map({e: v["level"] for e, v in fits.items()})
        log_fc = rows["event"].map({e: v["log_fc"] for e, v in fits.items()})
        usable = (
            rows["event"]
            .map(
                {e: v["fixed"] or v["status"] != "below band" for e, v in fits.items()}
            )
            .to_numpy(dtype=bool)
        )
        model = (
            level.to_numpy()
            + power * np.log10(2 * np.pi * f)
            - np.log10(1 + (f / 10.0 ** log_fc.to_numpy()) ** gamma)
        )
        residual = rows["log10_e"].to_numpy() - model
        total = np.bincount(
            frequency_code[usable],
            weights=(weight * residual)[usable],
            minlength=n_frequencies,
        )
        norm = np.bincount(
            frequency_code[usable], weights=weight[usable], minlength=n_frequencies
        )
        # ``residual`` is observed minus the events' model, the correction
        # not subtracted, so its weighted mean is the new correction itself.
        new = np.where(norm > 0, total / np.where(norm > 0, norm, 1.0), 0.0)
        new = new - new[0]
        change = float(np.max(np.abs(new - correction)))
        correction = new
        fits = _grid_fits(
            rows,
            correction,
            frequency_code,
            gamma=gamma,
            power=power,
            width=width,
            fixed=fixed,
        )
        if change < 1e-6:
            break
    return fits, correction


def _uses_sum(result: GeneralisedInversion) -> bool:
    return bool(result.site_reference) and all(
        text.startswith("mean of all") for text in result.site_reference.values()
    )


FrequencyRange = (
    tuple[float, float]
    | Mapping[Hashable, tuple[float, float]]
    | Callable[[float], tuple[float, float]]
)

#: A known event's plateau counts as in the band, for the level offset, when
#: its corner (or the lower limit of it) is at least this factor above the
#: lowest frequency fitted.
PLATEAU_FACTOR = 2.0


def _log10_conversion_at(
    reference_km: float,
    constants: MediumConstants | None,
    spreading: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
) -> float:
    """``log10 M0`` of a unit level at the reference distance."""
    unit = seismic_moment(
        np.array([1.0]),
        np.array([reference_km]),
        constants=constants,
        spreading=spreading,  # type: ignore[arg-type]
    )
    return float(np.log10(unit[0]))


def _event_conversion(
    events: Sequence[Hashable],
    reference_km: float,
    *,
    constants: MediumConstants | None,
    medium: LayeredMedium | None,
    depths: Mapping[Hashable, float],
    spreading: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None,
) -> tuple[dict[Hashable, float], dict[Hashable, str]]:
    """Each event's ``log10 M0`` of a unit level at the reference distance,
    with the constants at its source depth, and where they came from."""
    if medium is not None and not depths:
        raise ValueError(
            "a medium was given but no event has a source depth: pass depths, "
            "or give invert_git a table with a depth column"
        )
    log_conversion: dict[Hashable, float] = {}
    labels: dict[Hashable, str] = {}
    for event in events:
        depth = depths.get(event) if medium is not None else None
        at_source, labels[event] = source_constants(medium, depth, fallback=constants)
        log_conversion[event] = _log10_conversion_at(reference_km, at_source, spreading)
    return log_conversion, labels


def _plateau_in_band(fit: Mapping[str, Any]) -> bool:
    if fit["status"] == "resolved":
        corner = fit["log_fc"]
    elif fit["status"] == "above band":
        corner = fit["low"]
    else:
        return False
    return bool(10.0**corner >= PLATEAU_FACTOR * fit["f_low"])


def _offset(
    levels: Mapping[Hashable, float],
    fits: Mapping[Hashable, Mapping[str, Any]],
    known_mw: Mapping[Hashable, float],
    log_conversion: Mapping[Hashable, float],
) -> tuple[float, float, int]:
    """Mean and spread of known minus fitted ``log10 M0`` over the known
    events whose plateau is in the band and whose level was fitted."""
    usable = [
        e
        for e in known_mw
        if e in levels
        and np.isfinite(levels[e])
        and e in fits
        and not fits[e]["fixed"]
        and _plateau_in_band(fits[e])
    ]
    if not usable:
        return float("nan"), float("nan"), 0
    differences = np.array(
        [
            1.5 * float(known_mw[e]) + 9.1 - (levels[e] + log_conversion[e])
            for e in usable
        ]
    )
    spread = float(np.std(differences, ddof=1)) if len(usable) > 1 else float("nan")
    return float(np.mean(differences)), spread, len(usable)


def _select_frequencies(
    rows: Any,
    frequency_range: FrequencyRange | None,
    magnitude: Callable[[], Mapping[Hashable, float]],
) -> Any:
    """The rows each event's frequency range keeps."""
    if frequency_range is None:
        return rows
    if isinstance(frequency_range, tuple):
        low, high = frequency_range
        keep = (rows["frequency"] >= low) & (rows["frequency"] <= high)
        return rows[keep].reset_index(drop=True)
    if isinstance(frequency_range, Mapping):
        ranges = dict(frequency_range)
    else:
        mw = magnitude()
        ranges = {e: frequency_range(float(m)) for e, m in mw.items() if np.isfinite(m)}
    low = rows["event"].map({e: r[0] for e, r in ranges.items()}).fillna(-np.inf)
    high = rows["event"].map({e: r[1] for e, r in ranges.items()}).fillna(np.inf)
    keep = (rows["frequency"] >= low) & (rows["frequency"] <= high)
    return rows[keep].reset_index(drop=True)


def fit_sources(
    result: GeneralisedInversion,
    *,
    motion: Literal["displacement", "velocity", "acceleration"] = "displacement",
    gamma: float = 2.0,
    constants: MediumConstants | None = None,
    medium: LayeredMedium | None = None,
    depths: Mapping[Hashable, float] | None = None,
    spreading: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
    events: Sequence[Hashable] | None = None,
    frequency_range: FrequencyRange | None = None,
    known_mw: Mapping[Hashable, float] | None = None,
    fixed_mw: Mapping[Hashable, float] | None = None,
    attenuation: AttenuationFit | None = None,
    correction: bool | None = None,
    fc_interval: float = 4.0,
    min_events: int = 3,
    min_corner_range: float = 0.3,
    misfit: Misfit | str = "least_squares",
    algorithm: Algorithm | str = "direct",
) -> SourceFit:
    """Fit ``log10 E_i(f) = log10 Omega_i + n log10(2 pi f)
    - log10(1 + (f / fc_i)^gamma) + c(f)`` to each event's source spectrum.

    ``motion`` sets ``n`` (0 for displacement spectra). Each value is weighted
    by its standard error from the inversion. :math:`M_0` is
    ``seismic_moment(Omega, reference_km)`` with ``constants`` and
    ``spreading`` (by default ``1/R``): the source spectrum is at the
    reference distance, so its level holds the spreading to it. With
    ``medium``, each event's constants are the medium's at its source depth
    (``depths``, by default ``result.depths``), the other fields from
    ``constants``; an event without a depth keeps ``constants``, and without
    a medium every event does. The table's ``medium`` column says which. The
    same constants turn every moment into a level and back: ``m0``, the
    known-Mw offset and ``fixed_mw``. The source
    spectrum also holds the anelastic decay over the reference distance;
    ``attenuation`` (from :func:`fit_attenuation`) removes it first.

    ``frequency_range`` limits the frequencies fitted: one ``(low, high)``
    for every event, a mapping from event to its own range, or a function
    from Mw to a range, applied with each event's Mw from ``fixed_mw``,
    ``known_mw``, or a first fit over every frequency.

    Each event's corner is first found on a grid from a third of its lowest
    frequency to three times its highest, the level solved exactly at each
    corner, so no step can diverge. ``fc_lower`` and ``fc_upper`` bound the
    corners whose fit is within ``fc_interval`` (4, about two standard
    errors) in chi-square of the best. Where that range stays open up to an
    end of the grid, the band does not resolve the corner: ``fc_status`` says
    which way, and ``fc`` is ``nan``.
    The resolved events, and the levels of those whose corner lies above the
    band, are then refined together by :meth:`~specmod.inversion.Problem.solve`
    with ``misfit`` and ``algorithm``, from the grid's values, for their
    standard errors.

    ``correction`` adds ``c(f)``, one value per frequency shared by every
    event, zero at the lowest frequency: what a site reference puts into every
    source spectrum, such as the mean kappa of a sum-to-zero reference. It is
    on by default when the inversion's site reference was the sum, off
    otherwise. It assumes every event shares the falloff ``gamma``, and the
    data fix it only through events of different corners: it is refused with
    fewer than ``min_events`` resolved corners or a spread of them under
    ``min_corner_range`` in ``log10``.

    ``known_mw`` measures how far the site reference leaves the long-period
    level off: the mean of known minus fitted ``log10 M0`` over the known
    events whose plateau lies in the band (corner at least twice the lowest
    frequency fitted). It is reported, and applied to every event as
    ``mw_calibrated``. It leaves every ``fc`` as fitted.

    ``fixed_mw`` holds an event's moment, leaving its corner as the only free
    value: for events too large for the band to show their plateau. The
    spectra carry the offset ``known_mw`` measures, so the fixed moment is put
    on that level, which needs ``known_mw`` events with their plateau in the
    band. ``mw_calibrated`` is then the fixed Mw for those events.
    """
    if motion not in MOTION_POWER:
        raise ValueError(
            f"motion must be one of {sorted(MOTION_POWER)}, got {motion!r}"
        )
    rows = result.sources[np.isfinite(result.sources["stderr"])]
    rows = rows[rows["stderr"] > 0]
    if events is not None:
        rows = rows[rows["event"].isin(set(events))]
    rows = rows.reset_index(drop=True)
    if attenuation is not None:
        rows = rows.assign(
            log10_e=rows["log10_e"]
            - attenuation.reference_path(rows["frequency"].to_numpy())
        )
    shared = _uses_sum(result) if correction is None else bool(correction)
    power = MOTION_POWER[motion]
    log_conversion, medium_labels = _event_conversion(
        sorted(rows["event"].unique(), key=str),
        result.reference_km,
        constants=constants,
        medium=medium,
        depths=result.depths if depths is None else depths,
        spreading=spreading,
    )
    known = dict(known_mw or {})
    fixed = dict(fixed_mw or {})
    settings = {"gamma": gamma, "power": power, "shared": shared, "width": fc_interval}

    def first_magnitudes() -> dict[Hashable, float]:
        code, labels = codes(rows["frequency"])
        fits, _ = _alternate(rows, code, len(labels), **settings)  # type: ignore[arg-type]
        levels = {e: v["level"] for e, v in fits.items()}
        offset, _, n = _offset(levels, fits, known, log_conversion)
        shift = offset if n else 0.0
        out = {
            e: (2.0 / 3.0) * (levels[e] + log_conversion[e] + shift - 9.1) for e in fits
        }
        out.update({e: float(m) for e, m in known.items()})
        out.update({e: float(m) for e, m in fixed.items()})
        return out

    rows = _select_frequencies(rows, frequency_range, first_magnitudes)
    if rows.empty:
        raise ValueError("no source spectrum values to fit")
    frequency_code, frequencies = codes(rows["frequency"])
    fits, start_correction = _alternate(
        rows,
        frequency_code,
        len(frequencies),
        **settings,  # type: ignore[arg-type]
    )
    levels: dict[Hashable, float] = {}
    if fixed:
        missing = [e for e in fixed if e not in fits]
        if missing:
            raise KeyError(f"events in fixed_mw without a source spectrum: {missing}")
        offset, _, n = _offset(
            {e: v["level"] for e, v in fits.items()}, fits, known, log_conversion
        )
        if n == 0:
            raise ValueError(
                "fixed_mw needs known_mw events whose plateau lies in the band: the "
                "spectra's level differs from the true moments by an offset they "
                "measure, and a fixed moment must be put on that level"
            )
        levels = {
            e: 1.5 * float(m) + 9.1 - log_conversion[e] - offset
            for e, m in fixed.items()
        }
        fits, start_correction = _alternate(
            rows,
            frequency_code,
            len(frequencies),
            fixed=levels,
            **settings,  # type: ignore[arg-type]
        )
    if shared:
        _check_correction(fits, min_events, min_corner_range)
    solution = _refine(
        rows,
        fits,
        frequency_code,
        frequencies,
        start_correction,
        gamma=gamma,
        power=power,
        shared=shared,
        levels=levels,
        misfit=misfit,
        algorithm=algorithm,
    )
    return _source_table(
        rows,
        fits=fits,
        solution=solution,
        frequencies=frequencies,
        shared=shared,
        levels=levels,
        log_conversion=log_conversion,
        medium_labels=medium_labels,
        known_mw=known,
        fixed_mw=fixed,
    )


def _check_correction(
    fits: Mapping[Hashable, Mapping[str, Any]], min_events: int, min_range: float
) -> None:
    """Refuse the shared correction when too few corners of different sizes
    fix it."""
    corners = [v["log_fc"] for v in fits.values() if v["status"] == "resolved"]
    spread = max(corners) - min(corners) if corners else 0.0
    if len(corners) < min_events or spread < min_range:
        raise ValueError(
            f"the shared correction c(f) needs events of different corner "
            f"frequencies: {len(corners)} resolved corners spanning "
            f"{spread:.2f} in log10, against min_events={min_events} and "
            f"min_corner_range={min_range}. Pass correction=False, or "
            f"use a site reference of known response"
        )


def _refine(
    rows: Any,
    fits: Mapping[Hashable, Mapping[str, Any]],
    frequency_code: NDArray[np.int64],
    frequencies: Sequence[Hashable],
    correction: NDArray[np.float64],
    *,
    gamma: float,
    power: int,
    shared: bool,
    levels: Mapping[Hashable, float],
    misfit: Misfit | str,
    algorithm: Algorithm | str,
) -> Solution:
    """Levels, resolved corners and the correction refined together from the
    grid's values. Events whose level is unresolved are left out; those with a
    corner above the band keep it at the grid's value; those in ``levels``
    keep that level."""

    def kept(e: Hashable) -> bool:
        status = fits[e]["status"]
        if e in levels:
            return bool(status != "unresolved")
        return bool(status in ("resolved", "above band"))

    keep = rows["event"].map({e: kept(e) for e in fits}).to_numpy(dtype=bool)
    part = rows[keep].reset_index(drop=True)
    code = frequency_code[keep]
    free_labels = tuple(sorted({e for e in part["event"] if e not in levels}, key=str))
    free_position = {e: i for i, e in enumerate(free_labels)}
    corner_labels = tuple(
        sorted({e for e in part["event"] if fits[e]["status"] == "resolved"}, key=str)
    )
    corner_position = {e: i for i, e in enumerate(corner_labels)}
    events = part["event"].tolist()

    def column(values: list[float], dtype: Any = np.float64) -> NDArray[Any]:
        return np.asarray(values, dtype=dtype)

    data = {
        "event": column([free_position.get(e, 0) for e in events], np.int64),
        "is_fixed": column([float(e in levels) for e in events]),
        "fixed_level": column([float(levels.get(e, 0.0)) for e in events]),
        "frequency": part["frequency"].to_numpy(dtype=np.float64),
        "code": code,
        "has_corner": column([float(e in corner_position) for e in events]),
        "corner": column([corner_position.get(e, 0) for e in events], np.int64),
        "fixed_fc": column([fits[e]["log_fc"] for e in events]),
    }

    def model(params: Any, d: Any) -> jax.Array:
        f = d["frequency"]
        log_fc = d["fixed_fc"]
        if corner_labels:
            log_fc = (
                d["has_corner"] * params["log10_fc"][d["corner"]]
                + (1.0 - d["has_corner"]) * d["fixed_fc"]
            )
        level = d["fixed_level"]
        if free_labels:
            level = (
                d["is_fixed"] * d["fixed_level"]
                + (1.0 - d["is_fixed"]) * params["log10_omega"][d["event"]]
            )
        value = (
            level
            + power * jnp.log10(2.0 * jnp.pi * f)
            - jnp.log10(1.0 + (f / 10.0**log_fc) ** gamma)
        )
        if shared:
            value = value + params["correction"][d["code"]]
        return jnp.asarray(value)

    parameters: dict[str, Sequence[Hashable]] = {}
    initial: dict[str, Any] = {}
    if free_labels:
        parameters["log10_omega"] = free_labels
        initial["log10_omega"] = [fits[e]["level"] for e in free_labels]
    if corner_labels:
        parameters["log10_fc"] = corner_labels
        initial["log10_fc"] = [fits[e]["log_fc"] for e in corner_labels]
    constraints: list[Constraint] = []
    if shared:
        parameters["correction"] = tuple(frequencies)
        initial["correction"] = correction
        constraints.append(hard("lowest frequency", lambda p: p["correction"][:1]))
    if not parameters:
        raise ValueError("no event has a level or corner to fit")
    problem = Problem(
        parameters=parameters,
        terms=[Term("omega-squared", model)],
        data=data,
        observed=part["log10_e"].to_numpy(dtype=np.float64),
        sigma=part["stderr"].to_numpy(dtype=np.float64),
        constraints=constraints,
        initial=initial,
    )
    try:
        return problem.solve(misfit, algorithm)
    except UnderdeterminedError as error:
        if shared:
            raise ValueError(
                "the shared correction c(f) is not fixed by these spectra: "
                + str(error).splitlines()[0]
            ) from None
        raise


def _by_label(
    solution: Solution, block: str
) -> tuple[dict[Hashable, float], dict[Hashable, float]]:
    """A block's values and standard errors by label; empty if absent."""
    if block not in solution.parameters:
        return {}, {}
    labels = solution.labels[block]
    return (
        dict(zip(labels, solution.parameters[block].tolist(), strict=True)),
        dict(zip(labels, solution.stderr[block].tolist(), strict=True)),
    )


def _source_table(
    rows: Any,
    *,
    fits: Mapping[Hashable, Mapping[str, Any]],
    solution: Solution,
    frequencies: Sequence[Hashable],
    shared: bool,
    levels: Mapping[Hashable, float],
    log_conversion: Mapping[Hashable, float],
    medium_labels: Mapping[Hashable, str],
    known_mw: Mapping[Hashable, float],
    fixed_mw: Mapping[Hashable, float],
) -> SourceFit:
    """The per-event table, the correction and the known-Mw offset."""
    import pandas as pd  # noqa: PLC0415

    events = sorted(fits, key=str)
    level, level_err = _by_label(solution, "log10_omega")
    level.update({e: float(v) for e, v in levels.items()})
    level_err.update(dict.fromkeys(levels, 0.0))
    corner, corner_err = _by_label(solution, "log10_fc")
    fitted_rows = rows["event"].isin(set(level))
    residual = pd.Series(solution.residuals).groupby(
        rows.loc[fitted_rows, "event"].to_numpy()
    )
    rms = residual.apply(lambda r: float(np.sqrt(np.mean(r**2)))).to_dict()
    nan = float("nan")
    records = []
    for event in events:
        fit = fits[event]
        log_fc = corner.get(event, nan)
        omega = level.get(event, nan)
        records.append(
            {
                "event": event,
                "log10_omega": omega,
                "log10_omega_stderr": level_err.get(event, nan),
                "m0": 10.0 ** (omega + log_conversion[event]),
                "mw": (2.0 / 3.0) * (omega + log_conversion[event] - 9.1),
                "mw_stderr": (2.0 / 3.0) * level_err.get(event, nan),
                "mw_fixed": event in levels,
                "medium": medium_labels[event],
                "fc": 10.0**log_fc,
                "fc_stderr": 10.0**log_fc * math.log(10.0) * corner_err.get(event, nan),
                "fc_lower": nan
                if fit["status"] in ("below band", "unresolved")
                else 10.0 ** fit["low"],
                "fc_upper": nan
                if fit["status"] in ("above band", "unresolved")
                else 10.0 ** fit["high"],
                "fc_status": fit["status"],
                "frequencies": int((rows["event"] == event).sum()),
                "misfit": rms.get(event, nan),
            }
        )
    table = pd.DataFrame(records)

    correction_table = None
    if shared:
        correction_table = pd.DataFrame(
            {
                "frequency": list(frequencies),
                "c": solution.parameters["correction"],
                "stderr": solution.stderr["correction"],
            }
        )
    offset, spread, known = _offset(level, fits, known_mw, log_conversion)
    if known_mw:
        if not known:
            raise ValueError(
                f"no known event has its plateau in the band, to measure the level "
                f"offset: {sorted(known_mw, key=str)}"
            )
        table["mw_calibrated"] = table["mw"] + (2.0 / 3.0) * offset
        given = table["event"].map(fixed_mw)
        table["mw_calibrated"] = given.where(given.notna(), table["mw_calibrated"])
    return SourceFit(
        table=table,
        solution=solution,
        offset=offset,
        offset_spread=spread,
        known=known,
        correction=correction_table,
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
