"""Spreading and site terms from long-period plateaus of many events.

Each observation is one station's plateau from one event:

.. math::

    \\log_{10}\\Omega_{ij} = \\log_{10} M_{0,i} - \\log_{10} K_i
        + g(R_{ij}) + S_j

:math:`g` is :math:`\\log_{10} G` at distance nodes, interpolated linearly in
:math:`\\log_{10} R` (or in :math:`R`) between them, the form
:class:`specmod.spreading.Tabulated` reads back. :math:`S_j` is the station
correction :func:`specmod.magnitude.station_moments` applies, and
:math:`K_i = 4\\pi\\rho\\beta^3 R_0 / (\\Theta F)` comes from
:class:`specmod.magnitude.MediumConstants`, or from a layered medium at each
event's source depth.

The three blocks trade off: a constant added to every :math:`\\log_{10} M_0`
and taken from every :math:`g` changes no prediction, and likewise for
:math:`S_j` against :math:`g`. Events of known magnitude fix the first, and
station corrections summing to zero fix the second.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..magnitude import (
    LayeredMedium,
    MediumConstants,
    _station_code,
    seismic_moment,
    source_constants,
)
from ..spreading import Tabulated
from .core import Constraint, Problem, Solution, Term, hard, soft
from .explore import distance_nodes
from .solvers import Algorithm, Misfit
from .terms import (
    codes,
    dtd,
    equal_to,
    indexed,
    interpolated,
    roughness,
    sum_to_zero,
)

__all__ = [
    "SMOOTHING_FACTORS",
    "LCurve",
    "PlateauInversion",
    "bootstrap_plateau",
    "invert_plateau",
    "node_diagnostics",
    "pick_smoothing",
    "plateau_problem",
    "scan_smoothing",
]

SOURCE = "source"
SPREADING = "spreading"
SITE = "site"

#: The smoothing factors :func:`invert_plateau` scans with ``smoothing="auto"``:
#: 20 values evenly spaced in ``log10`` from 0.01 to 5, the set the Magna
#: inversion's L-curve was drawn over (``SMOOTHINGPARS.out``).
SMOOTHING_FACTORS: tuple[float, ...] = tuple(
    float(f) for f in np.geomspace(0.01, 5.0, 20)
)


def _log10_k(constants: MediumConstants | None) -> float:
    """``log10 K``: the moment of a 1 m s plateau at 1 km under unit spreading."""
    return math.log10(
        float(seismic_moment(np.array([1.0]), np.array([1.0]), constants=constants)[0])
    )


def _prepared(
    table: Any,
    *,
    event_column: str,
    station_column: str,
    distance_column: str,
    plateau_column: str,
) -> Any:
    """The usable rows, with a station column."""
    frame = table.copy()
    if station_column not in frame.columns:
        if "id" not in frame.columns:
            raise ValueError(
                f"the table has no {station_column!r} column and no 'id' to take "
                f"station codes from"
            )
        frame[station_column] = [_station_code(str(v)) for v in frame["id"]]
    for column in (event_column, distance_column, plateau_column):
        if column not in frame.columns:
            raise ValueError(
                f"the table has no {column!r} column. "
                f"Available: {sorted(frame.columns)}"
            )
    frame = frame[frame[plateau_column].notna() & frame[distance_column].notna()]
    return frame.reset_index(drop=True)


def _check_range(distance: NDArray[np.float64], nodes: NDArray[np.float64]) -> None:
    outside = (distance < nodes[0]) | (distance > nodes[-1])
    if outside.any():
        raise ValueError(
            f"{int(outside.sum())} observations lie outside the nodes "
            f"({nodes[0]:.4g} to {nodes[-1]:.4g} km), from {distance.min():.4g} "
            f"to {distance.max():.4g} km; extend the nodes or drop those rows"
        )


def _event_constants(
    frame: Any,
    events: Sequence[Hashable],
    event_column: str,
    *,
    constants: MediumConstants | None,
    medium: LayeredMedium | None,
    depth_column: str,
) -> tuple[NDArray[np.float64], list[str]]:
    """``log10 K`` per event, and where each event's constants came from."""
    if medium is None:
        base = _log10_k(constants)
        return np.full(len(events), base), ["constant"] * len(events)
    if depth_column not in frame.columns:
        raise ValueError(
            f"a medium was given but the table has no {depth_column!r} column "
            f"of source depths"
        )
    depth = frame.groupby(event_column)[depth_column].first()
    values, labels = [], []
    for event in events:
        raw = depth.get(event)
        value = float(raw) if raw is not None and np.isfinite(raw) else None
        at_source, label = source_constants(medium, value, fallback=constants)
        values.append(_log10_k(at_source))
        labels.append(label)
    return np.asarray(values), labels


def plateau_problem(
    table: Any,
    *,
    known_mw: Mapping[Hashable, float],
    nodes_km: ArrayLike | None = None,
    n_nodes: int = 18,
    known_mw_sigma: float | None = None,
    event_column: str = "event",
    station_column: str = "station",
    distance_column: str = "rhyp",
    plateau_column: str = "llpsp",
    constants: MediumConstants | None = None,
    medium: LayeredMedium | None = None,
    depth_column: str = "depth_km",
    interpolation: Literal["log_distance", "distance"] = "log_distance",
    smoothing: float = 1.35,
    smoothing_operator: Literal["dtd", "differences"] = "dtd",
    smoothing_coordinate: Literal["index", "log_distance"] = "index",
    site_sum_sigma: float | None = None,
    weight_column: str | None = None,
    terms: Sequence[Term] = (),
    constraints: Sequence[Constraint] = (),
) -> tuple[Problem, Any]:
    """The plateau inversion as a :class:`~specmod.inversion.Problem`, and the
    rows it uses.

    Blocks are ``"source"`` (:math:`\\log_{10} M_0` per event),
    ``"spreading"`` (:math:`\\log_{10} G` per node) and ``"site"``
    (:math:`S_j` per station). Data columns are ``"event"`` and ``"station"``
    (integer codes), ``"distance"`` (km) and ``"log10_k"``. ``terms`` and
    ``constraints`` are added to the built-in ones. The keywords are described
    in the guide's table.
    """
    frame = _prepared(
        table,
        event_column=event_column,
        station_column=station_column,
        distance_column=distance_column,
        plateau_column=plateau_column,
    )
    distance = frame[distance_column].to_numpy(dtype=np.float64)
    nodes = (
        distance_nodes(distance, n_nodes)
        if nodes_km is None
        else np.asarray(nodes_km, dtype=np.float64)
    )
    _check_range(distance, nodes)

    event_code, events = codes(frame[event_column])
    station_code, stations = codes(frame[station_column])
    position = {label: i for i, label in enumerate(events)}
    missing = [label for label in known_mw if label not in position]
    if missing:
        raise KeyError(f"events with a known Mw have no observations: {missing}")

    log10_k, _ = _event_constants(
        frame,
        events,
        event_column,
        constants=constants,
        medium=medium,
        depth_column=depth_column,
    )
    data = {
        "event": event_code,
        "station": station_code,
        "distance": distance,
        "log10_k": log10_k[event_code],
    }
    log_distance = interpolation == "log_distance"
    if interpolation not in ("log_distance", "distance"):
        raise ValueError(f"unknown interpolation {interpolation!r}")
    built = [
        Term("source", lambda p, d: p[SOURCE][d["event"]] - d["log10_k"]),
        Term("spreading", interpolated(SPREADING, nodes, "distance", log=log_distance)),
        Term("site", indexed(SITE, "station")),
    ]

    indices = [position[label] for label in known_mw]
    log10_m0 = [1.5 * float(mw) + 9.1 for mw in known_mw.values()]
    tie = equal_to(SOURCE, indices, log10_m0)
    limits: list[Constraint] = [
        hard("known moments", tie)
        if known_mw_sigma is None
        else soft("known moments", tie, 1.5 * known_mw_sigma),
        hard("site sum", sum_to_zero(SITE))
        if site_sum_sigma is None
        else soft("site sum", sum_to_zero(SITE), site_sum_sigma),
    ]
    limits.extend(
        _smoothing(nodes, smoothing, smoothing_operator, smoothing_coordinate)
    )

    start = float(np.mean(log10_m0)) if log10_m0 else 0.0
    problem = Problem(
        parameters={
            SOURCE: events,
            SPREADING: tuple(float(n) for n in nodes),
            SITE: stations,
        },
        terms=[*built, *terms],
        data=data,
        observed=frame[plateau_column].to_numpy(dtype=np.float64),
        sigma=None
        if weight_column is None
        else 1.0 / np.sqrt(frame[weight_column].to_numpy(dtype=np.float64)),
        constraints=[*limits, *constraints],
        initial={SOURCE: start},
    )
    return problem, frame


def _smoothing(
    nodes: NDArray[np.float64],
    factor: float,
    operator: str,
    coordinate: str,
) -> list[Constraint]:
    """The soft rows that smooth :math:`g`, weighted by ``factor``."""
    if factor < 0:
        raise ValueError(f"smoothing must be non-negative, got {factor}")
    if factor == 0:
        return []
    if operator == "dtd":
        return [soft("roughness", dtd(SPREADING), 1.0 / factor)]
    if operator != "differences":
        raise ValueError(f"unknown smoothing operator {operator!r}")
    axis = None if coordinate == "index" else np.log10(nodes)
    return [
        soft(f"roughness {order}", roughness(SPREADING, order, axis), 1.0 / factor)
        for order in (1, 2)
    ]


@dataclass(frozen=True)
class LCurve:
    """Misfit against roughness over a set of smoothing factors, and the pick.

    ``table`` has ``smoothing``, ``mse`` (mean square data residual),
    ``misfit`` (its square root) and ``roughness`` (the norm of the second
    differences of :math:`g` between neighbouring nodes). ``pick`` is the
    factor :func:`pick_smoothing` chose.
    """

    table: Any
    pick: float

    def plot(self, ax: Any = None, *, chosen: float | None = None) -> Any:
        """The curve on log axes, with the pick and, if given, ``chosen``
        marked. Returns the Matplotlib axes."""
        import matplotlib.pyplot as plt  # noqa: PLC0415

        if ax is None:
            _, ax = plt.subplots(figsize=(5, 4))
        t = self.table
        ax.loglog(t["mse"], t["roughness"], "o-", color="0.3", ms=4)
        for factor, x, y in zip(t["smoothing"], t["mse"], t["roughness"], strict=True):
            ax.annotate(
                f"{factor:.3g}",
                (x, y),
                fontsize=6,
                xytext=(3, 3),
                textcoords="offset points",
            )
        marks = [(self.pick, "s", "C3", f"pick {self.pick:.3g}")]
        if chosen is not None:
            marks.append((chosen, "D", "C0", f"chosen {chosen:.3g}"))
        for factor, marker, color, label in marks:
            row = t.iloc[int(np.argmin(np.abs(np.log(t["smoothing"] / factor))))]
            ax.loglog(
                row["mse"],
                row["roughness"],
                marker,
                mfc="none",
                color=color,
                ms=11,
                label=label,
            )
        ax.set_xlabel("mean square residual")
        ax.set_ylabel("roughness of log10 G")
        ax.legend(fontsize=8)
        return ax


def pick_smoothing(table: Any) -> float:
    """The factor at the L-curve's largest curvature, on log axes.

    ``table`` needs ``smoothing``, ``mse`` and ``roughness``, in order of
    increasing smoothing. Curvature is taken by finite differences along the
    sampled curve. Rules of this kind disagree on real data; plot the curve
    (:meth:`LCurve.plot`) before relying on the pick.
    """
    t = table.sort_values("smoothing")
    if len(t) < 3:
        raise ValueError("an L-curve needs at least three factors to pick from")
    x = np.log10(t["mse"].to_numpy(dtype=np.float64))
    y = np.log10(t["roughness"].to_numpy(dtype=np.float64))
    dx, dy = np.gradient(x), np.gradient(y)
    ddx, ddy = np.gradient(dx), np.gradient(dy)
    with np.errstate(invalid="ignore", divide="ignore"):
        curvature = (dx * ddy - dy * ddx) / (dx**2 + dy**2) ** 1.5
    return float(t["smoothing"].to_numpy()[int(np.nanargmax(curvature))])


@dataclass(frozen=True)
class PlateauInversion:
    """The solved blocks as tables, and the :class:`Solution` behind them.

    ``spreading`` has ``distance_km``, ``log10_g`` and ``stderr``; ``sites``
    has ``station``, ``correction``, ``stderr`` and ``n`` (observations);
    ``events`` has ``event``, ``log10_m0``, ``mw``, ``stderr`` (of
    ``log10_m0``), ``n`` and ``medium`` (where its :math:`K` came from).
    ``smoothing`` is the factor used; ``l_curve`` is the scan it was picked
    from, or ``None`` when it was given. ``observations`` has one row per
    observation used: ``event``, ``station``, ``distance_km`` and
    ``residual`` (observed minus predicted :math:`\\log_{10}\\Omega`).
    """

    spreading: Any
    sites: Any
    events: Any
    solution: Solution
    smoothing: float
    interpolation: Literal["log_distance", "distance"]
    l_curve: LCurve | None = None
    observations: Any = None

    def spreading_model(self) -> Tabulated:
        """:math:`G(R)` for :func:`specmod.magnitude.station_moments`,
        interpolated as it was inverted."""
        return Tabulated.from_log10(
            self.spreading["distance_km"].tolist(),
            self.spreading["log10_g"].tolist(),
            name="plateau_inversion",
            interpolation=self.interpolation,
        )

    def station_corrections(self) -> dict[str, float]:
        """:math:`S_j` by station code, for ``station_corrections=``."""
        return {
            str(s): float(c)
            for s, c in zip(
                self.sites["station"], self.sites["correction"], strict=True
            )
        }


def _second_difference_norm(values: NDArray[np.float64]) -> float:
    return float(np.linalg.norm(np.diff(values, 2)))


def scan_smoothing(
    table: Any,
    factors: Sequence[float] = SMOOTHING_FACTORS,
    *,
    misfit: Misfit | str = "least_squares",
    algorithm: Algorithm | str = "direct",
    **options: Any,
) -> LCurve:
    """Solve once per smoothing factor and pick one. ``misfit`` and
    ``algorithm`` go to :meth:`~specmod.inversion.Problem.solve`; the other
    options are :func:`plateau_problem`'s keywords."""
    import pandas as pd  # noqa: PLC0415

    rows = []
    for factor in sorted(float(f) for f in factors):
        problem, _ = plateau_problem(table, **{**options, "smoothing": factor})
        solution = problem.solve(misfit, algorithm)
        mse = float(np.mean(solution.residuals**2))
        rows.append(
            {
                "smoothing": factor,
                "mse": mse,
                "misfit": math.sqrt(mse),
                "roughness": _second_difference_norm(solution.parameters[SPREADING]),
            }
        )
    curve = pd.DataFrame(rows)
    pick = pick_smoothing(curve)
    if pick in (curve["smoothing"].iloc[0], curve["smoothing"].iloc[-1]):
        warnings.warn(
            f"the L-curve pick, {pick:.3g}, is at the end of the factors scanned "
            f"({curve['smoothing'].iloc[0]:.3g} to {curve['smoothing'].iloc[-1]:.3g}); "
            f"widen them or choose a factor by eye",
            stacklevel=2,
        )
    return LCurve(table=curve, pick=pick)


def invert_plateau(
    table: Any,
    *,
    smoothing: float | Literal["auto"] = "auto",
    smoothing_factors: Sequence[float] = SMOOTHING_FACTORS,
    misfit: Misfit | str = "least_squares",
    algorithm: Algorithm | str = "direct",
    **options: Any,
) -> PlateauInversion:
    """Solve :func:`plateau_problem` for ``table``.

    ``smoothing="auto"`` scans ``smoothing_factors`` and takes
    :func:`pick_smoothing`'s choice; a number sets the factor. ``misfit`` and
    ``algorithm`` go to :meth:`~specmod.inversion.Problem.solve`. The other
    options are :func:`plateau_problem`'s keywords.

    Raises :class:`~specmod.inversion.UnderdeterminedError`, naming what is
    free, when the events of known Mw and the site constraint do not fix every
    level, for instance when the stations fall into groups that share no event.
    """
    import pandas as pd  # noqa: PLC0415

    curve: LCurve | None = None
    if smoothing == "auto":
        curve = scan_smoothing(
            table, smoothing_factors, misfit=misfit, algorithm=algorithm, **options
        )
        factor = curve.pick
    else:
        factor = float(smoothing)

    problem, frame = plateau_problem(table, **{**options, "smoothing": factor})
    solution = problem.solve(misfit, algorithm)
    event_column = options.get("event_column", "event")
    station_column = options.get("station_column", "station")
    per_event = frame.groupby(event_column).size()
    per_station = frame.groupby(station_column).size()
    _, medium_labels = _event_constants(
        frame,
        problem.labels[SOURCE],
        event_column,
        constants=options.get("constants"),
        medium=options.get("medium"),
        depth_column=options.get("depth_column", "depth_km"),
    )

    spreading = pd.DataFrame(
        {
            "distance_km": problem.labels[SPREADING],
            "log10_g": solution.parameters[SPREADING],
            "stderr": solution.stderr[SPREADING],
        }
    )
    sites = pd.DataFrame(
        {
            "station": problem.labels[SITE],
            "correction": solution.parameters[SITE],
            "stderr": solution.stderr[SITE],
            "n": [int(per_station[s]) for s in problem.labels[SITE]],
        }
    )
    log10_m0 = solution.parameters[SOURCE]
    events = pd.DataFrame(
        {
            "event": problem.labels[SOURCE],
            "log10_m0": log10_m0,
            "mw": (2.0 / 3.0) * (log10_m0 - 9.1),
            "stderr": solution.stderr[SOURCE],
            "n": [int(per_event[e]) for e in problem.labels[SOURCE]],
            "medium": medium_labels,
        }
    )
    return PlateauInversion(
        spreading=spreading,
        sites=sites,
        events=events,
        solution=solution,
        smoothing=factor,
        interpolation=options.get("interpolation", "log_distance"),
        l_curve=curve,
        observations=pd.DataFrame(
            {
                "event": frame[event_column].to_numpy(),
                "station": frame[station_column].to_numpy(),
                "distance_km": frame[options.get("distance_column", "rhyp")].to_numpy(
                    dtype=np.float64
                ),
                "residual": solution.residuals,
            }
        ),
    )


def node_diagnostics(
    result: PlateauInversion,
    *,
    min_observations: int = 20,
    threshold: float = 3.0,
) -> tuple[Any, Any]:
    """Where the nodes could be refined or thinned. The modeller decides.

    Returns two tables. ``intervals``, one row per interval between nodes:
    ``low_km``, ``high_km``, ``observations``, and ``bend`` with ``bend_t``,
    the size and t-value of the residuals' bump between the two nodes
    (``c`` in ``residual = a + b t + c t (1 - t)``, ``t`` the position across
    the interval in the interpolation coordinate). A curve bending between
    nodes leaves such a bump, which straight-line interpolation cannot fit.
    ``split_km`` is the interval's middle where ``|bend_t| > threshold`` with
    at least ``min_observations``, and ``nan`` elsewhere.

    ``nodes``, one row per node: ``distance_km``, ``off_line`` (the node's
    value minus the line through its two neighbours) and ``off_line_z`` (that
    over the node's standard error). ``removable`` marks interior nodes with
    ``|off_line_z| < 1``: dropping one changes the curve by less than its
    error there.
    """
    import pandas as pd  # noqa: PLC0415

    nodes = result.spreading["distance_km"].to_numpy(dtype=np.float64)
    log_axis = result.interpolation == "log_distance"
    axis = np.log10(nodes) if log_axis else nodes
    obs = result.observations
    x = obs["distance_km"].to_numpy(dtype=np.float64)
    x = np.log10(x) if log_axis else x
    r = obs["residual"].to_numpy(dtype=np.float64)

    rows = []
    for i in range(nodes.size - 1):
        inside = (x >= axis[i]) & (x <= axis[i + 1])
        n = int(inside.sum())
        bend = bend_t = np.nan
        if n >= 4:
            t = (x[inside] - axis[i]) / (axis[i + 1] - axis[i])
            design = np.column_stack([np.ones(n), t, t * (1.0 - t)])
            coef, _, rank, _ = np.linalg.lstsq(design, r[inside], rcond=None)
            if rank == 3:
                fitted = design @ coef
                s2 = float(np.sum((r[inside] - fitted) ** 2)) / (n - 3)
                cov = s2 * np.linalg.inv(design.T @ design)
                bend = float(coef[2])
                bend_t = bend / float(np.sqrt(cov[2, 2])) if cov[2, 2] > 0 else np.nan
        middle = (
            10 ** (0.5 * (axis[i] + axis[i + 1]))
            if log_axis
            else 0.5 * (axis[i] + axis[i + 1])
        )
        split = (
            float(middle)
            if n >= min_observations and np.isfinite(bend_t) and abs(bend_t) > threshold
            else np.nan
        )
        rows.append(
            {
                "low_km": float(nodes[i]),
                "high_km": float(nodes[i + 1]),
                "observations": n,
                "bend": bend,
                "bend_t": bend_t,
                "split_km": split,
            }
        )
    intervals = pd.DataFrame(rows)

    g = result.spreading["log10_g"].to_numpy(dtype=np.float64)
    err = result.spreading["stderr"].to_numpy(dtype=np.float64)
    off = np.full(nodes.size, np.nan)
    for i in range(1, nodes.size - 1):
        line = np.interp(axis[i], [axis[i - 1], axis[i + 1]], [g[i - 1], g[i + 1]])
        off[i] = g[i] - line
    with np.errstate(invalid="ignore", divide="ignore"):
        z = off / err
    node_table = pd.DataFrame(
        {
            "distance_km": nodes,
            "off_line": off,
            "off_line_z": z,
            "removable": np.abs(z) < 1.0,
        }
    )
    return intervals, node_table


def bootstrap_plateau(
    table: Any,
    *,
    draws: int = 200,
    resample: Literal["event", "row"] = "event",
    seed: int | None = None,
    misfit: Misfit | str = "least_squares",
    algorithm: Algorithm | str = "direct",
    **options: Any,
) -> Any:
    """Bootstrap error bars for :func:`invert_plateau`'s blocks.

    Each draw takes whole events with replacement (``resample="event"``, the
    default) or single observations (``"row"``), and the events of known Mw
    in every draw, their own observations drawn again. ``smoothing="auto"``
    is picked once, on all the data, and held for every draw. Returns a
    :class:`~specmod.inversion.bootstrap.Bootstrap` with blocks ``"source"``,
    ``"spreading"`` and ``"site"``.

    A draw is solved as weights on the original observations, each weight
    the number of times that observation was drawn, so every draw has the
    same shape and reuses JAX's compiled operations. An observation not drawn
    keeps a weight of 1e-8; an event or station with no observation drawn is
    left out of that draw's statistics.
    """
    from .bootstrap import Bootstrap, multiplicities  # noqa: PLC0415

    smoothing = options.pop("smoothing", "auto")
    factors = options.pop("smoothing_factors", SMOOTHING_FACTORS)
    if smoothing == "auto":
        smoothing = scan_smoothing(
            table, factors, misfit=misfit, algorithm=algorithm, **options
        ).pick
    event_column = options.get("event_column", "event")
    station_column = options.get("station_column", "station")
    frame = _prepared(
        table,
        event_column=event_column,
        station_column=station_column,
        distance_column=options.get("distance_column", "rhyp"),
        plateau_column=options.get("plateau_column", "llpsp"),
    )
    known = list(options.get("known_mw", {}))
    rng = np.random.default_rng(seed)
    collected: dict[str, dict[Hashable, list[float]]] = {}
    failed = 0
    for _ in range(draws):
        counts = multiplicities(
            frame,
            rng,
            groups=event_column if resample == "event" else None,
            always=known if resample == "event" else (),
        )
        weighted = frame.assign(_bootstrap_weight=np.where(counts > 0, counts, 1e-8))
        problem, used = plateau_problem(
            weighted,
            **{
                **options,
                "smoothing": float(smoothing),
                "weight_column": "_bootstrap_weight",
            },
        )
        try:
            solution = problem.solve(misfit, algorithm)
        except (ValueError, KeyError):
            failed += 1
            continue
        drawn = used["_bootstrap_weight"] >= 1.0
        present = {
            SOURCE: set(used.loc[drawn, event_column]),
            SITE: set(used.loc[drawn, station_column]),
        }
        for block, labels in solution.labels.items():
            store = collected.setdefault(block, {})
            for label, value in zip(labels, solution.parameters[block], strict=True):
                if block in present and label not in present[block]:
                    continue
                store.setdefault(label, []).append(float(value))
    values = {
        block: {label: np.asarray(v) for label, v in store.items()}
        for block, store in collected.items()
    }
    return Bootstrap(values=values, draws=draws - failed, failed=failed)
