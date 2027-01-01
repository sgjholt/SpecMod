"""Spreading and site terms from long-period plateaus of many events.

Each observation is one station's plateau from one event:

.. math::

    \\log_{10}\\Omega_{ij} = \\log_{10} M_{0,i} - \\log_{10} K
        + g(R_{ij}) + S_j

:math:`g` is :math:`\\log_{10} G` at distance nodes, interpolated linearly in
:math:`\\log_{10} R`, the form :class:`specmod.spreading.Tabulated` reads back.
:math:`S_j` is the station correction :func:`specmod.magnitude.station_moments`
applies, and :math:`K = 4\\pi\\rho\\beta^3 R_0 / (\\Theta F)` comes from
:class:`specmod.magnitude.MediumConstants`.

The three blocks trade off: a constant added to every :math:`\\log_{10} M_0`
and taken from every :math:`g` changes no prediction, and likewise for
:math:`S_j` against :math:`g`. Events of known magnitude fix the first, and
station corrections summing to zero fix the second.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ..magnitude import MediumConstants, _station_code, seismic_moment
from ..spreading import Tabulated
from .core import Constraint, Problem, Solution, Term, hard, soft
from .terms import codes, equal_to, indexed, interpolated, roughness, sum_to_zero

__all__ = [
    "PlateauInversion",
    "invert_plateau",
    "plateau_problem",
    "scan_smoothing",
]

SOURCE = "source"
SPREADING = "spreading"
SITE = "site"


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
    nodes: np.ndarray[Any, np.dtype[np.float64]],
) -> Any:
    """The usable rows, with a station column and the distances checked."""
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
    distance = frame[distance_column].to_numpy(dtype=np.float64)
    outside = (distance < nodes[0]) | (distance > nodes[-1])
    if outside.any():
        raise ValueError(
            f"{int(outside.sum())} observations lie outside the nodes "
            f"({nodes[0]} to {nodes[-1]} km), from {distance.min():.3g} to "
            f"{distance.max():.3g} km; extend the nodes or drop those rows"
        )
    return frame.reset_index(drop=True)


def plateau_problem(
    table: Any,
    *,
    nodes_km: Sequence[float],
    known_mw: Mapping[Hashable, float],
    known_mw_sigma: float | None = None,
    event_column: str = "event",
    station_column: str = "station",
    distance_column: str = "rhyp",
    plateau_column: str = "llpsp",
    constants: MediumConstants | None = None,
    smoothing: float = 1.35,
    smoothing_coordinate: Literal["index", "log_distance"] = "index",
    site_sum_sigma: float | None = None,
    terms: Sequence[Term] = (),
    constraints: Sequence[Constraint] = (),
) -> tuple[Problem, Any]:
    """The plateau inversion as a :class:`~specmod.inversion.Problem`, and the
    rows it uses.

    Blocks are ``"source"`` (:math:`\\log_{10} M_0` per event),
    ``"spreading"`` (:math:`\\log_{10} G` per node) and ``"site"``
    (:math:`S_j` per station). Data columns are ``"event"`` and ``"station"``
    (integer codes), ``"distance"`` (km) and ``"log10_k"``. ``terms`` and
    ``constraints`` are added to the built-in ones.

    ``known_mw`` maps event labels to moment magnitudes, fixed exactly or,
    with ``known_mw_sigma``, within that many magnitude units. The station
    corrections sum to zero, exactly or within ``site_sum_sigma``.
    ``smoothing`` weights first and second differences of
    :math:`\\log_{10} G` between neighbouring nodes, or divided differences
    against ``log10`` distance with ``smoothing_coordinate="log_distance"``;
    ``0`` turns it off.
    """
    nodes = np.asarray(nodes_km, dtype=np.float64)
    frame = _prepared(
        table,
        event_column=event_column,
        station_column=station_column,
        distance_column=distance_column,
        plateau_column=plateau_column,
        nodes=nodes,
    )
    event_code, events = codes(frame[event_column])
    station_code, stations = codes(frame[station_column])
    position = {label: i for i, label in enumerate(events)}
    missing = [label for label in known_mw if label not in position]
    if missing:
        raise KeyError(f"events with a known Mw have no observations: {missing}")

    data = {
        "event": event_code,
        "station": station_code,
        "distance": frame[distance_column].to_numpy(dtype=np.float64),
        "log10_k": np.full(len(frame), _log10_k(constants)),
    }
    built = [
        Term("source", lambda p, d: p[SOURCE][d["event"]] - d["log10_k"]),
        Term("spreading", interpolated(SPREADING, nodes, "distance")),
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
    if smoothing < 0:
        raise ValueError(f"smoothing must be non-negative, got {smoothing}")
    if smoothing > 0:
        axis = None if smoothing_coordinate == "index" else np.log10(nodes)
        for order in (1, 2):
            limits.append(
                soft(
                    f"roughness {order}",
                    roughness(SPREADING, order, axis),
                    1.0 / smoothing,
                )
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
        constraints=[*limits, *constraints],
        initial={SOURCE: start},
    )
    return problem, frame


@dataclass(frozen=True)
class PlateauInversion:
    """The solved blocks as tables, and the :class:`Solution` behind them.

    ``spreading`` has ``distance_km``, ``log10_g`` and ``stderr``; ``sites``
    has ``station``, ``correction``, ``stderr`` and ``n`` (observations);
    ``events`` has ``event``, ``log10_m0``, ``mw``, ``stderr`` (of ``log10_m0``)
    and ``n``.
    """

    spreading: Any
    sites: Any
    events: Any
    solution: Solution

    def spreading_model(self) -> Tabulated:
        """:math:`G(R)` for :func:`specmod.magnitude.station_moments`."""
        return Tabulated.from_log10(
            self.spreading["distance_km"].tolist(),
            self.spreading["log10_g"].tolist(),
            name="plateau_inversion",
        )

    def station_corrections(self) -> dict[str, float]:
        """:math:`S_j` by station code, for ``station_corrections=``."""
        return {
            str(s): float(c)
            for s, c in zip(
                self.sites["station"], self.sites["correction"], strict=True
            )
        }


def invert_plateau(table: Any, **options: Any) -> PlateauInversion:
    """Solve :func:`plateau_problem` for ``table``; the options are its keywords.

    Raises :class:`~specmod.inversion.UnderdeterminedError`, naming what is
    free, when the events of known Mw and the site constraint do not fix every
    level, for instance when the stations fall into groups that share no event.
    """
    import pandas as pd  # noqa: PLC0415

    problem, frame = plateau_problem(table, **options)
    solution = problem.solve()
    event_column = options.get("event_column", "event")
    station_column = options.get("station_column", "station")
    per_event = frame.groupby(event_column).size()
    per_station = frame.groupby(station_column).size()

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
        }
    )
    return PlateauInversion(
        spreading=spreading, sites=sites, events=events, solution=solution
    )


def scan_smoothing(table: Any, factors: Sequence[float], **options: Any) -> Any:
    """The L-curve: data misfit against roughness of :math:`\\log_{10} G`, per factor.

    Returns a DataFrame with ``smoothing``, ``misfit`` (root mean square data
    residual) and ``roughness`` (root sum square of second divided differences
    against ``log10`` distance).
    """
    import pandas as pd  # noqa: PLC0415

    rows = []
    for factor in factors:
        result = invert_plateau(table, **{**options, "smoothing": float(factor)})
        nodes = np.log10(result.spreading["distance_km"].to_numpy(dtype=np.float64))
        g = result.spreading["log10_g"].to_numpy(dtype=np.float64)
        slope = np.diff(g) / np.diff(nodes)
        curvature = 2.0 * np.diff(slope) / (nodes[2:] - nodes[:-2])
        rows.append(
            {
                "smoothing": float(factor),
                "misfit": result.solution.misfit,
                "roughness": float(np.sqrt(np.sum(curvature**2))),
            }
        )
    return pd.DataFrame(rows)
