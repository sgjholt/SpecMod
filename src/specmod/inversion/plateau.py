"""Spreading and site terms from long-period plateaus of many events.

Each observation is one station's plateau from one event:

.. math::

    \\log_{10}\\Omega_{ij} = \\log_{10} M_{0,i}
        - \\log_{10}\\frac{4\\pi\\rho_i\\beta_i^3 R_0}{R_{\\theta\\phi} F}
        + g(R_{ij}) + S_j

:math:`g` is :math:`\\log_{10} G` at distance nodes, interpolated linearly in
:math:`\\log_{10} R` (or in :math:`R`) between them, the form
:class:`specmod.spreading.Tabulated` reads back. :math:`S_j` is the station
correction :func:`specmod.magnitude.station_moments` applies, and
The subtracted factor is the moment conversion constant, from
:math:`M_0 = 4\\pi\\rho\\beta^3 R\\,\\Omega_0 / (R_{\\theta\\phi} F)` at
:math:`R_0 = 1` km: :math:`\\rho_i` and :math:`\\beta_i` are the density and
shear velocity at event :math:`i`'s source, :math:`\\Omega_0` the plateau at
distance :math:`R`, :math:`R_{\\theta\\phi}` the average radiation pattern and
:math:`F` the free-surface factor. The density and velocity come from
:class:`specmod.magnitude.MediumConstants`, or from a layered medium at each
event's source depth. With ``spreading_by``, each group of observations (a
phase, a region) has its own :math:`g`.

The three blocks trade off: a constant added to every :math:`\\log_{10} M_0`
and taken from every :math:`g` changes no prediction, and likewise for
:math:`S_j` against :math:`g`. Events of known magnitude fix the first, and
station corrections summing to zero fix the second.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..magnitude import (
    LayeredMedium,
    MediumConstants,
    _network_station,
    seismic_moment,
    source_constants,
)
from ..spreading import Tabulated
from .core import (
    Constraint,
    Problem,
    Solution,
    Term,
    TermFunction,
    float64,
    hard,
    soft,
)
from .explore import NODES_PER_DECADE, distance_nodes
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
    "SMOOTHING_SPAN",
    "LCurve",
    "PlateauInversion",
    "bootstrap_plateau",
    "invert_plateau",
    "node_diagnostics",
    "pick_smoothing",
    "plateau_problem",
    "scan_smoothing",
    "smoothing_scale",
]

SOURCE = "source"
SPREADING = "spreading"
SITE = "site"

#: The factors :func:`scan_smoothing` tries when none are given, relative to
#: :func:`smoothing_scale`: from 0.01 to 100 times it, 25 values evenly spaced
#: in ``log10``.
SMOOTHING_SPAN: tuple[float, float, int] = (0.01, 100.0, 25)

_SITE_LABEL = "_site"
_SIGMA = "_sigma"


def _log10_conversion(constants: MediumConstants | None) -> float:
    """``log10`` of the moment conversion constant, ``4 pi rho beta^3 R0 /
    (R_thetaphi F)``: the moment of a 1 m s plateau at 1 km under unit
    spreading."""
    return math.log10(
        float(seismic_moment(np.array([1.0]), np.array([1.0]), constants=constants)[0])
    )


def _site_labels(
    frame: Any,
    station_column: str,
    network_column: str | None,
    aliases: Mapping[str, str] | None,
) -> list[str]:
    """One site label per row: ``NET.STA`` where the network is known."""
    if station_column in frame.columns:
        stations = [str(s) for s in frame[station_column]]
        if network_column is not None and network_column in frame.columns:
            networks = [str(n) for n in frame[network_column]]
            labels = [
                s if s.startswith(f"{n}.") else f"{n}.{s}"
                for n, s in zip(networks, stations, strict=True)
            ]
        else:
            labels = stations
    elif "id" in frame.columns:
        labels = [_network_station(str(v)) for v in frame["id"]]
    else:
        raise ValueError(
            f"the table has no {station_column!r} column and no 'id' to take "
            f"station codes from"
        )
    if aliases:
        labels = [str(aliases.get(label, label)) for label in labels]
    return labels


def _plateau_sigma(
    frame: Any,
    column: str | None,
    missing: str,
    floor: float,
) -> Any:
    """``frame`` with a ``_sigma`` column, or without one for equal weights."""
    import pandas as pd  # noqa: PLC0415

    if missing not in ("raise", "median", "drop", "equal"):
        raise ValueError(
            f"missing_sigma must be 'raise', 'median', 'drop' or 'equal', "
            f"got {missing!r}"
        )
    if floor < 0:
        raise ValueError(f"sigma_floor must be non-negative, got {floor}")
    if column is None or column not in frame.columns or missing == "equal":
        return frame
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
    absent = ~(np.isfinite(values) & (values > 0))
    if absent.all():
        warnings.warn(
            f"no plateau has an uncertainty in {column!r} (a fit that estimates "
            f"no covariance, such as Powell's, reports none): every plateau is "
            f"weighted equally, and standard errors are scaled by the scatter of "
            f"the residuals",
            stacklevel=4,
        )
        return frame
    if absent.any():
        if missing == "raise":
            raise ValueError(
                f"{int(absent.sum())} of {absent.size} plateaus have no "
                f"uncertainty in {column!r}. Pass missing_sigma='median' to give "
                f"them the median of the others, 'drop' to leave them out, or "
                f"'equal' to weight every plateau equally"
            )
        if missing == "drop":
            frame = frame[~absent].reset_index(drop=True)
            values = values[~absent]
        else:
            values = np.where(absent, np.median(values[~absent]), values)
    return frame.assign(**{_SIGMA: np.sqrt(values**2 + floor**2)})


def _prepared(
    table: Any,
    *,
    event_column: str,
    station_column: str,
    distance_column: str,
    plateau_column: str,
    network_column: str | None = "network",
    station_aliases: Mapping[str, str] | None = None,
    sigma_column: str | None = None,
    missing_sigma: str = "raise",
    sigma_floor: float = 0.0,
) -> Any:
    """The usable rows, with a site label and, when known, each plateau's sigma."""
    frame = table.copy()
    for column in (event_column, distance_column, plateau_column):
        if column not in frame.columns:
            raise ValueError(
                f"the table has no {column!r} column. "
                f"Available: {sorted(frame.columns)}"
            )
    frame = frame[frame[plateau_column].notna() & frame[distance_column].notna()]
    frame = frame.reset_index(drop=True)
    frame[_SITE_LABEL] = _site_labels(
        frame, station_column, network_column, station_aliases
    )
    return _plateau_sigma(frame, sigma_column, missing_sigma, sigma_floor)


def _check_range(
    distance: NDArray[np.float64], nodes: NDArray[np.float64], group: str | None
) -> None:
    outside = (distance < nodes[0]) | (distance > nodes[-1])
    if outside.any():
        where = "" if group is None else f" of group {group!r}"
        raise ValueError(
            f"{int(outside.sum())} observations{where} lie outside the nodes "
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
    """``log10`` of each event's moment conversion constant, and where its
    density and velocity came from."""
    if medium is None:
        base = _log10_conversion(constants)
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
        values.append(_log10_conversion(at_source))
        labels.append(label)
    return np.asarray(values), labels


def _block_name(group: str | None) -> str:
    return SPREADING if group is None else f"{SPREADING}:{group}"


def _spreading_blocks(problem: Problem) -> list[tuple[str, str | None]]:
    """Each spreading block of a plateau problem, with its group."""
    out: list[tuple[str, str | None]] = []
    for name in problem.labels:
        if name == SPREADING:
            out.append((name, None))
        elif name.startswith(f"{SPREADING}:"):
            out.append((name, name[len(SPREADING) + 1 :]))
    return out


def _group_nodes(
    distance: NDArray[np.float64],
    group: str | None,
    nodes_km: ArrayLike | Mapping[str, ArrayLike] | None,
    n_nodes: int | None,
    per_decade: float,
) -> NDArray[np.float64]:
    if nodes_km is None:
        return distance_nodes(distance, n_nodes, per_decade=per_decade)
    if isinstance(nodes_km, Mapping):
        if group is None or group not in nodes_km:
            raise KeyError(f"nodes_km gives no nodes for group {group!r}")
        return np.asarray(nodes_km[group], dtype=np.float64)
    return np.asarray(nodes_km, dtype=np.float64)


def _row_sigma(frame: Any, weight_column: str | None) -> NDArray[np.float64] | None:
    """Each row's sigma: the plateau's, divided by the square root of its
    weight."""
    sigma: NDArray[np.float64] | None = (
        frame[_SIGMA].to_numpy(dtype=np.float64) if _SIGMA in frame.columns else None
    )
    if weight_column is not None:
        weight = frame[weight_column].to_numpy(dtype=np.float64)
        sigma = (1.0 if sigma is None else sigma) / np.sqrt(weight)
    return sigma


def _spreading_parts(
    frame: Any,
    data: dict[str, NDArray[Any]],
    *,
    spreading_by: str | None,
    nodes_km: ArrayLike | Mapping[str, ArrayLike] | None,
    n_nodes: int | None,
    per_decade: float,
    log_distance: bool,
    smoothing: float,
    operator: str,
    coordinate: str | None,
    form: str,
    data_weight: float,
) -> tuple[dict[str, tuple[float, ...]], TermFunction, list[Constraint]]:
    """The spreading blocks with their nodes, the term that sums them, and
    their smoothing rows. Adds a mask column to ``data`` per group."""
    distance = data["distance"]
    if spreading_by is None:
        groups: list[str | None] = [None]
        membership = [np.ones(distance.size, dtype=bool)]
    else:
        if spreading_by not in frame.columns:
            raise ValueError(f"the table has no {spreading_by!r} column to group by")
        labels = frame[spreading_by].astype(str).to_numpy()
        groups = [str(g) for g in sorted(set(labels))]
        membership = [labels == g for g in groups]

    blocks: dict[str, tuple[float, ...]] = {}
    pieces: list[tuple[TermFunction, str | None]] = []
    rows: list[Constraint] = []
    for i, (group, inside) in enumerate(zip(groups, membership, strict=True)):
        nodes = _group_nodes(distance[inside], group, nodes_km, n_nodes, per_decade)
        _check_range(distance[inside], nodes, group)
        block = _block_name(group)
        blocks[block] = tuple(float(n) for n in nodes)
        mask = None
        if group is not None:
            mask = f"in_group_{i}"
            data[mask] = inside.astype(np.float64)
        pieces.append((interpolated(block, nodes, "distance", log=log_distance), mask))
        rows.extend(
            _smoothing(
                block,
                group=group,
                nodes=nodes,
                factor=smoothing,
                operator=operator,
                coordinate=coordinate,
                form=form,
                log_distance=log_distance,
                data_weight=data_weight,
            )
        )

    def spreading(p: Any, d: Any) -> jax.Array:
        total = jnp.zeros(d["distance"].shape)
        for piece, mask in pieces:
            value = piece(p, d)
            total = total + (value if mask is None else d[mask] * value)
        return total

    return blocks, spreading, rows


def _row_log10_conversion(
    frame: Any,
    events: Sequence[Hashable],
    event_code: NDArray[Any],
    *,
    event_column: str,
    spreading_by: str | None,
    constants: MediumConstants | None,
    medium: LayeredMedium | None,
    group_constants: Mapping[str, MediumConstants],
    group_medium: Mapping[str, LayeredMedium],
    depth_column: str,
) -> NDArray[np.float64]:
    """``log10`` of the moment conversion constant for each row: its event's,
    from its group's constants and
    medium where given, otherwise from ``constants`` and ``medium``."""
    base, _ = _event_constants(
        frame,
        events,
        event_column,
        constants=constants,
        medium=medium,
        depth_column=depth_column,
    )
    out = base[event_code]
    if spreading_by is None:
        return np.asarray(out, dtype=np.float64)
    labels = frame[spreading_by].astype(str).to_numpy()
    unknown = sorted((set(group_constants) | set(group_medium)) - set(labels))
    if unknown:
        raise KeyError(f"no rows in groups {unknown}; groups are {sorted(set(labels))}")
    for group in set(group_constants) | set(group_medium):
        own, _ = _event_constants(
            frame,
            events,
            event_column,
            constants=group_constants.get(group, constants),
            medium=group_medium.get(group, medium),
            depth_column=depth_column,
        )
        inside = labels == group
        out = np.where(inside, own[event_code], out)
    return np.asarray(out, dtype=np.float64)


def _site_parts(
    frame: Any,
    data: dict[str, NDArray[Any]],
    stations: Sequence[Hashable],
    *,
    spreading_by: str | None,
    site_sum_sigma: float | None,
) -> tuple[dict[str, tuple[Hashable, ...]], TermFunction, list[Constraint]]:
    """The site blocks, the term that reads them, and their sum-to-zero rows:
    one block over every station, or one per group, each summing to zero over
    that group's stations."""

    def zero_sum(block: str, name: str) -> Constraint:
        if site_sum_sigma is None:
            return hard(name, sum_to_zero(block))
        return soft(name, sum_to_zero(block), site_sum_sigma)

    if spreading_by is None:
        return (
            {SITE: tuple(stations)},
            indexed(SITE, "station"),
            [zero_sum(SITE, "site sum")],
        )
    labels = frame[spreading_by].astype(str).to_numpy()
    blocks: dict[str, tuple[Hashable, ...]] = {}
    pieces: list[tuple[str, str, str]] = []
    rows: list[Constraint] = []
    for i, group in enumerate(str(g) for g in sorted(set(labels))):
        inside = labels == group
        code, own = codes(frame.loc[inside, _SITE_LABEL])
        column, mask = f"site_code_{i}", f"site_in_{i}"
        full = np.zeros(len(frame), dtype=np.int64)
        full[inside] = code
        data[column] = full
        data[mask] = inside.astype(np.float64)
        block = f"{SITE}:{group}"
        blocks[block] = tuple(own)
        pieces.append((block, column, mask))
        rows.append(zero_sum(block, f"site sum ({group})"))

    def term(p: Any, d: Any) -> jax.Array:
        total = jnp.zeros(d["distance"].shape)
        for block, column, mask in pieces:
            total = total + d[mask] * p[block][d[column]]
        return total

    return blocks, term, rows


def plateau_problem(
    table: Any,
    *,
    known_mw: Mapping[Hashable, float],
    smoothing: float,
    nodes_km: ArrayLike | Mapping[str, ArrayLike] | None = None,
    n_nodes: int | None = None,
    nodes_per_decade: float = NODES_PER_DECADE,
    known_mw_sigma: float | None = None,
    event_column: str = "event",
    station_column: str = "station",
    network_column: str | None = "network",
    station_aliases: Mapping[str, str] | None = None,
    distance_column: str = "rhyp",
    plateau_column: str = "llpsp",
    sigma_column: str | None = None,
    missing_sigma: Literal["raise", "median", "drop", "equal"] = "raise",
    sigma_floor: float = 0.0,
    spreading_by: str | None = None,
    site_by_group: bool = False,
    constants: MediumConstants | None = None,
    medium: LayeredMedium | None = None,
    group_constants: Mapping[str, MediumConstants] | None = None,
    group_medium: Mapping[str, LayeredMedium] | None = None,
    depth_column: str = "depth_km",
    interpolation: Literal["log_distance", "distance"] = "log_distance",
    smoothing_operator: Literal["dtd", "differences", "curvature"] = "curvature",
    smoothing_coordinate: Literal["index", "log_distance"] | None = None,
    smoothing_form: Literal["rows", "integral"] = "integral",
    site_sum_sigma: float | None = None,
    weight_column: str | None = None,
    terms: Sequence[Term] = (),
    constraints: Sequence[Constraint] = (),
) -> tuple[Problem, Any]:
    """The plateau inversion as a :class:`~specmod.inversion.Problem`, and the
    rows it uses.

    Blocks are ``"source"`` (:math:`\\log_{10} M_0` per event),
    ``"spreading"`` (:math:`\\log_{10} G` per node; ``"spreading:<group>"``
    per group with ``spreading_by``) and ``"site"`` (:math:`S_j` per site
    label; ``"site:<group>"`` per group with ``site_by_group``). Data columns
    are ``"event"`` and ``"station"`` (integer codes), ``"distance"`` (km) and
    ``"log10_conversion"`` (``log10`` of the row's moment conversion
    constant, ``4 pi rho beta^3 R0 / (R_thetaphi F)`` with ``R0`` = 1 km).
    ``terms`` and ``constraints`` are added to the built-in ones. The keywords
    are described in the guide's table.
    """
    if interpolation not in ("log_distance", "distance"):
        raise ValueError(f"unknown interpolation {interpolation!r}")
    frame = _prepared(
        table,
        event_column=event_column,
        station_column=station_column,
        distance_column=distance_column,
        plateau_column=plateau_column,
        network_column=network_column,
        station_aliases=station_aliases,
        sigma_column=sigma_column,
        missing_sigma=missing_sigma,
        sigma_floor=sigma_floor,
    )
    distance = frame[distance_column].to_numpy(dtype=np.float64)
    event_code, events = codes(frame[event_column])
    station_code, stations = codes(frame[_SITE_LABEL])
    position = {label: i for i, label in enumerate(events)}
    missing = [label for label in known_mw if label not in position]
    if missing:
        raise KeyError(f"events with a known Mw have no observations: {missing}")

    if site_by_group and spreading_by is None:
        raise ValueError("site_by_group needs spreading_by")
    if (group_constants or group_medium) and spreading_by is None:
        raise ValueError("group_constants and group_medium need spreading_by")
    data: dict[str, NDArray[Any]] = {
        "event": event_code,
        "station": station_code,
        "distance": distance,
        "log10_conversion": _row_log10_conversion(
            frame,
            events,
            event_code,
            event_column=event_column,
            spreading_by=spreading_by,
            constants=constants,
            medium=medium,
            group_constants=group_constants or {},
            group_medium=group_medium or {},
            depth_column=depth_column,
        ),
    }
    sigma = _row_sigma(frame, weight_column)
    data_weight = float(
        len(frame) if sigma is None else np.sum(1.0 / np.asarray(sigma) ** 2)
    )
    curves, spreading, smoothing_rows = _spreading_parts(
        frame,
        data,
        spreading_by=spreading_by,
        nodes_km=nodes_km,
        n_nodes=n_nodes,
        per_decade=nodes_per_decade,
        log_distance=interpolation == "log_distance",
        smoothing=smoothing,
        operator=smoothing_operator,
        coordinate=smoothing_coordinate,
        form=smoothing_form,
        data_weight=data_weight,
    )
    sites, site_term, site_rows = _site_parts(
        frame,
        data,
        stations,
        spreading_by=spreading_by if site_by_group else None,
        site_sum_sigma=site_sum_sigma,
    )
    parameters: dict[str, Sequence[Hashable]] = {SOURCE: events, **curves, **sites}

    built = [
        Term("source", lambda p, d: p[SOURCE][d["event"]] - d["log10_conversion"]),
        Term("spreading", spreading),
        Term("site", site_term),
    ]

    indices = [position[label] for label in known_mw]
    log10_m0 = [1.5 * float(mw) + 9.1 for mw in known_mw.values()]
    tie = equal_to(SOURCE, indices, log10_m0)
    limits: list[Constraint] = [
        hard("known moments", tie)
        if known_mw_sigma is None
        else soft("known moments", tie, 1.5 * known_mw_sigma),
        *site_rows,
        *smoothing_rows,
    ]

    start = float(np.mean(log10_m0)) if log10_m0 else 0.0
    problem = Problem(
        parameters=parameters,
        terms=[*built, *terms],
        data=data,
        observed=frame[plateau_column].to_numpy(dtype=np.float64),
        sigma=sigma,
        constraints=[*limits, *constraints],
        initial={SOURCE: start},
    )
    return problem, frame


def _smoothing(
    block: str,
    *,
    group: str | None,
    nodes: NDArray[np.float64],
    factor: float,
    operator: str,
    coordinate: str | None,
    form: str = "rows",
    log_distance: bool = True,
    data_weight: float = 1.0,
) -> list[Constraint]:
    """The soft rows that smooth one spreading block, weighted by ``factor``.

    ``form="rows"``: rows ``factor * R g``, a penalty ``factor² |R g|²``.
    ``form="integral"``: a penalty ``factor² W ∫ (dᵏg/dxᵏ)² dx``, ``W`` the
    data's total weight and ``x`` the interpolation coordinate.
    """
    if factor < 0:
        raise ValueError(f"smoothing must be non-negative, got {factor}")
    if operator not in ("dtd", "differences", "curvature"):
        raise ValueError(f"unknown smoothing operator {operator!r}")
    if form not in ("rows", "integral"):
        raise ValueError(f"smoothing_form must be 'rows' or 'integral', got {form!r}")
    if form == "rows":
        coordinate = "index" if coordinate is None else coordinate
        if coordinate not in ("index", "log_distance"):
            raise ValueError(f"unknown smoothing coordinate {coordinate!r}")
    else:
        if coordinate is not None:
            raise ValueError(
                "smoothing_form='integral' (the default) integrates over the "
                "interpolation coordinate; smoothing_coordinate applies to "
                "smoothing_form='rows'"
            )
        if operator == "dtd":
            raise ValueError(
                "smoothing_operator='dtd' needs smoothing_form='rows': DᵀD's end "
                "rows are first differences over one spacing, not terms of the "
                "integral smoothing_form='integral' (the default) penalises"
            )
    if factor == 0:
        return []
    suffix = "" if group is None else f" ({group})"
    if form == "integral":
        x = np.log10(nodes) if log_distance else np.asarray(nodes, dtype=np.float64)
        sigma = 1.0 / (factor * math.sqrt(data_weight))
        orders = (2,) if operator == "curvature" else (1, 2)
        return [
            soft(
                f"roughness{suffix}"
                if operator == "curvature"
                else f"roughness {k}{suffix}",
                _integrand(block, k, x),
                sigma,
            )
            for k in orders
        ]
    axis = None if coordinate == "index" else np.log10(nodes)
    if operator == "dtd":
        return [soft(f"roughness{suffix}", dtd(block, axis), 1.0 / factor)]
    if operator == "curvature":
        return [soft(f"roughness{suffix}", roughness(block, 2, axis), 1.0 / factor)]
    return [
        soft(
            f"roughness {order}{suffix}",
            roughness(block, order, axis),
            1.0 / factor,
        )
        for order in (1, 2)
    ]


def _integrand(block: str, order: int, x: NDArray[np.float64]) -> Any:
    """Rows whose squares sum to the midpoint rule for ``∫ (dᵏg/dxᵏ)² dx``:
    each divided difference times the square root of the width it stands
    for."""
    differences = roughness(block, order, x)
    width = np.diff(x) if order == 1 else 0.5 * (x[2:] - x[:-2])
    root = np.sqrt(width)

    def constraint(params: Any) -> jax.Array:
        # Converted here, inside the caller's float64 context.
        return jnp.asarray(root) * differences(params)

    return constraint


def _scale(problem: Problem, blocks: Sequence[str] | None = None) -> float:
    """The smoothing factor at which the roughness rows weigh as much as the
    data rows on :math:`g`: ``sqrt(|J_g|² / |R|²)``, Frobenius norms. ``blocks``
    names the smoothed blocks; by default, the spreading blocks."""
    rough = [c for c in problem.constraints if c.name.startswith("roughness")]
    if not rough:
        raise ValueError("the problem has no smoothing rows to scale")
    _, jacobian, _, _, _ = problem._linearise(problem.initial)
    rows = problem.observed.size
    data = 0.0
    names = [b for b, _ in _spreading_blocks(problem)] if blocks is None else blocks
    for block in names:
        lo, hi = problem._block(block)
        data += float(np.sum(jacobian[:rows, lo:hi] ** 2))
    with float64():
        operator = jax.jacfwd(problem._constraint_fn(rough))(
            jnp.asarray(problem.initial)
        )
    # Built at factor 1, so each row is divided by sigma = 1.
    penalty = float(np.sum(np.asarray(operator) ** 2))
    return math.sqrt(data / penalty)


def smoothing_scale(table: Any, **options: Any) -> float:
    """The smoothing factor at which the roughness rows and the data weigh
    equally on :math:`g`.

    It is ``sqrt(|J_g|² / |R|²)``: ``J_g`` the weighted data rows' derivatives
    with respect to :math:`g`, ``R`` the roughness rows at factor 1. It grows
    with the number of observations and shrinks with their sigma, and it
    changes with the nodes, the operator and the form. It places the factors
    :func:`scan_smoothing` tries; it is not a unit of smoothness. The options
    are :func:`plateau_problem`'s keywords.
    """
    problem, _ = plateau_problem(table, **{**options, "smoothing": 1.0})
    return _scale(problem)


@dataclass(frozen=True)
class LCurve:
    """Misfit against roughness over a set of smoothing factors, and the pick.

    ``table`` has ``smoothing``, ``relative`` (the factor over ``scale``),
    ``mse`` (mean square data residual), ``misfit`` (its square root) and
    ``roughness`` (the norm of what the smoothing penalises, without the
    factor: the smoothing rows at factor 1, over every group). ``pick`` is the factor
    :func:`pick_smoothing` chose; ``scale`` is :func:`smoothing_scale`.
    """

    table: Any
    pick: float
    scale: float = field(default=float("nan"))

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

    ``spreading`` has ``distance_km``, ``log10_g`` and ``stderr``, and
    ``group`` with ``spreading_by``; ``sites`` has ``station`` (the site
    label, ``NET.STA`` where the network is known), ``correction``,
    ``stderr`` and ``n`` (observations), and ``group`` with
    ``site_by_group``; ``events`` has ``event``,
    ``log10_m0``, ``mw``, ``stderr`` (of ``log10_m0``), ``mw_stderr``, ``n``
    and ``medium`` (where its density and velocity came from). ``smoothing``
    is the factor used; ``l_curve`` is the scan it was picked from, or
    ``None`` when it was given. ``observations`` has one row per observation
    used: ``event``, ``station``, ``distance_km``, ``residual`` (observed minus
    predicted :math:`\\log_{10}\\Omega`), ``sigma``, and ``group`` with
    ``spreading_by``.
    """

    spreading: Any
    sites: Any
    events: Any
    solution: Solution
    smoothing: float
    interpolation: Literal["log_distance", "distance"]
    l_curve: LCurve | None = None
    observations: Any = None

    @property
    def groups(self) -> tuple[str, ...]:
        """The ``spreading_by`` groups, or ``()`` for one :math:`g`."""
        if "group" not in self.spreading.columns:
            return ()
        return tuple(dict.fromkeys(str(g) for g in self.spreading["group"]))

    def _curve(self, group: str | None) -> Any:
        if not self.groups:
            if group is not None:
                raise ValueError("this inversion has one G(R); pass no group")
            return self.spreading
        if group is None:
            raise ValueError(
                f"this inversion has one G(R) per group; pass one of {self.groups}"
            )
        rows = self.spreading[self.spreading["group"] == str(group)]
        if rows.empty:
            raise KeyError(f"no group {group!r}; groups are {self.groups}")
        return rows

    def spreading_model(self, group: str | None = None) -> Tabulated:
        """:math:`G(R)` for :func:`specmod.magnitude.station_moments`,
        interpolated as it was inverted; ``group`` picks one with
        ``spreading_by``."""
        curve = self._curve(group)
        return Tabulated.from_log10(
            curve["distance_km"].tolist(),
            curve["log10_g"].tolist(),
            name="plateau_inversion" if group is None else f"plateau_inversion:{group}",
            interpolation=self.interpolation,
        )

    def station_corrections(self, group: str | None = None) -> dict[str, float]:
        """:math:`S_j` by site label, for ``station_corrections=``; ``group``
        picks one group's with ``site_by_group``."""
        sites = self.sites
        if "group" in sites.columns:
            if group is None:
                groups = tuple(dict.fromkeys(str(g) for g in sites["group"]))
                raise ValueError(
                    f"this inversion has site terms per group; pass one of {groups}"
                )
            sites = sites[sites["group"] == str(group)]
            if sites.empty:
                raise KeyError(f"no site terms for group {group!r}")
        elif group is not None:
            raise ValueError("this inversion has one set of site terms; pass no group")
        return {
            str(s): float(c)
            for s, c in zip(sites["station"], sites["correction"], strict=True)
        }


def _penalty_norm(solution: Solution, problem: Problem) -> float:
    """The norm of what the smoothing penalises, without the factor: the
    smoothing rows at factor 1, evaluated at the solution."""
    rough = [c for c in problem.constraints if c.name.startswith("roughness")]
    with float64():
        params = {
            name: jnp.asarray(values) for name, values in solution.parameters.items()
        }
        total = sum(
            float(jnp.sum(jnp.ravel(jnp.asarray(c.fn(params))) ** 2)) for c in rough
        )
    return math.sqrt(total)


def scan_smoothing(
    table: Any,
    factors: Sequence[float] | None = None,
    *,
    misfit: Misfit | str = "least_squares",
    algorithm: Algorithm | str = "direct",
    **options: Any,
) -> LCurve:
    """Solve once per smoothing factor and pick one.

    ``factors`` defaults to :data:`SMOOTHING_SPAN` times
    :func:`smoothing_scale`, so the range follows the data: their number,
    their sigma, the nodes and the smoothing operator. ``misfit`` and
    ``algorithm`` go to :meth:`~specmod.inversion.Problem.solve`; the other
    options are :func:`plateau_problem`'s keywords.
    """
    import pandas as pd  # noqa: PLC0415

    scale = smoothing_scale(table, **options)
    if factors is None:
        low, high, count = SMOOTHING_SPAN
        factors = tuple(float(f) for f in scale * np.geomspace(low, high, count))
    rows = []
    for factor in sorted(float(f) for f in factors):
        problem, _ = plateau_problem(table, **{**options, "smoothing": factor})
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
            f"the L-curve pick, {pick:.3g}, is at the end of the factors scanned "
            f"({curve['smoothing'].iloc[0]:.3g} to {curve['smoothing'].iloc[-1]:.3g}); "
            f"widen them or choose a factor by eye",
            stacklevel=2,
        )
    return LCurve(table=curve, pick=pick, scale=scale)


def invert_plateau(
    table: Any,
    *,
    smoothing: float | Literal["auto"] = "auto",
    smoothing_factors: Sequence[float] | None = None,
    misfit: Misfit | str = "least_squares",
    algorithm: Algorithm | str = "direct",
    **options: Any,
) -> PlateauInversion:
    """Solve :func:`plateau_problem` for ``table``.

    ``smoothing="auto"`` scans ``smoothing_factors`` (by default a range set
    from the data: :func:`scan_smoothing`) and takes :func:`pick_smoothing`'s
    choice; a number sets the factor. ``misfit`` and ``algorithm`` go to
    :meth:`~specmod.inversion.Problem.solve`. The other options are
    :func:`plateau_problem`'s keywords.

    Raises :class:`~specmod.inversion.UnderdeterminedError`, naming what is
    free, when the events of known Mw and the site constraint do not fix every
    level, for instance when the stations fall into groups that share no
    event, or a ``spreading_by`` group has no event tying it to the others.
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
    per_event = frame.groupby(event_column).size()
    _, medium_labels = _event_constants(
        frame,
        problem.labels[SOURCE],
        event_column,
        constants=options.get("constants"),
        medium=options.get("medium"),
        depth_column=options.get("depth_column", "depth_km"),
    )

    curves = []
    for block, group in _spreading_blocks(problem):
        part = pd.DataFrame(
            {
                "distance_km": problem.labels[block],
                "log10_g": solution.parameters[block],
                "stderr": solution.stderr[block],
            }
        )
        if group is not None:
            part.insert(0, "group", group)
        curves.append(part)
    spreading = pd.concat(curves, ignore_index=True)
    site_tables = []
    for block in problem.labels:
        if block != SITE and not block.startswith(f"{SITE}:"):
            continue
        group = None if block == SITE else block[len(SITE) + 1 :]
        rows = (
            frame
            if group is None
            else frame[frame[options["spreading_by"]].astype(str) == group]
        )
        count = rows.groupby(_SITE_LABEL).size()
        part = pd.DataFrame(
            {
                "station": problem.labels[block],
                "correction": solution.parameters[block],
                "stderr": solution.stderr[block],
                "n": [int(count[s]) for s in problem.labels[block]],
            }
        )
        if group is not None:
            part.insert(0, "group", group)
        site_tables.append(part)
    sites = pd.concat(site_tables, ignore_index=True)
    log10_m0 = solution.parameters[SOURCE]
    events = pd.DataFrame(
        {
            "event": problem.labels[SOURCE],
            "log10_m0": log10_m0,
            "mw": (2.0 / 3.0) * (log10_m0 - 9.1),
            "stderr": solution.stderr[SOURCE],
            "mw_stderr": (2.0 / 3.0) * solution.stderr[SOURCE],
            "n": [int(per_event[e]) for e in problem.labels[SOURCE]],
            "medium": medium_labels,
        }
    )
    observations = pd.DataFrame(
        {
            "event": frame[event_column].to_numpy(),
            "station": frame[_SITE_LABEL].to_numpy(),
            "distance_km": frame[options.get("distance_column", "rhyp")].to_numpy(
                dtype=np.float64
            ),
            "residual": solution.residuals,
            "sigma": problem.sigma,
        }
    )
    spreading_by = options.get("spreading_by")
    if spreading_by is not None:
        observations["group"] = frame[spreading_by].astype(str).to_numpy()
    return PlateauInversion(
        spreading=spreading,
        sites=sites,
        events=events,
        solution=solution,
        smoothing=factor,
        interpolation=options.get("interpolation", "log_distance"),
        l_curve=curve,
        observations=observations,
    )


def _node_tables(
    nodes: NDArray[np.float64],
    g: NDArray[np.float64],
    err: NDArray[np.float64],
    x: NDArray[np.float64],
    r: NDArray[np.float64],
    *,
    log_axis: bool,
    min_observations: int,
    threshold: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    axis = np.log10(nodes) if log_axis else nodes
    x = np.log10(x) if log_axis else x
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
    off = np.full(nodes.size, np.nan)
    for i in range(1, nodes.size - 1):
        line = np.interp(axis[i], [axis[i - 1], axis[i + 1]], [g[i - 1], g[i + 1]])
        off[i] = g[i] - line
    with np.errstate(invalid="ignore", divide="ignore"):
        z = off / err
    node_columns = {
        "distance_km": nodes,
        "off_line": off,
        "off_line_z": z,
        "removable": np.abs(z) < 1.0,
    }
    return rows, node_columns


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
    error there. With ``spreading_by``, both tables have a ``group`` column
    and each group is read from its own observations.
    """
    import pandas as pd  # noqa: PLC0415

    log_axis = result.interpolation == "log_distance"
    obs = result.observations
    intervals, nodes = [], []
    for group in result.groups or (None,):
        curve = result._curve(group)
        rows = obs if group is None else obs[obs["group"] == group]
        found, columns = _node_tables(
            curve["distance_km"].to_numpy(dtype=np.float64),
            curve["log10_g"].to_numpy(dtype=np.float64),
            curve["stderr"].to_numpy(dtype=np.float64),
            rows["distance_km"].to_numpy(dtype=np.float64),
            rows["residual"].to_numpy(dtype=np.float64),
            log_axis=log_axis,
            min_observations=min_observations,
            threshold=threshold,
        )
        interval_table = pd.DataFrame(found)
        node_table = pd.DataFrame(columns)
        if group is not None:
            interval_table.insert(0, "group", group)
            node_table.insert(0, "group", group)
        intervals.append(interval_table)
        nodes.append(node_table)
    return (
        pd.concat(intervals, ignore_index=True),
        pd.concat(nodes, ignore_index=True),
    )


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
    ``"spreading"`` (one per group with ``spreading_by``) and ``"site"``.

    A draw is solved as weights on the original observations, each weight
    the number of times that observation was drawn, so every draw has the
    same shape and reuses JAX's compiled operations. An observation not drawn
    keeps a weight of 1e-8; an event or station with no observation drawn is
    left out of that draw's statistics.
    """
    from .bootstrap import Bootstrap, multiplicities  # noqa: PLC0415

    smoothing = options.pop("smoothing", "auto")
    factors = options.pop("smoothing_factors", None)
    if smoothing == "auto":
        smoothing = scan_smoothing(
            table, factors, misfit=misfit, algorithm=algorithm, **options
        ).pick
    event_column = options.get("event_column", "event")
    frame = _prepared(
        table,
        event_column=event_column,
        station_column=options.get("station_column", "station"),
        distance_column=options.get("distance_column", "rhyp"),
        plateau_column=options.get("plateau_column", "llpsp"),
        network_column=options.get("network_column", "network"),
        station_aliases=options.get("station_aliases"),
    )
    known = list(options.get("known_mw", {}))
    rng = np.random.default_rng(seed)
    collected: dict[str, dict[Hashable, list[float]]] = {}
    failed = 0
    with warnings.catch_warnings():
        # A missing-uncertainty warning, if any, was given by the scan above.
        warnings.simplefilter("ignore", UserWarning)
        for _ in range(draws):
            counts = multiplicities(
                frame,
                rng,
                groups=event_column if resample == "event" else None,
                always=known if resample == "event" else (),
            )
            weighted = frame.assign(
                _bootstrap_weight=np.where(counts > 0, counts, 1e-8)
            ).drop(columns=[_SITE_LABEL])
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
                SITE: set(used.loc[drawn, _SITE_LABEL]),
            }
            for block, labels in solution.labels.items():
                store = collected.setdefault(block, {})
                kind = SITE if block.startswith(f"{SITE}:") else block
                for label, value in zip(
                    labels, solution.parameters[block], strict=True
                ):
                    if kind in present and label not in present[kind]:
                        continue
                    store.setdefault(label, []).append(float(value))
    values = {
        block: {label: np.asarray(v) for label, v in store.items()}
        for block, store in collected.items()
    }
    return Bootstrap(values=values, draws=draws - failed, failed=failed)
