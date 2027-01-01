"""What a table of observations covers, before inverting it.

:func:`distance_nodes` places nodes over the data's distances.
:func:`coverage` counts observations, events and stations per node interval,
per station and per event, and splits the events and stations into groups
that share no observation. :func:`plot_coverage` draws the distances against
the nodes.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "NODES_PER_DECADE",
    "Coverage",
    "coverage",
    "distance_nodes",
    "plot_coverage",
    "with_nodes",
]


#: Nodes per decade of distance that :func:`distance_nodes` places when no
#: count is given: a spacing of 0.125 in ``log10`` distance.
NODES_PER_DECADE = 8.0


def distance_nodes(
    distances_km: ArrayLike,
    n: int | None = None,
    *,
    per_decade: float = NODES_PER_DECADE,
    low: float | None = None,
    high: float | None = None,
) -> NDArray[np.float64]:
    """Nodes evenly spaced in ``log10`` distance.

    From ``low`` to ``high`` km, by default the shortest and longest of
    ``distances_km``, so every observation lies within the nodes. ``n`` sets
    the count; without it the count follows the range, ``per_decade`` nodes
    per factor of ten in distance (at least three), so a local network
    spanning 5 to 150 km and a regional one spanning 10 to 2,000 km get the
    same spacing.
    """
    d = np.asarray(distances_km, dtype=np.float64)
    d = d[np.isfinite(d)]
    start = float(d.min()) if low is None else float(low)
    stop = float(d.max()) if high is None else float(high)
    if not 0 < start < stop:
        raise ValueError(f"nodes need 0 < low < high, got low={start} and high={stop}")
    if n is None:
        if per_decade <= 0:
            raise ValueError(f"per_decade must be positive, got {per_decade}")
        n = max(3, math.ceil(per_decade * math.log10(stop / start)) + 1)
    if n < 2:
        raise ValueError(f"need at least two nodes, got {n}")
    return np.geomspace(start, stop, n)


@dataclass(frozen=True)
class Coverage:
    """Counts of what the observations reach.

    ``by_node`` has one row per interval between neighbouring nodes:
    ``low_km``, ``high_km``, ``observations``, ``events`` and ``stations``.
    ``by_station`` has ``station``, ``observations``, ``events``,
    ``min_km`` and ``max_km``. ``by_event`` has ``event``, ``observations``,
    ``stations``, ``min_km`` and ``max_km``. ``groups`` lists each connected
    set of events and stations: stations in different groups share no event,
    so their corrections have no common level.
    """

    by_node: Any
    by_station: Any
    by_event: Any
    groups: tuple[tuple[tuple[Hashable, ...], tuple[Hashable, ...]], ...]

    @property
    def connected(self) -> bool:
        return len(self.groups) <= 1

    @property
    def empty_intervals(self) -> Any:
        """Intervals between nodes that no observation falls in."""
        return self.by_node[self.by_node["observations"] == 0]


def _groups(
    events: Sequence[Hashable], stations: Sequence[Hashable]
) -> tuple[tuple[tuple[Hashable, ...], tuple[Hashable, ...]], ...]:
    """Connected components of the event-station graph."""
    parent: dict[tuple[str, Hashable], tuple[str, Hashable]] = {}

    def find(x: tuple[str, Hashable]) -> tuple[str, Hashable]:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for event, station in zip(events, stations, strict=True):
        a, b = find(("event", event)), find(("station", station))
        if a != b:
            parent[b] = a
    members: dict[tuple[str, Hashable], list[tuple[str, Hashable]]] = {}
    for node in list(parent):
        members.setdefault(find(node), []).append(node)
    out = []
    for group in members.values():
        evs = tuple(
            sorted((label for kind, label in group if kind == "event"), key=str)
        )
        sts = tuple(
            sorted((label for kind, label in group if kind == "station"), key=str)
        )
        out.append((evs, sts))
    out.sort(key=lambda g: -len(g[0]) - len(g[1]))
    return tuple(out)


def coverage(
    table: Any,
    nodes_km: ArrayLike | None = None,
    *,
    event_column: str = "event",
    station_column: str = "station",
    distance_column: str = "rhyp",
) -> Coverage:
    """Observations, events and stations per node interval, station and event.

    ``nodes_km`` defaults to :func:`distance_nodes` over the table's
    distances. An observation on a node counts in the interval above it,
    except on the last node.
    """
    import pandas as pd  # noqa: PLC0415

    frame = table[[event_column, station_column, distance_column]].dropna()
    distance = frame[distance_column].to_numpy(dtype=np.float64)
    nodes = (
        distance_nodes(distance)
        if nodes_km is None
        else np.asarray(nodes_km, dtype=np.float64)
    )
    interval = np.clip(np.searchsorted(nodes, distance, side="right") - 1, 0, None)
    interval[distance == nodes[-1]] = nodes.size - 2
    inside = (distance >= nodes[0]) & (distance <= nodes[-1])

    rows = []
    for i in range(nodes.size - 1):
        hit = frame[inside & (interval == i)]
        rows.append(
            {
                "low_km": float(nodes[i]),
                "high_km": float(nodes[i + 1]),
                "observations": len(hit),
                "events": int(hit[event_column].nunique()),
                "stations": int(hit[station_column].nunique()),
            }
        )
    by_node = pd.DataFrame(rows)

    by_station = (
        frame.groupby(station_column)
        .agg(
            observations=(distance_column, "size"),
            events=(event_column, "nunique"),
            min_km=(distance_column, "min"),
            max_km=(distance_column, "max"),
        )
        .reset_index()
        .rename(columns={station_column: "station"})
    )
    by_event = (
        frame.groupby(event_column)
        .agg(
            observations=(distance_column, "size"),
            stations=(station_column, "nunique"),
            min_km=(distance_column, "min"),
            max_km=(distance_column, "max"),
        )
        .reset_index()
        .rename(columns={event_column: "event"})
    )
    groups = _groups(frame[event_column].tolist(), frame[station_column].tolist())
    return Coverage(
        by_node=by_node, by_station=by_station, by_event=by_event, groups=groups
    )


def plot_coverage(
    table: Any,
    nodes_km: ArrayLike | None = None,
    *,
    station_column: str = "station",
    distance_column: str = "rhyp",
) -> Any:
    """Two panels: observations per distance, and each station's distances,
    with the nodes marked. Returns the Matplotlib figure."""
    import matplotlib.pyplot as plt  # noqa: PLC0415

    frame = table[[station_column, distance_column]].dropna()
    distance = frame[distance_column].to_numpy(dtype=np.float64)
    nodes = (
        distance_nodes(distance)
        if nodes_km is None
        else np.asarray(nodes_km, dtype=np.float64)
    )
    order = frame.groupby(station_column)[distance_column].median().sort_values().index
    fig, (top, bottom) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(7, 3 + 0.15 * len(order)),
        height_ratios=[1, max(1.0, 0.1 * len(order))],
    )
    bins = np.geomspace(nodes[0], nodes[-1], 60)
    top.hist(distance, bins=bins, color="0.4")
    top.set_ylabel("observations")
    for i, station in enumerate(order):
        d = frame.loc[frame[station_column] == station, distance_column]
        bottom.plot(d, np.full(len(d), i), "|", color="0.2", ms=6)
    bottom.set_yticks(range(len(order)), [str(s) for s in order], fontsize=6)
    bottom.set_xlabel("distance [km]")
    for ax in (top, bottom):
        ax.set_xscale("log")
        for node in nodes:
            ax.axvline(node, color="C1", lw=0.6)
    fig.tight_layout()
    return fig


def with_nodes(
    nodes_km: ArrayLike,
    *,
    add: ArrayLike = (),
    remove: ArrayLike = (),
) -> NDArray[np.float64]:
    """``nodes_km`` with nodes added and removed, sorted.

    For acting on :func:`~specmod.inversion.plateau.node_diagnostics`: add its
    ``split_km`` values, remove its ``removable`` nodes, or any others. A node
    to remove that is not among the nodes raises; the first and last cannot
    be removed.
    """
    nodes = np.asarray(nodes_km, dtype=np.float64)
    gone = np.asarray(remove, dtype=np.float64)
    for value in gone:
        if not np.any(np.isclose(nodes, value)):
            raise ValueError(f"{value} km is not a node")
        if np.isclose(value, nodes[0]) or np.isclose(value, nodes[-1]):
            raise ValueError("the first and last nodes bound the data; keep them")
    kept = (
        nodes[~np.any(np.isclose(nodes[:, None], gone[None, :]), axis=1)]
        if gone.size
        else nodes
    )
    extra = np.asarray(add, dtype=np.float64)
    extra = extra[np.isfinite(extra)]
    return np.unique(np.concatenate([kept, extra]))
