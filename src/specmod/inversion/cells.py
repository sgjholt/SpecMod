"""Cell layouts, and keeping a limited number of events per cell.

A layout assigns points (one row of coordinates each) to cells:
:class:`RegularGrid` by edges along each axis, :class:`VoronoiCells` by the
nearest seed. Any object with an ``assign(points)`` method returning one
integer label per point, ``-1`` for outside, is a layout too.

:func:`limit_per_cell` keeps, in each cell, the events with the most
observations, so a swarm does not outweigh the rest of a data set.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .geo import Projection

__all__ = [
    "CellLayout",
    "CellSelection",
    "RegularGrid",
    "VoronoiCells",
    "limit_per_cell",
]


@runtime_checkable
class CellLayout(Protocol):
    """Anything that assigns points to integer cell labels; ``-1`` is outside."""

    def assign(self, points: ArrayLike) -> NDArray[np.int64]: ...


def _points(points: ArrayLike) -> NDArray[np.float64]:
    array = np.asarray(points, dtype=np.float64)
    return array[:, None] if array.ndim == 1 else array


@dataclass(frozen=True)
class RegularGrid:
    """Cells between consecutive edges along each axis.

    ``edges`` holds one increasing sequence per coordinate. A point belongs to
    the cell ``(lo, hi]`` on every axis, so a point on the lowest edge is
    outside. Labels count through the cells in C order, last axis fastest.
    """

    edges: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        for axis in self.edges:
            if len(axis) < 2 or np.any(np.diff(axis) <= 0):
                raise ValueError("each axis needs at least two increasing edges")

    @classmethod
    def from_bounds(
        cls, bounds: Sequence[tuple[float, float]], edges: Sequence[int]
    ) -> RegularGrid:
        """``edges[i]`` evenly spaced edges over ``bounds[i]``, ``(low, high)``."""
        if len(bounds) != len(edges):
            raise ValueError(f"got {len(bounds)} bounds and {len(edges)} edge counts")
        return cls(
            tuple(
                tuple(float(v) for v in np.linspace(lo, hi, n))
                for (lo, hi), n in zip(bounds, edges, strict=True)
            )
        )

    @classmethod
    def spanning(cls, points: ArrayLike, cells: Sequence[int]) -> RegularGrid:
        """``cells[i]`` equal cells along axis ``i`` covering every point, the
        lowest edge just below the smallest coordinate."""
        array = _points(points)
        low, high = array.min(axis=0), array.max(axis=0)
        pad = 1e-9 * np.maximum(high - low, 1.0)
        return cls.from_bounds(
            list(zip(low - pad, high, strict=True)), [n + 1 for n in cells]
        )

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(axis) - 1 for axis in self.edges)

    @property
    def centres(self) -> NDArray[np.float64]:
        """The centre of each cell, in label order."""
        mids = [0.5 * (np.asarray(a[1:]) + np.asarray(a[:-1])) for a in self.edges]
        grid = np.meshgrid(*mids, indexing="ij")
        return np.stack([g.ravel() for g in grid], axis=1)

    def assign(self, points: ArrayLike) -> NDArray[np.int64]:
        array = _points(points)
        if array.shape[1] != len(self.edges):
            raise ValueError(
                f"points have {array.shape[1]} coordinates; the grid has "
                f"{len(self.edges)} axes"
            )
        index = []
        inside = np.ones(array.shape[0], dtype=bool)
        for axis, edges in enumerate(self.edges):
            e = np.asarray(edges)
            x = array[:, axis]
            inside &= (x > e[0]) & (x <= e[-1])
            index.append(np.clip(np.searchsorted(e, x, side="left") - 1, 0, e.size - 2))
        labels = np.ravel_multi_index(tuple(index), self.shape)
        return np.where(inside, labels, -1).astype(np.int64)


@dataclass(frozen=True)
class VoronoiCells:
    """Each point in the cell of its nearest seed.

    ``seeds`` is one row of coordinates per cell; a cell's label is its row.
    Distances are Euclidean, so the coordinates must share a unit: east and
    north in km from a :class:`~specmod.inversion.geo.Projection`, and depth
    in km. ``projection`` records the one the seeds are in;
    :func:`limit_per_cell` then projects longitude and latitude before
    assigning. :meth:`even_over` builds both from longitudes and latitudes.
    """

    seeds: NDArray[np.float64] = field(repr=False)
    projection: Projection | None = None

    def __post_init__(self) -> None:
        seeds = _points(self.seeds)
        if seeds.shape[0] < 1:
            raise ValueError("a Voronoi layout needs at least one seed")
        object.__setattr__(self, "seeds", seeds)

    @classmethod
    def random(
        cls, bounds: Sequence[tuple[float, float]], n: int, *, seed: int | None = None
    ) -> VoronoiCells:
        """``n`` seeds drawn uniformly within ``bounds``, ``(low, high)`` per axis."""
        rng = np.random.default_rng(seed)
        low = np.array([b[0] for b in bounds], dtype=np.float64)
        high = np.array([b[1] for b in bounds], dtype=np.float64)
        return cls(low + (high - low) * rng.random((n, len(bounds))))

    @classmethod
    def even(
        cls,
        bounds: Sequence[tuple[float, float]],
        n: int,
        *,
        seed: int | None = None,
        iterations: int = 30,
        samples: int = 20_000,
    ) -> VoronoiCells:
        """``n`` cells of about equal size within ``bounds``.

        Lloyd's algorithm on a uniform sample of the box: random seeds, each
        moved to the centroid of its cell, ``iterations`` times. Different
        ``seed`` values give different layouts of the same evenness.
        """
        rng = np.random.default_rng(seed)
        low = np.array([b[0] for b in bounds], dtype=np.float64)
        high = np.array([b[1] for b in bounds], dtype=np.float64)
        sample = low + (high - low) * rng.random((samples, len(bounds)))
        seeds = sample[rng.choice(samples, n, replace=False)].copy()
        for _ in range(iterations):
            nearest = _nearest(seeds, sample)
            for k in range(n):
                members = sample[nearest == k]
                if members.size:
                    seeds[k] = members.mean(axis=0)
        return cls(seeds)

    @classmethod
    def even_over(
        cls,
        lon: ArrayLike,
        lat: ArrayLike,
        n: int,
        *,
        depth_km: ArrayLike | None = None,
        projection: Projection | None = None,
        seed: int | None = None,
        margin_km: float = 1.0,
    ) -> VoronoiCells:
        """``n`` even cells over points given as longitude and latitude (and
        depth in km), in ``projection`` (by default azimuthal equidistant,
        centred on the points), covering their extent plus ``margin_km``."""
        chosen = (
            projection if projection is not None else Projection.centred_on(lon, lat)
        )
        points = chosen.points(lon, lat, depth_km)
        low, high = points.min(axis=0) - margin_km, points.max(axis=0) + margin_km
        layout = cls.even(list(zip(low, high, strict=True)), n, seed=seed)
        return cls(layout.seeds, projection=chosen)

    @property
    def centres(self) -> NDArray[np.float64]:
        """The seeds, in label order, in the layout's coordinates."""
        return self.seeds

    def centres_lonlat(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The seeds as longitude and latitude; needs ``projection``."""
        if self.projection is None:
            raise ValueError("these cells have no projection to convert back with")
        return self.projection.inverse(self.seeds[:, 0], self.seeds[:, 1])

    def assign(self, points: ArrayLike) -> NDArray[np.int64]:
        return _nearest(self.seeds, _points(points))


def _nearest(
    seeds: NDArray[np.float64], points: NDArray[np.float64]
) -> NDArray[np.int64]:
    from scipy.spatial import cKDTree  # noqa: PLC0415

    _, index = cKDTree(seeds).query(points)
    return np.asarray(index, dtype=np.int64)


@dataclass(frozen=True)
class CellSelection:
    """The rows kept, and the reasoning per event.

    ``table`` is the input with only the kept events' rows. ``events`` has one
    row per event: ``event``, ``cell`` (``-1`` outside the layout), ``rank``
    (the value events were ranked by) and ``kept``.
    """

    table: Any
    events: Any


def limit_per_cell(
    table: Any,
    cells: CellLayout | Callable[[NDArray[np.float64]], ArrayLike] | str,
    per_cell: int,
    *,
    event_column: str = "event",
    coordinates: Sequence[str] = ("longitude", "latitude", "depth_km"),
    rank: str | None = None,
    keep: Iterable[Hashable] = (),
    outside: Literal["drop", "keep"] = "drop",
) -> CellSelection:
    """Keep at most ``per_cell`` events in each cell, those ranked highest.

    ``table`` has one row per observation (or per event). Each event's
    coordinates are its first row's ``coordinates``. ``cells`` is a layout, a
    function from an ``(events, coordinates)`` array to labels, or the name of
    a column already holding each row's cell. ``rank`` names a column to rank
    events by, highest first; by default events are ranked by their number of
    rows. Ties go to the event whose label sorts first. Events in ``keep``
    stay whatever their cell. Events outside the layout (label ``-1``) are
    dropped, or kept with ``outside="keep"``.

    A :class:`RegularGrid` takes the coordinates as they are, degrees
    included. :class:`VoronoiCells` measure Euclidean distance: with a
    ``projection`` the first two coordinates are read as longitude and
    latitude and projected to km; without one, coordinates named as longitude
    and latitude raise, and values that look like degrees warn.
    """
    import pandas as pd  # noqa: PLC0415

    if per_cell < 1:
        raise ValueError(f"per_cell must be at least 1, got {per_cell}")
    grouped = table.groupby(event_column, sort=True)
    events = pd.DataFrame({"event": list(grouped.groups)})
    if isinstance(cells, str):
        events["cell"] = grouped[cells].first().to_numpy(dtype=np.int64)
    else:
        missing = [c for c in coordinates if c not in table.columns]
        if missing:
            raise ValueError(
                f"the table has no {missing} column; name the coordinate columns "
                f"with coordinates="
            )
        points = grouped[list(coordinates)].first().to_numpy(dtype=np.float64)
        points = _in_layout_units(cells, points, coordinates)
        assign = cells.assign if isinstance(cells, CellLayout) else cells
        events["cell"] = np.asarray(assign(points), dtype=np.int64)
    events["rank"] = (
        grouped.size().to_numpy()
        if rank is None
        else grouped[rank].first().to_numpy(dtype=np.float64)
    )

    ordered = events.sort_values(
        ["cell", "rank", "event"], ascending=[True, False, True], kind="stable"
    )
    top = ordered.groupby("cell", sort=False).head(per_cell).index
    kept = events.index.isin(top)
    if outside == "drop":
        kept &= events["cell"].to_numpy() >= 0
    elif outside == "keep":
        kept |= events["cell"].to_numpy() < 0
    else:
        raise ValueError(f"outside must be 'drop' or 'keep', got {outside!r}")
    kept |= events["event"].isin(set(keep)).to_numpy()
    events["kept"] = kept
    chosen = set(events.loc[kept, "event"])
    return CellSelection(
        table=table[table[event_column].isin(chosen)].reset_index(drop=True),
        events=events,
    )


def _in_layout_units(
    cells: Any, points: NDArray[np.float64], coordinates: Sequence[str]
) -> NDArray[np.float64]:
    """Project longitude and latitude for Voronoi cells that carry a
    projection; refuse or warn when they would measure degrees."""
    if not isinstance(cells, VoronoiCells):
        return points
    if cells.projection is not None:
        projected = cells.projection.points(points[:, 0], points[:, 1])
        return np.column_stack([projected, points[:, 2:]])
    names = [c.lower() for c in coordinates[:2]]
    if any("lon" in n for n in names) or any("lat" in n for n in names):
        raise ValueError(
            f"Voronoi cells measure Euclidean distance, and {list(coordinates[:2])} "
            f"look like longitude and latitude. Build the cells with "
            f"VoronoiCells.even_over(lon, lat, n), which projects to km, or give "
            f"coordinates already in km"
        )
    if (
        points.shape[1] >= 2
        and np.all(np.abs(points[:, 0]) <= 180)
        and np.all(np.abs(points[:, 1]) <= 90)
        and np.ptp(points[:, 0]) < 20
        and np.ptp(points[:, 1]) < 20
    ):
        warnings.warn(
            "the coordinates given to Voronoi cells span less than 20 units and "
            "fit longitude and latitude; if they are degrees, project them to km",
            stacklevel=3,
        )
    return points
