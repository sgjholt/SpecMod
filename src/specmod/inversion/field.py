"""Fields along ray paths: path terms on cells, covariance, kriging.

A field (attenuation, say) takes one value per cell of a layout from
:mod:`specmod.inversion.cells`: a regular grid or Voronoi cells, in 2D or 3D.
Each observation sees the field integrated along its straight path:

.. math::

    \\sum_c L_{rc}\\, q_c

:func:`path_lengths` gives :math:`L_{rc}`, the length of path :math:`r` in
cell :math:`c`, and :func:`path_integral` the term.

:class:`Covariance` describes how the field varies with separation. The same
object serves :func:`covariance_prior`, a soft constraint inside the
inversion, and :func:`krige`, which turns cell values into a continuous field
on any set of points. :func:`mean_field` averages the fields of several
layouts on common points. :func:`field_table` returns a field with its
longitudes, latitudes and the projection's CRS.

Positions are east, north and depth in km from a
:class:`~specmod.inversion.geo.Projection`. A straight path in the projection
stands for the geodesic between source and station; in the default
azimuthal equidistant projection the two differ in length by well under a
km over a few hundred km.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike, NDArray

from .cells import CellLayout
from .core import ConstraintFunction, Data, Params, TermFunction
from .geo import Projection

__all__ = [
    "Covariance",
    "covariance_prior",
    "field_table",
    "krige",
    "mean_field",
    "path_integral",
    "path_lengths",
]


def path_lengths(
    layout: CellLayout,
    starts: ArrayLike,
    ends: ArrayLike,
    n_cells: int,
    *,
    step: float = 1.0,
) -> NDArray[np.float64]:
    """Length of each straight path in each cell, one row per path.

    ``starts`` and ``ends`` are one row of coordinates per path, in the units
    of ``layout``: east, north (and depth) in km from a
    :class:`~specmod.inversion.geo.Projection`. Each path is cut into pieces no
    longer than ``step``, and each piece is counted in the cell of its
    midpoint; a piece outside the layout is not counted. ``n_cells`` is the
    number of cells, the width of the result. Rows sum to the path length
    inside the layout.
    """
    a = np.atleast_2d(np.asarray(starts, dtype=np.float64))
    b = np.atleast_2d(np.asarray(ends, dtype=np.float64))
    if a.shape != b.shape:
        raise ValueError(f"got {a.shape} starts and {b.shape} ends")
    if step <= 0:
        raise ValueError(f"step must be positive, got {step}")
    length = np.linalg.norm(b - a, axis=1)
    pieces = np.maximum(np.ceil(length / step).astype(int), 1)
    path = np.repeat(np.arange(a.shape[0]), pieces)
    offset = np.concatenate([[0], np.cumsum(pieces)[:-1]])
    position = (np.arange(path.size) - np.repeat(offset, pieces) + 0.5) / np.repeat(
        pieces, pieces
    )
    midpoints = a[path] + position[:, None] * (b - a)[path]
    cell = np.asarray(layout.assign(midpoints), dtype=np.int64)
    inside = cell >= 0
    if np.any(cell >= n_cells):
        raise ValueError(f"the layout returned cell {cell.max()}; n_cells is {n_cells}")
    out = np.zeros((a.shape[0], n_cells))
    np.add.at(
        out,
        (path[inside], cell[inside]),
        (length / pieces)[path][inside],
    )
    return out


def path_integral(block: str, lengths: ArrayLike) -> TermFunction:
    """``lengths @ params[block]``: a field of cell values integrated along
    each path. ``lengths`` is :func:`path_lengths`' result, one row per
    observation."""
    matrix = np.asarray(lengths, dtype=np.float64)

    def term(params: Params, data: Data) -> jax.Array:
        return jnp.asarray(matrix) @ params[block]

    return term


@dataclass(frozen=True)
class Covariance:
    """Covariance of a field between two points, by their separation.

    ``sill`` is the variance, ``length`` the correlation length in the
    points' units. ``kind``:

    - ``"exponential"``: ``sill * exp(-d / length)``
    - ``"gaussian"``: ``sill * exp(-(d / length)²)``
    - ``"matern32"``: ``sill * (1 + √3 d / length) exp(-√3 d / length)``
    """

    length: float
    sill: float = 1.0
    kind: Literal["exponential", "gaussian", "matern32"] = "exponential"

    def __post_init__(self) -> None:
        if not self.length > 0 or not self.sill > 0:
            raise ValueError("length and sill must be positive")
        if self.kind not in ("exponential", "gaussian", "matern32"):
            raise ValueError(f"unknown covariance kind {self.kind!r}")

    def __call__(self, distance: ArrayLike) -> NDArray[np.float64]:
        h = np.asarray(distance, dtype=np.float64) / self.length
        if self.kind == "exponential":
            shape = np.exp(-h)
        elif self.kind == "gaussian":
            shape = np.exp(-(h**2))
        else:
            s = math.sqrt(3.0) * h
            shape = (1.0 + s) * np.exp(-s)
        out: NDArray[np.float64] = self.sill * shape
        return out

    def matrix(self, a: ArrayLike, b: ArrayLike | None = None) -> NDArray[np.float64]:
        """Covariance between every point of ``a`` and every point of ``b``
        (``a`` itself by default)."""
        from scipy.spatial.distance import cdist  # noqa: PLC0415

        x = np.atleast_2d(np.asarray(a, dtype=np.float64))
        y = x if b is None else np.atleast_2d(np.asarray(b, dtype=np.float64))
        return self(cdist(x, y))


def covariance_prior(
    block: str,
    centres: ArrayLike,
    covariance: Covariance,
    *,
    mean: float = 0.0,
    jitter: float = 1e-8,
) -> ConstraintFunction:
    """Rows ``W (q - mean)`` with ``WᵀW = C⁻¹``, for a soft constraint with
    ``sigma=1``.

    Adds ``(q - mean)ᵀ C⁻¹ (q - mean)`` to the misfit: the field's values at
    ``centres`` (one row per value in ``block``) are drawn from a Gaussian
    with covariance ``C``. ``jitter`` times the sill is added to the diagonal
    so the Cholesky factor exists.
    """
    from scipy.linalg import cholesky, solve_triangular  # noqa: PLC0415

    c = covariance.matrix(centres)
    c[np.diag_indices_from(c)] += jitter * covariance.sill
    lower = cholesky(c, lower=True)
    whiten = solve_triangular(lower, np.eye(c.shape[0]), lower=True)

    def constraint(params: Params) -> jax.Array:
        return jnp.asarray(whiten) @ (params[block] - mean)

    return constraint


def krige(
    points: ArrayLike,
    values: ArrayLike,
    targets: ArrayLike,
    covariance: Covariance,
    *,
    variances: ArrayLike | None = None,
    mean: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The field at ``targets`` from values at ``points``, and its variance.

    Ordinary kriging, with the mean estimated, or simple kriging about
    ``mean`` when it is given. ``variances`` (one per value, such as the
    squared standard errors of cell values) are added to the covariance's
    diagonal, so uncertain values are trusted less.
    """
    p = np.atleast_2d(np.asarray(points, dtype=np.float64))
    v = np.asarray(values, dtype=np.float64)
    t = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    c = covariance.matrix(p)
    if variances is not None:
        c[np.diag_indices_from(c)] += np.asarray(variances, dtype=np.float64)
    c[np.diag_indices_from(c)] += 1e-10 * covariance.sill
    c0 = covariance.matrix(p, t)
    n = p.shape[0]
    if mean is not None:
        weights = np.linalg.solve(c, c0)
        estimate = mean + weights.T @ (v - mean)
        variance = covariance.sill - np.sum(weights * c0, axis=0)
        return estimate, np.clip(variance, 0.0, None)
    system = np.block([[c, np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
    rhs = np.vstack([c0, np.ones((1, t.shape[0]))])
    solved = np.linalg.solve(system, rhs)
    weights, lagrange = solved[:n], solved[n]
    estimate = weights.T @ v
    variance = covariance.sill - np.sum(weights * c0, axis=0) - lagrange
    return estimate, np.clip(variance, 0.0, None)


def mean_field(
    fields: Iterable[tuple[ArrayLike, ArrayLike]],
    targets: ArrayLike,
    *,
    covariance: Covariance | None = None,
    layouts: Sequence[CellLayout] | None = None,
) -> NDArray[np.float64]:
    """The average at ``targets`` of several solutions, one per cell layout.

    Each item of ``fields`` is ``(centres, values)`` for one layout. With
    ``covariance``, each is kriged to ``targets``; otherwise ``layouts`` (in
    the same order) assigns each target the value of the cell it falls in.
    """
    t = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    total = np.zeros(t.shape[0])
    count = 0
    items = list(fields)
    if covariance is None and (layouts is None or len(layouts) != len(items)):
        raise ValueError("without a covariance, give one layout per field")
    for i, (centres, values) in enumerate(items):
        if covariance is not None:
            estimate, _ = krige(centres, values, t, covariance)
        else:
            assert layouts is not None
            cell = layouts[i].assign(t)
            estimate = np.where(
                cell >= 0, np.asarray(values)[np.clip(cell, 0, None)], np.nan
            )
        total = total + estimate
        count += 1
    if count == 0:
        raise ValueError("no fields to average")
    return total / count


def field_table(
    projection: Projection,
    points: ArrayLike,
    values: ArrayLike,
    *,
    variance: ArrayLike | None = None,
) -> Any:
    """A field as a DataFrame: ``lon``, ``lat``, ``east_km``, ``north_km``
    (and ``depth_km`` for 3D points), ``value`` and, if given, ``variance``.
    ``attrs["crs"]`` holds the projection's WKT."""
    import pandas as pd  # noqa: PLC0415

    p = np.atleast_2d(np.asarray(points, dtype=np.float64))
    lon, lat = projection.inverse(p[:, 0], p[:, 1])
    table = pd.DataFrame(
        {"lon": lon, "lat": lat, "east_km": p[:, 0], "north_km": p[:, 1]}
    )
    if p.shape[1] > 2:
        table["depth_km"] = p[:, 2]
    table["value"] = np.asarray(values, dtype=np.float64)
    if variance is not None:
        table["variance"] = np.asarray(variance, dtype=np.float64)
    table.attrs["crs"] = projection.to_wkt()
    return table
