"""Building blocks for terms and constraints.

Each function here returns a plain function of the kind :class:`Term` and
:class:`Constraint` take, so a model can mix them with hand-written ones.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike, NDArray

from .core import ConstraintFunction, Data, Params, TermFunction

__all__ = [
    "codes",
    "dtd",
    "equal_to",
    "indexed",
    "interpolated",
    "roughness",
    "sum_to_zero",
    "value_at",
]


def codes(
    values: ArrayLike, labels: Sequence[Hashable] | None = None
) -> tuple[NDArray[np.int64], tuple[Hashable, ...]]:
    """Integer codes for a column of labels, and the labels in code order.

    Without ``labels``, the labels are the sorted distinct values. With them, a
    value missing from ``labels`` raises ``KeyError`` naming it.
    """
    column = np.asarray(values, dtype=object)
    order = tuple(sorted(set(column.tolist()))) if labels is None else tuple(labels)
    position = {label: i for i, label in enumerate(order)}
    missing = sorted({str(v) for v in column.tolist() if v not in position})
    if missing:
        raise KeyError(f"labels not in the parameter block: {missing[:10]}")
    return np.array([position[v] for v in column.tolist()], dtype=np.int64), order


def indexed(block: str, column: str) -> TermFunction:
    """``params[block][data[column]]``: one parameter per observation, picked by an
    integer index column, such as an event or station code from :func:`codes`."""

    def term(params: Params, data: Data) -> jax.Array:
        return params[block][data[column]]

    return term


def interpolated(
    block: str, nodes: ArrayLike, column: str, *, log: bool = True
) -> TermFunction:
    """A block of node values, interpolated linearly to each observation's
    ``column`` value.

    ``log=True`` interpolates in ``log10`` of the column, as for distance
    nodes. Values outside the nodes take the nearest node's value; check the
    data's range against the nodes before building the problem.
    """
    grid = np.asarray(nodes, dtype=np.float64)
    if grid.ndim != 1 or grid.size < 2 or np.any(np.diff(grid) <= 0):
        raise ValueError("nodes must be at least two increasing values")
    if log and np.any(grid <= 0):
        raise ValueError("nodes must be positive to interpolate in log10")
    axis = np.log10(grid) if log else grid

    def term(params: Params, data: Data) -> jax.Array:
        x = data[column]
        where = jnp.log10(x) if log else x
        return jnp.interp(where, jnp.asarray(axis), params[block])

    return term


def sum_to_zero(block: str) -> ConstraintFunction:
    """The block's values sum to zero."""

    def constraint(params: Params) -> jax.Array:
        return jnp.sum(params[block])[None]

    return constraint


def equal_to(block: str, indices: ArrayLike, values: ArrayLike) -> ConstraintFunction:
    """``params[block][indices] == values``."""
    where = np.asarray(indices, dtype=np.int64)
    target = np.asarray(values, dtype=np.float64)
    if where.shape != target.shape:
        raise ValueError(f"got {where.size} indices and {target.size} values")

    def constraint(params: Params) -> jax.Array:
        return params[block][where] - jnp.asarray(target)

    return constraint


def roughness(
    block: str, order: int, coordinate: ArrayLike | None = None
) -> ConstraintFunction:
    """Divided differences of the block's values, of ``order`` 1 or 2.

    Against ``coordinate`` when given (node positions, for instance
    ``log10`` distance), otherwise against the index. As a soft constraint,
    ``sigma`` sets how much roughness the data must pay for.
    """
    if order not in (1, 2):
        raise ValueError(f"order must be 1 or 2, got {order}")
    position: Any = (
        None if coordinate is None else np.asarray(coordinate, dtype=np.float64)
    )

    def constraint(params: Params) -> jax.Array:
        values = params[block]
        x = (
            jnp.arange(values.shape[0], dtype=values.dtype)
            if position is None
            else jnp.asarray(position)
        )
        slope = jnp.diff(values) / jnp.diff(x)
        if order == 1:
            return slope
        return 2.0 * jnp.diff(slope) / (x[2:] - x[:-2])

    return constraint


def dtd(block: str, coordinate: ArrayLike | None = None) -> ConstraintFunction:
    """``DᵀD`` applied to the block's values, ``D`` the first difference
    between neighbouring values.

    Against the index (``coordinate=None``): second differences
    ``-v[i-1] + 2 v[i] - v[i+1]`` at interior values, and first differences
    ``v[0] - v[1]`` and ``v[-1] - v[-2]`` at the two ends. As a soft
    constraint with ``sigma = 1 / alpha`` it adds ``alpha² |DᵀD v|²`` to the
    misfit, the smoothing of ``lininvbox``.

    Against ``coordinate`` (node positions, for instance ``log10`` distance),
    ``D`` divides each difference by the spacing, so the penalty no longer
    depends on how the nodes are spaced. On evenly spaced nodes it is the
    index form divided by the spacing squared.
    """
    position: Any = (
        None if coordinate is None else np.asarray(coordinate, dtype=np.float64)
    )

    def constraint(params: Params) -> jax.Array:
        values = params[block]
        if position is None:
            inner = -values[:-2] + 2.0 * values[1:-1] - values[2:]
            first = values[:1] - values[1:2]
            last = values[-1:] - values[-2:-1]
            return jnp.concatenate([first, inner, last])
        spacing = jnp.diff(jnp.asarray(position))
        slope = jnp.diff(values) / spacing
        flux = slope / spacing
        return jnp.concatenate([-flux[:1], flux[:-1] - flux[1:], flux[-1:]])

    return constraint


def value_at(
    block: str,
    nodes: ArrayLike,
    at: float,
    value: float,
    *,
    log: bool = True,
) -> ConstraintFunction:
    """The block's node values, interpolated to ``at``, equal ``value``.

    Interpolation as :func:`interpolated` does it: linear in ``log10`` of the
    node positions with ``log=True``, linear in them otherwise. As a hard
    constraint it anchors a curve at one point, such as a local-magnitude
    distance correction at 100 km or 17 km
    (:func:`specmod.inversion.anchors.hutton_boore_1987`).
    """
    grid = np.asarray(nodes, dtype=np.float64)
    if not grid[0] <= at <= grid[-1]:
        raise ValueError(f"{at} lies outside the nodes, {grid[0]} to {grid[-1]}")
    axis = np.log10(grid) if log else grid
    where = float(np.log10(at)) if log else float(at)

    def constraint(params: Params) -> jax.Array:
        return jnp.interp(where, jnp.asarray(axis), params[block])[None] - value

    return constraint
