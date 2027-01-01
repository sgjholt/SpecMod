"""Bootstrap error bars: solve again on resampled data, and take the spread.

:func:`bootstrap` draws the observations again with replacement, whole
events at a time by default (``groups="event"``) or row by row
(``groups=None``), solves each draw, and gives each parameter's mean and
standard deviation over the draws. It assumes nothing about the misfit or
the algorithm, so it gives error bars where they have no formula.

Events that must be in every draw, such as those whose magnitude a constraint
fixes, go in ``always``; each is kept once, with its own rows drawn again with
replacement, and the rest are drawn to the same total. A parameter whose label
is missing from a draw (an event not drawn) is left out of that draw's
statistics.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .core import Solution

__all__ = ["Bootstrap", "bootstrap", "multiplicities", "resample"]


def resample(
    table: Any,
    rng: np.random.Generator,
    *,
    groups: str | None = "event",
    always: Iterable[Hashable] = (),
) -> Any:
    """One draw with replacement: whole ``groups`` (a column) at a time, or
    rows with ``groups=None``. Groups in ``always`` are kept once each, their
    rows drawn again with replacement, and the other groups drawn to make up
    the total."""
    import pandas as pd  # noqa: PLC0415

    if groups is None:
        index = rng.integers(0, len(table), len(table))
        return table.iloc[index].reset_index(drop=True)
    labels = list(dict.fromkeys(table[groups]))
    fixed = [g for g in labels if g in set(always)]
    free = [g for g in labels if g not in set(always)]
    drawn = [free[i] for i in rng.integers(0, len(free), len(labels) - len(fixed))]
    by_group = dict(tuple(table.groupby(groups, sort=False)))
    # A group kept in every draw still has its own rows drawn again, so its
    # noise varies between draws like everyone else's.
    parts = [
        by_group[g].iloc[rng.integers(0, len(by_group[g]), len(by_group[g]))]
        for g in fixed
    ] + [by_group[g] for g in drawn]
    return pd.concat(parts, ignore_index=True)


def multiplicities(
    table: Any,
    rng: np.random.Generator,
    *,
    groups: str | None = "event",
    always: Iterable[Hashable] = (),
) -> NDArray[np.int64]:
    """How many times each row is drawn, for the draw :func:`resample` would
    make, as weights on the original rows instead of a new table."""
    n = len(table)
    if groups is None:
        return np.bincount(rng.integers(0, n, n), minlength=n).astype(np.int64)
    labels = np.asarray(table[groups])
    order = list(dict.fromkeys(labels.tolist()))
    keep = set(always)
    fixed = [g for g in order if g in keep]
    free = [g for g in order if g not in keep]
    counts = np.zeros(n, dtype=np.int64)
    picks = (
        rng.integers(0, len(free), len(order) - len(fixed))
        if free
        else np.zeros(0, dtype=np.int64)
    )
    times = np.bincount(picks, minlength=len(free))
    for group, k in zip(free, times, strict=True):
        counts[labels == group] = k
    for group in fixed:
        rows = np.flatnonzero(labels == group)
        counts[rows] = np.bincount(
            rng.integers(0, rows.size, rows.size), minlength=rows.size
        )
    return counts


@dataclass(frozen=True)
class Bootstrap:
    """Each parameter's values over the draws.

    ``values[block][label]`` is the array of that parameter over the draws
    that contained it. :meth:`table` gives ``label``, ``mean``, ``stderr``
    (the standard deviation over draws) and ``draws``.
    """

    values: dict[str, dict[Hashable, NDArray[np.float64]]]
    draws: int
    failed: int

    def table(self, block: str) -> Any:
        import pandas as pd  # noqa: PLC0415

        rows = []
        for label, v in self.values[block].items():
            rows.append(
                {
                    "label": label,
                    "mean": float(np.mean(v)) if v.size else np.nan,
                    "stderr": float(np.std(v, ddof=1)) if v.size > 1 else np.nan,
                    "draws": int(v.size),
                }
            )
        return pd.DataFrame(rows)

    def stderr(self, block: str) -> dict[Hashable, float]:
        t = self.table(block)
        return dict(zip(t["label"], t["stderr"], strict=True))


def bootstrap(
    solve: Callable[[Any], Solution],
    table: Any,
    *,
    draws: int = 200,
    groups: str | None = "event",
    always: Iterable[Hashable] = (),
    seed: int | None = None,
) -> Bootstrap:
    """Solve ``draws`` resampled copies of ``table`` with ``solve``.

    ``solve(table) -> Solution`` builds and solves the problem for one draw,
    so the draw's labels (events, stations) come from its own rows. A draw
    whose solve raises ``ValueError`` or ``KeyError`` (an underdetermined
    draw, or one missing an event a constraint names) is counted in
    ``failed`` and left out.
    """
    rng = np.random.default_rng(seed)
    keep = list(always)
    collected: dict[str, dict[Hashable, list[float]]] = {}
    failed = 0
    for _ in range(draws):
        sample = resample(table, rng, groups=groups, always=keep)
        try:
            solution = solve(sample)
        except (ValueError, KeyError):
            failed += 1
            continue
        for block, labels in solution.labels.items():
            store = collected.setdefault(block, {})
            for label, value in zip(labels, solution.parameters[block], strict=True):
                store.setdefault(label, []).append(float(value))
    values = {
        block: {label: np.asarray(v) for label, v in store.items()}
        for block, store in collected.items()
    }
    return Bootstrap(values=values, draws=draws - failed, failed=failed)
