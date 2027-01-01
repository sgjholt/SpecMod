"""Spectral inversion: terms as functions, the matrix by autodiff.

Needs the ``inversion`` extra (``pip install specmod[inversion]``), which
installs JAX.

- :class:`Problem`, :class:`Term`, :func:`hard`, :func:`soft`: build any
  linear or nonlinear least-squares model from functions.
- :mod:`specmod.inversion.terms`: ready-made terms and constraints.
- :func:`invert_plateau`: spreading and site terms from long-period plateaus.
- :func:`coverage`, :func:`plot_coverage`, :func:`distance_nodes`: what the
  observations reach, before inverting.
- :func:`limit_per_cell` with :class:`RegularGrid`, :class:`VoronoiCells` or
  any layout: at most so many events per cell.
"""

from __future__ import annotations

try:
    import jax  # noqa: F401
except ImportError as error:  # pragma: no cover - depends on the environment
    raise ImportError(
        "specmod.inversion needs JAX. Install it with `pip install specmod[inversion]`."
    ) from error

from .cells import (
    CellLayout,
    CellSelection,
    RegularGrid,
    VoronoiCells,
    limit_per_cell,
)
from .core import (
    Constraint,
    Identifiability,
    Problem,
    Solution,
    Term,
    UnderdeterminedError,
    hard,
    soft,
)
from .explore import Coverage, coverage, distance_nodes, plot_coverage
from .plateau import (
    SMOOTHING_FACTORS,
    LCurve,
    PlateauInversion,
    invert_plateau,
    pick_smoothing,
    plateau_problem,
    scan_smoothing,
)

__all__ = [
    "SMOOTHING_FACTORS",
    "CellLayout",
    "CellSelection",
    "Constraint",
    "Coverage",
    "Identifiability",
    "LCurve",
    "PlateauInversion",
    "Problem",
    "RegularGrid",
    "Solution",
    "Term",
    "UnderdeterminedError",
    "VoronoiCells",
    "coverage",
    "distance_nodes",
    "hard",
    "invert_plateau",
    "limit_per_cell",
    "pick_smoothing",
    "plateau_problem",
    "plot_coverage",
    "scan_smoothing",
    "soft",
]
