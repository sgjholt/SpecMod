"""Spectral inversion: terms as functions, the matrix by autodiff.

Needs the ``inversion`` extra (``pip install specmod[inversion]``), which
installs JAX.

- :class:`Problem`, :class:`Term`, :func:`hard`, :func:`soft`: build any
  linear or nonlinear least-squares model from functions.
- :mod:`specmod.inversion.terms`: ready-made terms and constraints.
- :mod:`specmod.inversion.solvers`: the misfit (least squares, Huber, L1,
  your own) and the algorithm (direct, conjugate gradients, L-BFGS,
  Metropolis sampling, your own), chosen separately in :meth:`Problem.solve`.
- :func:`invert_plateau`: spreading and site terms from long-period plateaus.
- :func:`invert_git`: source, path and site spectra at each frequency.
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

from .bootstrap import Bootstrap, bootstrap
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
from .explore import (
    NODES_PER_DECADE,
    Coverage,
    coverage,
    distance_nodes,
    plot_coverage,
    with_nodes,
)
from .geo import Projection, geodesic_distance_km
from .git import (
    AttenuationFit,
    GeneralisedInversion,
    SourceFit,
    fit_attenuation,
    fit_sources,
    git_problem,
    invert_git,
)
from .plateau import (
    SMOOTHING_SPAN,
    LCurve,
    PlateauInversion,
    bootstrap_plateau,
    invert_plateau,
    node_diagnostics,
    pick_smoothing,
    plateau_problem,
    scan_smoothing,
    smoothing_scale,
)
from .solvers import (
    L1,
    LBFGS,
    ConjugateGradients,
    CustomMisfit,
    Direct,
    Huber,
    LeastSquares,
    Metropolis,
)

__all__ = [
    "L1",
    "LBFGS",
    "NODES_PER_DECADE",
    "SMOOTHING_SPAN",
    "AttenuationFit",
    "Bootstrap",
    "CellLayout",
    "CellSelection",
    "ConjugateGradients",
    "Constraint",
    "Coverage",
    "CustomMisfit",
    "Direct",
    "GeneralisedInversion",
    "Huber",
    "Identifiability",
    "LCurve",
    "LeastSquares",
    "Metropolis",
    "PlateauInversion",
    "Problem",
    "Projection",
    "RegularGrid",
    "Solution",
    "SourceFit",
    "Term",
    "UnderdeterminedError",
    "VoronoiCells",
    "bootstrap",
    "bootstrap_plateau",
    "coverage",
    "distance_nodes",
    "fit_attenuation",
    "fit_sources",
    "geodesic_distance_km",
    "git_problem",
    "hard",
    "invert_git",
    "invert_plateau",
    "limit_per_cell",
    "node_diagnostics",
    "pick_smoothing",
    "plateau_problem",
    "plot_coverage",
    "scan_smoothing",
    "smoothing_scale",
    "soft",
    "with_nodes",
]
