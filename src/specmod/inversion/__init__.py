"""Spectral inversion: terms as functions, the matrix by autodiff.

Needs the ``inversion`` extra (``pip install specmod[inversion]``), which
installs JAX.

- :class:`Problem`, :class:`Term`, :func:`hard`, :func:`soft`: build any
  linear or nonlinear least-squares model from functions.
- :mod:`specmod.inversion.terms`: ready-made terms and constraints.
- :func:`invert_plateau`: spreading and site terms from long-period plateaus.
"""

from __future__ import annotations

try:
    import jax  # noqa: F401
except ImportError as error:  # pragma: no cover - depends on the environment
    raise ImportError(
        "specmod.inversion needs JAX. Install it with `pip install specmod[inversion]`."
    ) from error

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
from .plateau import PlateauInversion, invert_plateau, plateau_problem, scan_smoothing

__all__ = [
    "Constraint",
    "Identifiability",
    "PlateauInversion",
    "Problem",
    "Solution",
    "Term",
    "UnderdeterminedError",
    "hard",
    "invert_plateau",
    "plateau_problem",
    "scan_smoothing",
    "soft",
]
