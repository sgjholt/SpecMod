"""Fitting a source model to one spectrum, and to a whole event.

:func:`fittable_signal` decides what to fit, :func:`initial_guess` where to
start, :class:`FitSpectrum` fits one station and :class:`FitSpectra` an event.
"""

from __future__ import annotations

import warnings

from .base import (
    REQUIRED_SPECTRUM_ATTRIBUTES,
    SpectraLike,
    Spectrumish,
    plot_columns,
)
from .event import FitSpectra
from .guess import fittable_signal, initial_guess, selected_band
from .spectrum import BOUND_TOLERANCE, FitSpectrum, NearBound

__all__ = [
    "BOUND_TOLERANCE",
    "PLOT_COLUMNS",
    "REQUIRED_SPECTRUM_ATTRIBUTES",
    "FitSpectra",
    "FitSpectrum",
    "NearBound",
    "SpectraLike",
    "Spectrumish",
    "fittable_signal",
    "initial_guess",
    "plot_columns",
    "selected_band",
]


def __getattr__(name: str) -> object:
    """Keep ``PLOT_COLUMNS`` importable, resolved at each access.

    Deprecated; use :func:`plot_columns`. Not ``from .base import ...``, which
    would resolve it once at import.
    """
    if name == "PLOT_COLUMNS":
        warnings.warn(
            "specmod.fitting.PLOT_COLUMNS is deprecated and will be removed "
            "in 0.4.0; call specmod.fitting.plot_columns() instead, which "
            "resolves the current configuration rather than the one that "
            "happened to be in effect at import.",
            DeprecationWarning,
            stacklevel=2,
        )
        return plot_columns()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
