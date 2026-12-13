"""Looking at a spectrum, a pair, or a whole event.

Functions, not methods: each takes a :class:`~specmod.core.SpectrumPair` and
draws it, on the caller's ``Axes`` if given. Nothing here mutates its argument
or calls ``plt.show()``; each returns the axes.

The package splits by what is being drawn: :mod:`~specmod.plotting.pair` draws
one pair, :mod:`~specmod.plotting.grid` arranges many,
:mod:`~specmod.plotting.loss` draws the misfit around a fit, and
:mod:`~specmod.plotting.style` holds the presentation they share, so an axis
decision is made once rather than twice.
"""

from __future__ import annotations

from .grid import plot_set
from .loss import plot_loss, plot_loss_set
from .pair import plot_pair

__all__ = ["plot_loss", "plot_loss_set", "plot_pair", "plot_set"]
