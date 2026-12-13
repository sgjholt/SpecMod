"""Source, attenuation and motion models, and the registry that names them.

The spectrum being fitted is a product of three things, so this package keeps
them separate and composes them:

.. code-block:: text

    log10 A(f) = log10 S(f)  +  log10 D(f)  +  log10 G(f)
                 source         attenuation    motion

The three are chosen independently: a Brune source with frequency-dependent
attenuation, or a Boatwright source with constant ``t*``.

What a source model has to carry
--------------------------------
A spectral shape and **the relation between corner frequency and source
radius**, :attr:`SourceModel.corner_frequency_coefficient`. Madariaga has the
same ``(gamma, n)`` as Brune, so the same fit, but a different radius and
stress drop.
"""

from __future__ import annotations

from .attenuation import (
    ATTENUATION_MODELS,
    AttenuationModel,
    ConstantQ,
    FrequencyDependentQ,
    get_attenuation_model,
)
from .composite import SpectralModel, build_model, from_config
from .motion import motion_scaling
from .source import (
    SOURCE_MODELS,
    BoatwrightSource,
    BruneSource,
    SourceModel,
    get_source_model,
)

__all__ = [
    "ATTENUATION_MODELS",
    "SOURCE_MODELS",
    "AttenuationModel",
    "BoatwrightSource",
    "BruneSource",
    "ConstantQ",
    "FrequencyDependentQ",
    "SourceModel",
    "SpectralModel",
    "build_model",
    "from_config",
    "get_attenuation_model",
    "get_source_model",
    "motion_scaling",
]
