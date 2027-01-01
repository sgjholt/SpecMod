"""Reference curves to anchor an inverted distance correction.

A local-magnitude inversion, log10 A = log10 A0(R) + ML - S, determines
log10 A0 only up to a constant traded with every ML. Fixing the curve at one
distance sets that constant; :func:`specmod.inversion.terms.value_at` is the
constraint, and the functions here give the value to fix it to.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["hutton_boore_1987"]


def hutton_boore_1987(distance_km: ArrayLike) -> NDArray[np.float64]:
    """-log10 A0 of Hutton and Boore (1987), for Wood-Anderson amplitudes in mm.

    ``1.11 log10(r / 100) + 0.00189 (r - 100) + 3.0`` at hypocentral distance
    ``r`` in km: 3.0 at 100 km, the definition of ML, and 1.99 at 17 km, the
    distance they suggest anchoring at where attenuation differs from
    southern California.
    """
    r = np.asarray(distance_km, dtype=np.float64)
    out: NDArray[np.float64] = 1.11 * np.log10(r / 100.0) + 0.00189 * (r - 100.0) + 3.0
    return out
