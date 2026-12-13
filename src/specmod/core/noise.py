"""Models for the noise level a signal is judged against.

A recorded noise window can understate the noise underneath a strong signal,
which widens the selected band, particularly at the low end where ``Omega`` is
read. Each model here takes the frequencies, the noise amplitudes and the
signal amplitudes, and returns a factor per frequency by which the noise
amplitudes are multiplied, in both the log-binned and the unbinned noise
spectrum. :data:`NOISE_MODELS` maps names to implementations and
:func:`get_noise_model` resolves one. ``docs/processing.md`` §6 describes the
methods with their equations.

``boost``
    The default, legacy ``ROT_METHOD = 2``. Raises the noise below and above
    the signal's amplitude-weighted mean frequency independently, each until
    the noise amplitude reaches the signal amplitude at some frequency.
``rotate``
    Legacy ``ROT_METHOD = 1``. Rotates the log-log spectrum about its
    low-frequency end.
``none``
    The recorded noise, uncorrected.

The model's assumption propagates into every bandwidth and every ``Omega``.


The boost method
----------------

Splits the spectrum at the signal's amplitude-weighted mean frequency
(:func:`centroid_frequency`). In each half it raises the noise until, at some
frequency, the noise amplitude reaches the signal amplitude, then keeps the
larger of the two raised spectra at every frequency.

**It assumes** the noise beneath the signal has the recorded noise's spectral
shape, scaled by a power of a frequency ramp.


The rotate method
-----------------

In log-log space it rotates the noise spectrum,

.. code-block:: text

    Y'(theta) = X sin(theta) + Y cos(theta) + Y[0] * theta

with ``X = log10(f)`` and ``Y = log10(noise)``; the trailing term pivots the
rotation at the low-frequency end. One angle is found for the low half and one
for the high, and the larger result is kept at every frequency. The touching
angle is bracketed and bisected to a tolerance. The split between halves is
taken from the signal, as in ``boost``.

**It assumes** the recorded noise has the wrong *slope*, where ``boost``
assumes the wrong *level*.

A single rotation raises one end and lowers the other, so the spliced result
is not proved to only raise the noise. Over 4000 randomised spectra (slopes
``f**-3`` to ``f**1``, noise 0.1% to 99% of signal) the smallest factor was
``1 - 2e-15``; the registry-wide test asserts the property.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "NOISE_MODELS",
    "BoostNoise",
    "NoNoiseModel",
    "NoiseModel",
    "RotateNoise",
    "boost_noise",
    "centroid_frequency",
    "get_noise_model",
    "rotate_log_spectrum",
    "rotate_noise",
]


def centroid_frequency(freq: NDArray[np.float64], amp: NDArray[np.float64]) -> float:
    """Amplitude-weighted mean frequency.

    Splits the spectrum into a low and a high half. Taken from the
    **signal**, not the noise.
    """
    return float(np.sum(freq * amp) / np.sum(amp))


def boost_noise(
    freq: NDArray[np.float64],
    noise_amp: NDArray[np.float64],
    signal_amp: NDArray[np.float64],
    *,
    inc: float = 0.05,
    space: tuple[float, float] = (0.001, 1.001),
    max_iter: int = 1000,
) -> NDArray[np.float64]:
    """Multiplicative factor lifting ``noise_amp`` toward ``signal_amp``.

    Returns the *factor*, not the boosted array, because it has to be applied
    to two things — the binned noise and the unbinned noise, the latter by
    interpolation onto the finer axis. Returning the factor keeps the two
    applications from drifting apart.

    Each frequency is mapped onto ``space``, which runs from near zero at the
    low end to just above one at the high end. Dividing by ``sample ** n`` with
    ``sample < 1`` therefore *raises* the low frequencies fastest, and reversing
    the mapping does the same for the high ones. The exponent grows by ``inc``
    until any point in the half being lifted reaches the signal.
    """
    if noise_amp.shape != signal_amp.shape or noise_amp.shape != freq.shape:
        raise ValueError(
            f"freq {freq.shape}, noise {noise_amp.shape} and signal "
            f"{signal_amp.shape} must all match"
        )

    centroid = centroid_frequency(freq, signal_amp)
    low = freq <= centroid
    high = ~low

    sample = np.interp(freq, [freq.min(), freq.max()], space)

    lifted_low = _lift(noise_amp, signal_amp, sample, low, inc=inc, max_iter=max_iter)
    lifted_high = _lift(
        noise_amp, signal_amp, sample[::-1], high, inc=inc, max_iter=max_iter
    )

    return np.asarray(np.maximum(lifted_low, lifted_high) / noise_amp)


def _lift(
    noise_amp: NDArray[np.float64],
    signal_amp: NDArray[np.float64],
    sample: NDArray[np.float64],
    where: NDArray[np.bool_],
    *,
    inc: float,
    max_iter: int,
) -> NDArray[np.float64]:
    """Raise ``noise_amp`` until any point in ``where`` reaches the signal.

    For a bin to touch,

    .. code-block:: text

        noise * sample ** -n  >=  signal
        n  >=  ln(signal / noise) / -ln(sample)

    so the exponent is the minimum of that expression over the bins with
    ``sample < 1``, the ones that dividing by ``sample ** n`` raises. It is
    used exactly, so the result is continuous in the input.

    ``inc`` and ``max_iter`` are accepted and ignored.
    """
    del max_iter, inc

    noise, signal, scale = noise_amp[where], signal_amp[where], sample[where]
    if noise.size == 0:
        return noise_amp

    log_scale = np.log(scale)
    rises = log_scale < 0.0
    if not np.any(rises):
        # Nothing in this half can be raised: dividing by a `sample` above one
        # lowers it.
        return noise_amp

    # A bin that already touches needs a negative exponent, so clamping the
    # minimum at zero means "no lift needed". The clamp, unlike a branch, keeps
    # the result continuous as a bin crosses the signal.
    needed = np.log(signal[rises] / noise[rises]) / -log_scale[rises]
    exponent = max(0.0, float(np.min(needed)))
    return np.asarray(noise_amp / sample**exponent)


#: The largest rotation searched. At a quarter turn the frequency and amplitude
#: axes have swapped.
MAX_ROTATION = np.pi / 2

#: Coarse steps that bracket the touching angle before bisection. Only the
#: bracket depends on this, not the answer.
_BRACKET_STEPS = 128


def rotate_log_spectrum(
    log_freq: NDArray[np.float64], log_amp: NDArray[np.float64], theta: float
) -> NDArray[np.float64]:
    """Rotate a log-log spectrum through ``theta`` radians.

    The trailing ``log_amp[0] * theta`` term is what makes this a rotation
    *about the low-frequency end* rather than about the axis origin: without it
    the whole curve translates as well as tilts, and the correction stops being
    anchored to the one part of the noise record that is least contaminated.
    """
    return np.asarray(
        log_freq * np.sin(theta) + log_amp * np.cos(theta) + log_amp[0] * theta
    )


def _touching_angle(
    log_freq: NDArray[np.float64],
    log_noise: NDArray[np.float64],
    log_signal: NDArray[np.float64],
    where: NDArray[np.bool_],
    *,
    backwards: bool,
    tol: float = 1e-12,
) -> float:
    """Smallest rotation at which any point in ``where`` reaches the signal.

    Bracketed, then bisected. The margin

    .. code-block:: text

        g(t) = max over `where` of [ rotate(t)  -  log_signal ]

    is continuous in ``t`` and negative at ``t = 0`` unless the two already
    touch, so the first ``t`` with ``g(t) >= 0`` is a root of a continuous
    function and moves continuously with the data.

    Returns ``0.0`` when the halves already touch, and when no rotation within
    :data:`MAX_ROTATION` brings them together.
    """
    if not np.any(where):
        return 0.0

    sign = -1.0 if backwards else 1.0
    target = log_signal[where]

    def margin(t: float) -> float:
        rotated = rotate_log_spectrum(log_freq, log_noise, sign * t)[where]
        return float(np.max(rotated - target))

    if margin(0.0) >= 0.0:
        return 0.0

    step = MAX_ROTATION / _BRACKET_STEPS
    lo = 0.0
    for i in range(1, _BRACKET_STEPS + 1):
        hi = i * step
        if margin(hi) >= 0.0:
            break
        lo = hi
    else:
        return 0.0

    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if margin(mid) >= 0.0:
            hi = mid
        else:
            lo = mid
    return sign * hi


def rotate_noise(
    freq: NDArray[np.float64],
    noise_amp: NDArray[np.float64],
    signal_amp: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Multiplicative factor from rotating the noise toward the signal.

    See the module docstring for what this assumes and how it differs from
    :func:`boost_noise`. Returns the factor, for the same reason
    :func:`boost_noise` does.
    """
    if noise_amp.shape != signal_amp.shape or noise_amp.shape != freq.shape:
        raise ValueError(
            f"freq {freq.shape}, noise {noise_amp.shape} and signal "
            f"{signal_amp.shape} must all match"
        )

    log_freq = np.log10(freq)
    log_noise = np.log10(noise_amp)
    log_signal = np.log10(signal_amp)

    centroid = centroid_frequency(freq, signal_amp)
    low = freq <= centroid

    back = _touching_angle(log_freq, log_noise, log_signal, low, backwards=True)
    forward = _touching_angle(log_freq, log_noise, log_signal, ~low, backwards=False)

    lifted = np.maximum(
        10.0 ** rotate_log_spectrum(log_freq, log_noise, back),
        10.0 ** rotate_log_spectrum(log_freq, log_noise, forward),
    )
    return np.asarray(lifted / noise_amp)


@runtime_checkable
class NoiseModel(Protocol):
    """Anything that produces a multiplicative correction to a noise spectrum.

    Implementations are frozen dataclasses carrying their own parameters, so a
    configured model can be stored, compared and recorded in provenance.
    """

    @property
    def name(self) -> str:
        """Short identifier, recorded alongside the result."""
        ...

    def factor(
        self,
        freq: NDArray[np.float64],
        noise_amp: NDArray[np.float64],
        signal_amp: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Multiply the noise by this to get the level to judge against."""
        ...


@dataclass(frozen=True)
class BoostNoise:
    """The default: raise the noise below and above the signal's mean frequency.

    See the module docstring for the assumption this encodes and
    :func:`boost_noise` for the derivation of the exponent.
    """

    space: tuple[float, float] = (0.001, 1.001)

    @property
    def name(self) -> str:
        return "boost"

    def factor(
        self,
        freq: NDArray[np.float64],
        noise_amp: NDArray[np.float64],
        signal_amp: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        return boost_noise(freq, noise_amp, signal_amp, space=self.space)


@dataclass(frozen=True)
class RotateNoise:
    """Tilt the noise toward the signal rather than scaling it.

    Legacy ``ROT_METHOD = 1``. See the module docstring for the assumption
    this encodes.
    """

    @property
    def name(self) -> str:
        return "rotate"

    def factor(
        self,
        freq: NDArray[np.float64],
        noise_amp: NDArray[np.float64],
        signal_amp: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        return rotate_noise(freq, noise_amp, signal_amp)


@dataclass(frozen=True)
class NoNoiseModel:
    """Use the recorded noise as measured.

    For a noise window that is representative, and as the baseline to compare
    the other models against.
    """

    @property
    def name(self) -> str:
        return "none"

    def factor(
        self,
        freq: NDArray[np.float64],
        noise_amp: NDArray[np.float64],
        signal_amp: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        del freq, signal_amp
        return np.ones_like(noise_amp)


#: Registered noise models, by the name configuration refers to them by.
NOISE_MODELS: dict[str, type[BoostNoise] | type[RotateNoise] | type[NoNoiseModel]] = {
    "boost": BoostNoise,
    "rotate": RotateNoise,
    "none": NoNoiseModel,
}


def get_noise_model(name: str) -> NoiseModel:
    """Resolve a registered model by name, with its defaults."""
    try:
        cls = NOISE_MODELS[name]
    except KeyError:
        raise ValueError(
            f"Unknown noise model {name!r}. Available: {sorted(NOISE_MODELS)}."
        ) from None
    return cls()
