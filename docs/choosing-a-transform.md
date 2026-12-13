# Choosing a transform, and what it does to your data

What each spectral estimator does to a record, with measured numbers, and
which to use.

| If you care most about | Use |
|---|---|
| The long-period level `Omega`, and your arrival may sit near a window edge | `FFTEstimator` + a smoother |
| A stable spectrum with low variance, arrival near window centre | `MultitaperEstimator` |
| Reproducing `mtspec`-era or published SpecMod results | `PrietoMultitaperEstimator` — same lineage as `mtspec` |
| Confidence intervals, or testing for instrumental tones | `PrietoMultitaperEstimator` |
| A stationary record — noise windows, ambient measurements | `MultitaperEstimator` or `WelchEstimator` |
| Resolving a peak, tone or resonance without smoothing it down | `QuadraticMultitaperEstimator` |
| A record that is clearly non-stationary, or seeing *where* energy sits in time | `CWTEstimator` |

---

## Stationarity

Multitaper, Welch and the windowed FFT assume the record's statistics do not
change across the window. A seismic arrival does not satisfy this: its energy
occupies part of the window. The tapers do not weight the window evenly (DPSS
taper 0 is a bell centred mid-window), so where the arrival sits changes the
estimate.

### Energy against arrival position

An identical burst (same samples, energy and width) moved through a
2000-sample window. Values are estimated energy divided by true energy, so 1.0
is correct. *Adaptive* and *flat* are the two ways of weighting the tapers
([below](#adaptive-weighting-is-the-default)).

<!-- measured: position_table -->
| Position in window | multitaper, adaptive | multitaper, flat | FFT, 5% Tukey |
|---|---|---|---|
| 6% | 0.673 | 0.690 | 1.00 |
| 10% | 0.956 | 0.973 | 1.03 |
| 25% | 1.079 | 1.075 | 1.03 |
| 50% | 1.151 | 1.145 | 1.03 |
| 75% | 1.070 | 1.066 | 1.03 |
| 90% | 0.898 | 0.916 | 1.03 |
| stationary noise | 1.01 | 1.01 | 0.99 |
<!-- /measured -->

The effect is **the taper envelope**: an arch of roughly ±15% over the central
band, falling off hard at the extreme edges. It is the same under either
weighting, and is present in `mtspec` results, which used the same DPSS
tapers. A 5% Tukey window is nearly flat across the record, so the FFT barely
depends on position.

With `normalize_to_variance=True` ([Normalising to the
variance](#normalising-to-the-variance)), the estimate agrees with Prieto's
`multitaper` package ([`PrietoMultitaperEstimator`](#prietomultitaperestimator))
to within **0.3%** across the band, under either weighting, for
stationary noise and for bursts at 10%, 50% and 90%.

> **Implementing Thomson weighting.** Thomson (1982) eq. 5.1b, written out in
> [How a spectrum is processed](processing.md#multitaper), regularises each
> weight with `(1 − λₖ)·σ²`, and `σ²` must be in the units of the spectrum
> being weighted, not the record's time-domain variance. A Parseval check on white noise does
> not detect the error; test with an off-centre transient.

### Adaptive weighting is the default

Adaptive weighting (Thomson 1982) weights each taper's estimate per frequency
by how much leakage it carries; flat weighting averages the tapers equally and
does not suppress leakage. A 2 Hz sinusoid 10⁶ times stronger than the
background noise, with the recovered noise floor measured between 20 and
49 Hz:

<!-- measured: leakage_table -->
| Weighting | recovered floor / true |
|---|---|
| flat | **287x** |
| adaptive | 1.1x |
<!-- /measured -->

A raised floor flattens the high-frequency tail, which biases the attenuation
`t*` and the corner frequency `f_c` ([source model](processing.md#8-source-model)).

Adaptive weighting downweights the higher-order tapers where leakage would
dominate, so it has fewer effective degrees of freedom and a noisier estimate
where the signal is strong. Turn it off for a record with little dynamic range.

### The dependence is on position

Holding the burst's Fourier amplitude `|X(f)|` fixed and changing only its
phase. *Envelope centroid* is where the energy sits in the window; *Estimate*
is estimated over true energy:

<!-- measured: phase_table -->
| Change | max change in `\|X\|` | Envelope centroid | Estimate |
|---|---|---|---|
| (unchanged reference) | -- | 11.2% | 1.053 |
| Linear ramp (= a time shift) | < 1e-12 | 51.2% | 1.159 |
| Constant 90 deg rotation | < 1e-12 | 11.2% | 1.053 |
| Random phase | < 1e-12 | 52.0% | 1.007 |
<!-- /measured -->

Only the **linear** component of phase, the group delay, matters: it sets
where the envelope sits. A constant rotation changes every sample and leaves
the estimate unchanged. A symmetric envelope is biased identically at 10% and
90%.

The taper weights by absolute position, `Y_k(f) = Σ xₙ vₖ[n] e^{-2πifn·dt}`, so
a signal where `vₖ` is small contributes little. The true spectrum is
shift-invariant; the estimate is not, because tapering does not commute with
shifting: `v(t)·x(t−τ) ≠ [v·x](t−τ)`. Centring the energy removes the
dependence:

<!-- measured: centring_table -->
| Burst start | `center=False` | `center=True` |
|---|---|---|
| 2% | 0.374 | 1.166 |
| 10% | 1.034 | 1.166 |
| 30% | 1.155 | 1.166 |
| 50% | 1.164 | 1.166 |
| 70% | 1.129 | 1.166 |
| 78% | 1.060 | 1.166 |
<!-- /measured -->

`MultitaperEstimator(center=True)` circularly shifts the record so its energy
centroid sits mid-window. `|FFT|` is invariant under a circular shift.

A compact centred transient still reads about 1.16× high under flat weighting.
That bias is the same at every position, so it cancels in ratios
(signal-to-noise, spectral ratios, amplitudes between stations).

`center` is off by default, because a circular shift wraps the end of the
record onto its start. It raises when the window edges are not quiet, as set
by `center_edge_tolerance`. For an S-window
whose coda runs to the end, taper first, widen the window, or use
`FFTEstimator`.

---

## Where arrivals actually land

Measured on the 28 S-windows of the PNR tutorial event (the Mw 2.9 Preston New
Road earthquake of 2019; see the [tutorial](tutorial/specmod-tutorial.ipynb)),
cut as the Magna paper cuts them: the window opens at 80% of the Pg–Sg time,
then is refined to the 1st and 99th percentiles of the cumulative
squared-amplitude integral ([window selection](processing.md#2-window-selection)).

Position of the 50%-energy point through the refined window:

| | value |
|---|---|
| median | 40.8% |
| range | 3.1% – 72.0% |
| below 20% | **25% of windows** |

**It is strongly distance-dependent:**

| Epicentral distance | Position |
|---|---|
| < 6 km | 3% – 36% |
| > 10 km | 32% – 72% |

The window opens at a fixed fraction of Pg–Sg. At short distance Pg–Sg is
~1 s, so the window opens on the S arrival and the energy is front-loaded; at
larger distance the arrival lands nearer the middle. Near-source stations are
the ones affected. Per-trace table:
[`notes/window-position.md`](notes/window-position.md).

---

## Normalising to the variance

`mtspec` and Prieto's `multitaper` both rescale the finished spectrum so it
integrates to the record's variance. From `multitaper/mtspec.py`:

```python
sscal = np.sum(spec) * df
sscal = xvar / sscal
spec  = sscal * spec
```

This removes the dependence of total energy on where the arrival sits in the
window: Prieto's package
recovers 1.000 at every position under all three of its weighting schemes.
SpecMod offers it as `MultitaperEstimator(normalize_to_variance=True)`.

### Variance normalisation fixes energy, not shape

`Omega`, the long-period displacement plateau
([amplitude convention](processing.md#4-amplitude-convention)), is read from the
low-frequency level, not from total energy, and fixing the integral does not
fix the plateau. A real S-arrival slid through an
otherwise empty 2000-sample window, across the full range of positions it can
occupy; the figure is the spread of the recovered 1–4 Hz level relative to its
mid-window value:

<!-- measured: plateau_table -->
| Method | Plateau spread |
|---|---|
| FFT, light taper | 7% |
| Prieto, constant weights | 8% |
| Prieto, adaptive | 8% |
| ours, flat, no renormalisation | 15% |
| ours, adaptive, no renormalisation | 15% |
| ours, adaptive, renormalised | 10% |
| ours, adaptive, `center=True` | 0% |
<!-- /measured -->

*Ours* is SpecMod's `MultitaperEstimator`. Renormalisation reduces the spread
from 15% to 10%; centring (`center=True`,
[above](#the-dependence-is-on-position)) removes it. A
10% plateau error is about 0.04 in `log10(Omega)`, **0.03 magnitude units**,
and is systematic: it does not average away across stations at similar
distance.

### Variance normalisation disables the energy check

`Spectrum.energy()` normally recovers `sum(x**2) * dt`. With
`normalize_to_variance=True` it does so by construction, so it no longer shows
a mis-cut window or a mis-removed response. Off by default.

It is a single scalar multiply, constant across frequency, so it changes no
ratio within a spectrum.

### When to turn variance normalisation on

To reproduce `mtspec`-era or published SpecMod results.
`studies/magna_2020_paper.toml` sets it.

---

## The estimators

### `FFTEstimator`

Taper, transform, fold to one side, normalise
([the FFT path](processing.md#the-fft-path)). The fastest, and the least
dependent on where the arrival sits ([table](#energy-against-arrival-position)).
The highest variance: a periodogram bin is chi-square with 2 degrees of
freedom, so roughly 100% scatter bin to bin. Pair it with a
[smoother](#smoothing).

Two taper corrections, and they are not interchangeable:

- `taper_correction="energy"` (default) divides by `sqrt(mean(w**2))`,
  preserving total power. Parseval holds exactly.
- `taper_correction="amplitude"` divides by `mean(w)`, preserving the peak of a
  coherent sinusoid so it reads `A0 * T`. Right for a monochromatic line.

For a 5% Tukey taper they differ by well under a percent, but the difference is
real for heavier tapers.

### `MultitaperEstimator`

Averages `K` estimates, each from one DPSS taper: a large variance reduction,
at a cost in frequency resolution (`2*NW/T`, for time-bandwidth `NW`), and
with the [dependence on arrival position](#stationarity) above.

`n_tapers` must not exceed `2*NW - 1`, beyond which the tapers are poorly
concentrated; exceeding it raises.

Against Prieto's package, both with `normalize_to_variance=True`, compared bin
by bin over 0.5–45 Hz. Median ratio, ours over theirs:

<!-- measured: prieto_agreement -->
| Record | adaptive | flat |
|---|---|---|
| stationary noise | 1.0000 | 1.0000 |
| burst at 10% | 1.0000 | 1.0000 |
| burst at 50% | 1.0000 | 1.0000 |
| burst at 90% | 0.9999 | 0.9999 |
<!-- /measured -->

Worst-case deviation anywhere in the band is 0.3%.

### `PrietoMultitaperEstimator`

Prieto's `multitaper` package, the direct successor to the Fortran library
`mtspec` wrapped. Optional: `pip install specmod[multitaper]`.

It offers three things the native estimator does not:

- **The closest proxy for `mtspec` behaviour**, from the same author.
- **Jackknife confidence intervals** — `confidence_interval()` returns the two
  bounds as spectra. Log-symmetric about the estimate, roughly 2.5x either way
  at `nw=3, kspec=5`.
- **Thomson's F-test for periodic components** — `f_test()`. Finds instrumental
  or cultural tones that would otherwise be read as source structure.

Its **quadratic** multitaper (`qiinv`) raises for every weighting under
current numpy and is not exposed here; `QuadraticMultitaperEstimator` below
provides it. Working surface:

| Method | adaptive | constant | eigenvalue |
|---|---|---|---|
| spectrum | works | works | works |
| F-test | works | works | works |
| jackknife | works | **fails** | works |
| quadratic | **fails** | **fails** | **fails** |

Its variance normalisation **cannot be disabled**, so `Spectrum.energy()` on its
output is right by construction. `confidence_interval()` raises for
`weighting="constant"` because of an upstream shape bug in
`multitaper.utils.jackspec`; `adaptive` and `eigenvalue` are unaffected.

### `QuadraticMultitaperEstimator`

Multitaper with the curvature bias removed, after Prieto *et al.* (2007).

Averaging `K` tapers smooths the spectrum across `[f - W, f + W]`, where
`W = NW/T` is the half-bandwidth, which pulls peaks down and fills troughs in
proportion to the spectrum's second derivative. The quadratic inverse method estimates the second derivative and
subtracts that bias.

<!-- measured: quadratic_table -->
| Measurement | multitaper | quadratic |
|---|---|---|
| single line, peak / true | 0.87 | **1.02** |
| two lines 0.70 Hz apart, peak/trough | 8.9 | **12.2** |
| white noise, level ratio to multitaper | 1.00 | 1.01 |
| Brune tail 25-49 Hz, ratio to multitaper | 1.00 | 1.07 |
| Brune corner, fitted f_c (true 4.0 Hz) | 3.91 | 4.09 |
<!-- /measured -->

A pure sine's Fourier amplitude is `A·T/2`; the ordinary estimate recovers 87%
of it and this 102%. White noise, with no curvature, is unchanged.

Over 40 realisations of a Brune spectrum with a true 4 Hz corner frequency:

| Estimator | median `f_c` | bias | IQR |
|---|---|---|---|
| FFT, light taper | 3.980 | **−0.020** | **0.055** |
| multitaper | 3.913 | −0.087 | 0.133 |
| quadratic | 4.077 | +0.077 | 0.139 |

Multitaper and quadratic multitaper have opposite-signed bias of similar size
and the same scatter. **A lightly-tapered FFT recovers a corner frequency better than
either**, and about 100× faster. Use the quadratic estimator for a peak or a
line: an instrumental tone, a site resonance, a spectral hole.

> **Calling `qiinv` directly**, including through Prieto's package: it never
> divides by `Σw²`, the sum of the squared adaptive taper weights, so raw
> Thomson weights scale the result down by `Σw²/K` wherever adaptive weighting
> reduces a weight (0.80 at 10–25 Hz and 0.57 at 25–49 Hz on a Brune
> spectrum). SpecMod renormalises so `Σw² = K` before the fit.

It solves a least-squares problem per frequency bin, roughly two orders of
magnitude slower than the ordinary estimator.

The numerical core is vendored in `specmod/_vendor/qiinv.py` under Prieto's MIT
licence, with fixes for numpy ≥ 2 and a vectorised Goertzel recursion in place
of numba. It is checked against the patched upstream to 1e-9 and does **not**
need `specmod[multitaper]`.

### `CWTEstimator`

A continuous wavelet transform on an L2-normalised Morlet, time-averaged to an
ordinary `Spectrum`. **It is the only estimator here that does not assume
stationarity.**

<!-- measured: cwt_table -->
| Record | FFT | multitaper | CWT |
|---|---|---|---|
| white noise | 0.998 | 0.995 | 0.995 |
| 5 Hz sinusoid | 0.999 | 0.996 | 1.061 |
| off-centre burst | 1.032 | 1.118 | 0.998 |
<!-- /measured -->

Values are estimated over true energy. Multitaper reads the off-centre burst
12% high; the CWT recovers it to 0.2%.
The CWT smears a line over its scale bandwidth, so it reads the sinusoid 6%
high.

Two outputs from one transform:

```python
scalogram = CWTEstimator().scalogram(trace, dt)   # full time-frequency surface
spectrum  = scalogram.time_average()              # ordinary Spectrum, fits as usual
qc        = scalogram.qc()                        # the checks below
```

`Scalogram.power` is `|W(a,b)|²` in the L2-Morlet convention, in
`[signal]²·time`, not an amplitude spectrum. `time_average()` converts it.

**The cone of influence limits the band.** Near the window edges the wavelet
overlaps the record's ends, so long periods are resolved only in the middle of
the window. `time_average()` drops frequencies with no sample clear of the
edges rather than emitting zero, so a masked spectrum is shorter than an
unmasked one.

`scalogram.qc()` returns: lowest resolved frequency, median cone-of-influence
coverage,
temporal energy concentration (a Gini coefficient, which separates a glitch
from an arrival), and the first-half/second-half spectral ratio. They are
recorded, never used to drop a trace.

`C_δ` is computed against the actual scale grid, not taken from Torrence &
Compo's table: the tabulated 0.776 for ω₀=6 is the continuum limit and leaves
recovered energy about 7% low.

### `WelchEstimator`

Segment-averaged: trades frequency resolution for variance. For **noise**
windows. Not for signal windows, where most segments of a transient contain no
signal.

---

## Zero-padding

Zero-padding (`n_fft` longer than the record) samples the spectrum on a finer
frequency grid. It does not reduce *leakage*, energy from a strong frequency
spreading into others through the taper's sidelobes. It does reduce
*scalloping*, the amplitude lost when a spectral line falls between two
frequency bins. The table gives the sidelobe level for two tapers, and the
recovered peak of a line placed worst-case between bins:

<!-- measured: padding_table -->
| Zero-padding | sidelobes, boxcar | sidelobes, Tukey | worst peak / true |
|---|---|---|---|
| none | 7e-04 | 7e-07 | 0.638 |
| 2x | 8e-04 | 7e-07 | 0.900 |
| 8x | 7e-04 | 6e-07 | 0.995 |
<!-- /measured -->

**Leakage is set by the taper.** Padding leaves the sidelobe floor where it
was; a 5% Tukey in place of a boxcar lowers it by three orders of magnitude.

**Scalloping is reduced by padding.** A pure line worst-case between two bins
reads **36% low** unpadded; two-fold padding recovers most of it, eight-fold
nearly all.

Scalloping matters only for features narrower than a bin. On a smooth
Brune-like source spectrum padding changes the level by a factor of 1.0000 at 2× and 8×, so it
does not affect `Omega`, `f_c` or `t*`. `n_fft` defaults to `None`; set it to
measure a narrow feature. Normalisation uses the record duration, so padding
moves no level.

### A note on record length

On the 28 PNR tutorial S-windows, lengths run 181–737 samples, **17 of them odd**, and
several are prime (677, 479, 271, 181).

- Odd lengths have **no Nyquist bin**: the top bin sits half a bin below
  `fs/2` and is folded like any other (`Spectrum._fold_factor`).
- A prime length makes the FFT slower, 1.77× across those windows, 0.2 ms per
  event.

---

## Smoothing

No smoother preserves energy, so `Spectrum.energy()` on a smoothed spectrum is
not meaningful. Every smoother records what it
did under `meta["smoothing"]`; `specmod.smoothing.is_smoothed()` checks it.

**`LogBinner`** averages into log-spaced bins
([log binning](processing.md#5-log-binning)). Default edges run from `1/T`,
for record duration `T`, to Nyquist. The default statistic is `geometric`, the mean of `log10(amp)`.

Empty bins are dropped by default, so **two records of different duration
produce different-length axes.** For an element-wise signal-to-noise ratio, pin
the edges:

```python
binner = LogBinner(f_min=0.5, f_max=40.0, n_bins=60, drop_empty=False)
```

Explicit edges are used exactly, never clamped to each spectrum's range.

**`KonnoOhmachi`** smooths with a constant-width window in log-frequency and
keeps the frequency axis. Bandwidth `b` is inverse: smaller smooths harder; 40
is conventional.

**`LogWindow`** is a fixed width in octaves with a chosen shape: `boxcar`,
`bartlett` (triangular), `hann`, `hamming`, `blackman` or `gaussian`. It slides
a window rather than building a full weight matrix, so it is faster than
Konno–Ohmachi.

On an exact `f**-2` power law the median residual (in dex, units of
`log10` amplitude) runs from `1.3e-8` (`blackman`) to `3.4e-4` (`boxcar`). Choose the width first and the shape
second.

`LogWindow(statistic="median")` takes the median of the samples in the window
and ignores the shape. It suppresses spikes (a power-line tone, a dropout, a telemetry
glitch): with a single 60× spike in the power law, the worst residual is
`1.7e-2` dex for the median against `3.8e-2` for the geometric mean and
`3.6e-1` for the arithmetic one. It also removes a genuine narrow peak.

A Fourier grid is uniform in Hz, so a window symmetric in log frequency holds
more samples above its centre than below, and a per-sample mean tilts. By
default each sample is weighted by its share of the log axis: on an `f**-2`
power law the median residual for `hann` is `3.2e-8` dex weighted and `1.5e-3`
dex per-sample. `log_measure=False` gives the per-sample behaviour, as
Konno–Ohmachi does.

**`SavitzkyGolay`** fits a sliding polynomial to `log10(amp)` against
`log10(f)` on a uniform log-frequency grid, so it flattens a peak far less than
an average. It rings near the corner and the Nyquist roll-off.

### What the choice changes

**`[fitting] fit_bins` is `false` by default, so the fit reads the unsmoothed
spectrum.** The smoother then affects `Omega` only through the signal-to-noise
ratio, and so through the band chosen for the fit
([band selection](processing.md#7-signal-to-noise-and-bandwidth)).

Measured on the 28 PNR tutorial windows. *Banded* counts windows with a band;
*Band low* and *Band* are the median low edge and width; *Δ plateau* is the
median change in the fitted plateau against `log_bins`; *Scatter* is the
median spread of the smoothed amplitudes about a smooth fit, which matters
when `fit_bins` is on or when the smoothed arrays are plotted. dex is `log10`
units. The shipped default is `konno_ohmachi`.

<!-- measured: smoothing_table -->
| Method | Banded | Band low (Hz) | Band (decades) | Δ plateau (dex) | Scatter (dex) |
|---|---|---|---|---|---|
| `log_bins` | 28/28 | 0.94 | 1.55 | +0.000 | 0.317 |
| `konno_ohmachi`, b=40 | 28/28 | 0.93 | 1.68 | +0.067 | 0.093 |
| `log_window`, hann | 28/28 | 0.93 | 1.66 | +0.067 | 0.111 |
| `log_window`, bartlett | 28/28 | 0.93 | 1.66 | +0.067 | 0.102 |
| `log_window`, boxcar | 28/28 | 0.93 | 1.68 | +0.067 | 0.086 |
| `log_window`, gaussian | 28/28 | 0.93 | 1.65 | +0.067 | 0.147 |
| `log_window`, median | 28/28 | 0.93 | 1.69 | +0.067 | 0.091 |
| `savitzky_golay` | 28/28 | 0.93 | 1.67 | +0.067 | 0.063 |
| `none` | 28/28 | 0.94 | 1.51 | +0.000 | 0.318 |
<!-- /measured -->

- **`log_bins` barely smooths.** 151 log bins over a few hundred Fourier
  samples put about one sample in most bins, so it leaves the same scatter as
  `none`.
- **Every other smoother widens the band** by about a tenth of a decade, as
  more of the high-frequency tail passes the signal-to-noise threshold.
- **The plateau moves by 0.067 dex (0.045 in magnitude) under each of them**,
  because the low band edge moves from 0.94 to 0.93 Hz.

Cost on one machine, best of three over the 28 windows: `none` 63 ms,
`savitzky_golay` 140 ms, `log_bins` 143 ms, `log_window` 313 ms,
`log_window` with `statistic="median"` 688 ms, `konno_ohmachi` 830 ms.

---

## Reproducing the published Magna configuration

```toml
[transform]
estimator = "multitaper"
time_bandwidth = 3.0
n_tapers = 5
adaptive = true                 # mtspec's default; the manuscript does not say
normalize_to_variance = true    # mtspec's convention
```

These are the `[transform]` settings of `studies/magna_2020_paper.toml`.
`adaptive = true` is unverified: see `docs/REFACTOR_PLAN.md` §5.2.5.

```{toctree}
:hidden:

notes/window-position
```
