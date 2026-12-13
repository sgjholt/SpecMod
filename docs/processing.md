# How a spectrum is processed, end to end

Every step from a raw waveform to a moment magnitude: the equation each one
applies and the code that applies it. [§3](#the-parseval-contract) and
[§4](#4-amplitude-convention) set the normalisation and units conventions.

**Notation.** A record is $x_n$, $n = 0 \dots N-1$, sampled at interval
$\Delta t$, so its duration is $T = N \Delta t$ and its Nyquist frequency is
$f_{\mathrm{Nyq}} = 1/(2\Delta t)$. Frequency-domain quantities are written
$X(f)$.

---

## Pipeline at a glance

| # | Stage | Code |
| --- | --- | --- |
| 1 | Instrument correction and detrending | `preprocess` |
| 2 | Window selection and refinement | `preprocess.s_window`, `signal_intensity` |
| 3 | Spectral estimation | `transforms/` |
| 4 | Amplitude convention | `core.Spectrum.to_kind` |
| 5 | Log binning | `core.collection.log_bin` |
| 6 | Noise rescaling and rotation | `core.collection.parseval_scale`, `core.noise.NOISE_MODELS` |
| 7 | Signal-to-noise and bandwidth | `core.collection.find_bandwidth` |
| 8 | Source model fitting | `sources/`, `fitting/` |
| 9 | Moment and magnitude | `magnitude`, `spreading` |

---

## 1. Instrument correction

The caller removes the instrument response; the package does not. The
tutorial sequence is linear detrend, demean, 5% cosine taper, then response
removal to velocity.

`transforms.prepare_record` demeans every record before transforming it,
whatever the caller did. A non-zero mean sits in the DC bin, which every
estimator discards.

## 2. Window selection

The S-window opens at a fixed fraction $r$ of the elapsed P–S time after the
P arrival:

$$t_{\text{start}} = t_P + r\,(t_S - t_P), \qquad r = 0.8 \text{ by default}$$

and runs for a fixed duration (`time_after="absolute_time"`) or a multiple of
the P–S time (`"relative_ps"`).

**Refinement.** The window is then cut to the part that carries energy. With
the cumulative squared amplitude

$$I(t) = \int_0^t x^2(\tau)\,\mathrm{d}\tau \Big/ \int_0^{T} x^2(\tau)\,\mathrm{d}\tau$$

the refined window runs between the times at which $I$ reaches the 1st and
99th percentiles. On the PNR records this gives 1.8–3.7 s windows from a
nominal 20 s.

**The noise window** ends $0.2$ s before the P arrival and is requested at the
same length as the refined signal window. It is truncated wherever the record
does not start early enough, so it can be shorter than the signal window.

Each trace carries two window records: `wstart`/`wend`, what the trace holds,
and `wstart_requested`/`wend_requested`, what the cut asked for. They differ on
every truncated noise trace, and by up to half a sample on signal traces, where
`trim` snaps to sample boundaries. The noise amplitudes are rescaled for the
difference in window length ([§6, Rescaling](#rescaling)), and the selected
band starts no lower than the lowest frequency both windows resolve
([§7, Resolution floor](#resolution-floor)).

<a id="3-spectral-estimation"></a>

## 3. Spectral estimation

Every estimator returns a **one-sided** spectrum under the same contract. With
the shipped defaults the axis is $(0, f_{\mathrm{Nyq}}]$; `drop_dc=False`
keeps DC, and an odd transform length ends half a bin below Nyquist.

### The FFT path

Taper, transform, fold, normalise:

$$A(f_k) = \frac{2\,\Delta t}{\sqrt{\langle w^2\rangle}}\,\bigl|\,\mathrm{DFT}[x_n w_n](k)\,\bigr|$$

The factor of 2 applies at every bin **except** DC and, for an even transform
length, Nyquist, which have no negative-frequency twin. It is computed per
bin.

**Taper correction.** $\sqrt{\langle w^2 \rangle}$ preserves total power,
which suits a transient. Dividing by $\langle w \rangle$ would preserve the
peak of a coherent sinusoid instead; for a Tukey taper with $\alpha = 0.05$
the two differ by about a percent (0.984 against 0.975).

**Normalisation uses $\Delta t$, not the transform length.** The DFT sums over
the $N$ non-zero samples whatever $n_\mathrm{fft}$ is, so zero-padding changes
the frequency sampling and nothing else.

### The Parseval contract

Every estimator satisfies

$$\sum_n x_n^2\,\Delta t \;=\; \int_0^{f_{\mathrm{Nyq}}} \frac{A^2(f)}{2}\,\mathrm{d}f$$

and the test suite checks it for each one. This is what makes multitaper,
Welch and the CWT interchangeable.

### Multitaper

$K$ orthogonal DPSS tapers $v^{(k)}$ of time-bandwidth $NW$ give eigenspectra
$S_k(f)$, combined with adaptive weights (Thomson 1982, eq. 5.1b):

$$d_k(f) = \frac{\sqrt{\lambda_k}\,S(f)}{\lambda_k S(f) + b_k(f)}, \qquad b_k(f) = (1-\lambda_k)\,\sigma^2$$

iterated to convergence. $b_k$ has units of $[x]^2\!\cdot\!s$, the same as the
eigenspectra, so $\sigma^2$ is derived from the spectra and not from
`x.var()`, which is in $[x]^2$.

### Continuous wavelet transform

An L2-normalised Morlet at scale $s$, with the Torrence & Compo
reconstruction factor $C_\delta$, and a cone of influence that discards the
scales a window of this length cannot resolve. The cone's limit is about
$1.4\times$ stricter than $1/T$ (the ratio of median resolution floors over
the 28 PNR windows), so the CWT's usable band opens higher than multitaper's
on the same record.

> **Open issue, `cwt` only.** The post-rotation noise of `cwt` differs by
> 1–2% on 4 of 28 PNR stations between Linux and macOS with identical library
> versions. Its signal amplitudes and frequency axis reproduce exactly. Every
> other estimator reproduces exactly. Tracked in `REFACTOR_PLAN.md` §4.4.4.

## 4. Amplitude convention

Four kinds. Writing $A$ for the folded `FAS` and $T$ for the physical
duration:

| Kind | Definition | From `FAS` | Energy relation |
| --- | --- | --- | --- |
| `FAS` | $2\lvert X(f)\rvert$, folded | — | $E = \int A^2/2 \,\mathrm{d}f$ |
| `MAGNITUDE` | $\lvert X(f)\rvert = \lvert\mathrm{rfft}(x)\rvert\,\Delta t$, unfolded | $\lvert X\rvert = A/2$ | $E = 2\int \lvert X\rvert^2\,\mathrm{d}f$ |
| `PSD` | one-sided power density, $[x]^2/\mathrm{Hz}$ | $P = A^2/(2T)$ | — |
| `ASD` | one-sided amplitude density, $[x]/\sqrt{\mathrm{Hz}}$ | $D = A/\sqrt{2T}$ | — |

The fold factor of 2 holds at every bin except DC and, for an even transform
length, Nyquist ([§3](#3-spectral-estimation)). `Spectrum.to_kind` applies it
per bin.

`core.Spectrum` carries `FAS`. **The pipeline converts to `MAGNITUDE`**,
because $\Omega$ is defined in it: the long-period plateau of the displacement
spectrum is $\lvert X(f\!\to\!0)\rvert = \lvert\int u\,\mathrm{d}t\rvert$ and
$M_0 \propto \Omega$. To read $\Omega$ from `core.Spectrum.amp`, halve it.
Reading a folded plateau as $\Omega$ puts $M_0$ out by two, 0.2 magnitude
units.

Inverting the PSD row:

$$A = \sqrt{\mathrm{PSD}\cdot 2T}$$

:::{warning}
**Not $\sqrt{\mathrm{PSD}\cdot T/2}$.** That gives $\lvert X\rvert$, the
`MAGNITUDE` kind, half of `FAS`. The legacy `psd_to_amp` used it.
:::

## 5. Log binning

Amplitudes are averaged into bins spaced evenly in $\log_{10} f$ between the
record's own $f_{\min}$ and $f_{\max}$.

**Expect fewer bins than requested.** `n_bins` counts bin *edges*, so it gives
at most `n_bins - 1` intervals, and empty bins are dropped. The shipped
`n_bins = 151` gives 104 on a typical PNR window; 101 gives 75.

The average is **geometric**:

$$\bar{A}_i = 10^{\;\langle \log_{10} A \rangle_{\,f \in \text{bin } i}}, \qquad
\bar{f}_i = \sqrt{f_i^{\text{lo}} f_i^{\text{hi}}}$$

Each sample belongs to exactly one bin:

$$i(f) = \left\lfloor \frac{\log_{10} f - \log_{10} f_{\min}}{\Delta \log_{10} f} \right\rfloor$$

## 6. Noise rescaling and rotation

### Rescaling

The noise is put on the signal window's footing:

$$A_{\text{noise}} \leftarrow A_{\text{noise}} \sqrt{N_{\text{signal}} / N_{\text{noise}}}$$

and interpolated onto the signal's frequency axis. `np.interp` does not
extrapolate: below the noise window's lowest frequency it repeats the edge
value. The selected band never opens below the noise window's lowest
frequency ([§7, Resolution floor](#resolution-floor)).

### Raising the noise level

A recorded noise window can understate the noise beneath a strong signal.
`core.noise.NOISE_MODELS` maps names to correction methods, each given
frequencies, noise and signal and returning a multiplicative factor.

| Name | Status | Assumption |
|---|---|---|
| `boost` | default | Noise under the signal follows the recorded shape, scaled by a power of a frequency ramp |
| `none` | available | The recorded window is representative as measured |
| `rotate` | available | Legacy `ROT_METHOD = 1`; the discrepancy is a *tilt* in log–log space rather than a level offset |

The choice propagates into every bandwidth and every $\Omega$. `none` is the
baseline to compare the others against.

**`boost`** lifts the low and high halves independently until each touches the
signal, then keeps the larger of the two at every frequency. Each bin is
mapped onto a scale $s(f)$ running from $\approx 0$ at one end of the band to
$\approx 1$ at the other, and the noise is raised by

$$A'(f) = A(f)\,s(f)^{-\eta}$$

The exponent is the smallest $\eta$ at which any bin in the half reaches the
signal, computed directly:

$$\boxed{\;\eta^\star = \min_{i \,:\, s_i < 1} \frac{\ln(S_i/A_i)}{-\ln s_i}\;}$$

with $\eta^\star = 0$ when some bin already has $A \ge S$, and no lift when no
bin has $s < 1$.

### The rotate method

Legacy `ROT_METHOD = 1`. Writing $X = \log_{10} f$ and $Y = \log_{10} A$, it
tilts the noise spectrum about its low-frequency end:

$$Y'(\theta) = X\sin\theta + Y\cos\theta + Y_0\,\theta$$

The $Y_0\theta$ term anchors the rotation at the low-frequency end. One angle
is found for each half and the larger result kept at every frequency. The
touching angle has no closed form; it is bracketed on a coarse grid and
bisected to $10^{-12}$.

`rotate` assumes the recorded noise has the wrong *slope*; `boost` assumes it
has the wrong *level*. On the 28 PNR windows they disagree on 25, `rotate`
always narrower: `LV.L002..HHE` runs 1.51–38.60 Hz under `boost` and
1.51–13.87 Hz under `rotate`. It takes the low/high split from the signal,
not the noise ([REFACTOR_PLAN §4.5.3](https://github.com/sgjholt/SpecMod/blob/main/docs/REFACTOR_PLAN.md)).

## 7. Signal-to-noise and bandwidth

The ratio is taken bin by bin on the binned spectra, which share bin edges
because the noise was moved onto the signal's axis before binning:

$$R_i = \bar{A}^{\,\text{signal}}_i \big/ \bar{A}^{\,\text{noise}}_i$$

`core.bandwidth.BANDWIDTH_SELECTORS` maps names to the methods that choose the
band, set by `[snr] bandwidth_method`:

`peak` — **the default**
: Walk outward from the bin with the highest ratio until $R_i$ falls below
  $R_{\min}$ in each direction. Legacy `BW_METHOD = 2`.

`widest`
: The widest contiguous run of bins with $R_i \ge R_{\min}$, bridging gaps of
  a single failing bin, subject to `min_width` (default 3).

`fixed`
: The band named in `[snr] fixed_band`, intersected with the frequencies
  present, whatever the ratio. The pair records `band_imposed` in its
  metadata.

On a spectrum with a wide low-frequency passing run beneath a narrow
high-SNR peak, `peak` and `widest` return disjoint bands. The selector is
recorded in the configuration stamp on every output.

An automatic selector returns nothing, not a band plus a flag, when no band
survives. The two limits below can also reject a pair outright.

### Resolution floor

The low edge of the band is clamped to

$$f_{\text{low}} \ge \max\bigl(\min f^{\text{signal}},\; \min f^{\text{noise}}\bigr)$$

excluding the region where the noise is `np.interp`'s repeated edge value. Set
`snr.resolution_floor = false` to turn it off.

### Nyquist ceiling

Approaching Nyquist, signal and noise roll off into the
anti-alias filter together, so $R_i$ can stay above $R_{\min}$ where neither
is informative. The ceiling is

$$f_{\text{high}} \le \tfrac{1}{2} f_s \cdot \phi$$

where $\phi$ is `[snr] max_nyquist_fraction`, unset by default. It is a
fraction because the roll-off moves with the sampling rate. It applies after
the band selector and the resolution floor, to every selector including
`fixed`. On the PNR
event, $\phi = 0.8$ moves 10 of 28 bands and changes the fitted corner
frequency by a median of 16%. The [tutorial](tutorial/specmod-tutorial.ipynb)
compares it with raising $R_{\min}$.

## 8. Source model

Fitted in $\log_{10}$ space over the selected band. The generalised
Boatwright source shape is

$$\log_{10} S(f) = \log_{10}\Omega - \frac{1}{\gamma}\log_{10}\!\left[1 + \left(\frac{f}{f_c}\right)^{\gamma n}\right]$$

with $(\gamma, n) = (1,2)$ for Brune and $(2,2)$ for Boatwright. Attenuation is
a frequency-independent $t^\ast$,

$$\log_{10} D(f) = -\frac{\pi f t^\ast}{\ln 10}$$

(or $f^{1-a}$ in the frequency-dependent variant), and the motion term converts
from displacement:

$$\log_{10} G(f) = \begin{cases} 0 & \text{displacement} \\ \log_{10}(2\pi f) & \text{velocity} \\ 2\log_{10}(2\pi f) & \text{acceleration}\end{cases}$$

The fitted model is their sum:

$$\log_{10} A(f) = \log_{10} S(f) + \log_{10} D(f) + \log_{10} G(f)$$

Free parameters are $\Omega$, $f_c$ and $t^\ast$, minimised with Powell's
method by default.

> **Adding a source model.** Madariaga has the same spectral shape as Brune,
> $(\gamma, n) = (1,2)$; it differs in the constant relating $f_c$ to source
> radius. That scaling belongs to the model as a named property. See
> `REFACTOR_PLAN.md` §4.6.5.

---

## 9. Moment and magnitude

`specmod.magnitude` turns each channel's $\Omega$ into a seismic moment and a
moment magnitude:

$$M_0 = \frac{4\pi\rho\beta^3 R_0}{\Theta F}\cdot\frac{\Omega}{G(R)}
\qquad\text{[N m]}$$

$$M_w = \tfrac{2}{3}\left(\log_{10} M_0 - 9.1\right)$$

$G(R)$ is the geometrical spreading ([`specmod.spreading`](api.md)), which
corrects the observed plateau to the reference distance $R_0$. The magnitude
relation is Hanks and Kanamori (1979).

### The constants

Defaults are the S-wave values of Holt (2019) Ch. 1 §1.4 and Ch. 2 §2.2, all
**at the source**, and all set through `MediumConstants`:

| Symbol | Field | Default | |
|---|---|---|---|
| $\rho$ | `density` | 2700 | kg m⁻³ |
| $\beta$ | `velocity` | 3500 | m s⁻¹, cubed here |
| $\Theta$ | `radiation_pattern` | 0.55 | average SH over the focal sphere |
| $F$ | `free_surface` | 2 | vertically incident SH |
| $R_0$ | `reference_distance_m` | 1000 | metres |

$\Theta = 0.55$ is the SH average and pairs with $F = 2$; 0.63 is the RMS over
total S, a different quantity. No partition factor is applied.

### Two distances

$R_0$ is in **metres**, so that $M_0$ comes out in newton-metres. $G(R)$ takes
its distance in **kilometres**. They are different distances and cancel only
at spreading exponent 1.

### $\Omega$ is linear, `llpsp` is not

The fit reports `llpsp`, $\log_{10}\Omega$. `seismic_moment` takes $\Omega$
itself and raises `ValueError` on a non-positive plateau. $\Omega$ is the
**displacement** plateau in m s, in the `MAGNITUDE` convention
([§4](#4-amplitude-convention)).

### Station values, then an event value

`station_moments` appends `m0` and `mw` per channel. `event_magnitude`
aggregates them. The default follows Holt (2019) §2.2:

- the **sample mean of station magnitudes**, excluding anything beyond
  `outlier_sigma` (default 2.5) standard deviations, in a single pass;
- **no event value below `min_stations`** (default 3): it raises.

`statistic="median"` takes the median instead. The mean is taken in magnitude,
so it is a geometric mean of moments.

### The medium at the source

$\rho$ and $\beta$ are the values at the rupture, and $\beta$ enters cubed. One
`MediumConstants` serves every event when that is good enough. To take them at
each event's depth, read a layered model and pass it with the depth:

```python
from specmod.magnitude import LayeredMedium, MediumConstants, event_magnitude

wus = LayeredMedium.from_model96("WUS.model96")
event = event_magnitude(
    staged,
    medium=wus,
    source_depth_km=11.9,
    constants=MediumConstants(density=2800.0, velocity=3500.0),
)
event.medium  # "WUS at 11.9 km"
```

`from_model96` reads a flat, isotropic model in the `model96` format of
Herrmann's *Computer Programs in Seismology*. A depth on a layer top takes the
layer below. `constants` supplies the radiation pattern, free surface and
reference distance, and is the whole medium for an event whose depth is
missing; `event.medium` then reads `"constant (no source depth)"`.

:::{warning}
**The absolute calibration is unverified.** The fit's shape is checked against
golden references and the constants are sourced, but $M_w$ has not been
confirmed against a published catalogue on the same events. Differences
between stations and between events are sound; the absolute level is
provisional until §4.7 of `REFACTOR_PLAN.md` is closed.
:::

---

## Reproducibility

The pipeline is continuous in its input: perturbing a record by $10^{-15}$
moves the noise by $1.8\times10^{-11}$ and no band edge.

`tests/golden/pipeline_reference.json` records the full pipeline output over
28 real windows and 5 estimators, and `tests/test_golden_reference.py` checks
every change against it. Regenerate with `python tools/make_golden.py`, and
say in the commit message what moved and why.
