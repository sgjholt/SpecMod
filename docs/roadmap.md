# Roadmap

What has shipped, in which version, what is being worked on, and what 1.0 will
mean. No dates: the order is by dependency.
[`REFACTOR_PLAN.md`](https://github.com/sgjholt/SpecMod/blob/main/docs/REFACTOR_PLAN.md)
holds the measurements and open questions.

## Where it is now

SpecMod is [on PyPI](https://pypi.org/p/specmod), with a Zenodo DOI and a
[documentation version](https://specmod.readthedocs.io/en/stable/) per release.
Install it with `pip install specmod`; `v0.2.0` was the first release of the
rebuilt package.

*This page was built from version* **{{ release }}**.

Alpha, pre-1.0: names and signatures move between `0.x` releases without a
deprecation cycle. Pin an exact version for anything you intend to publish.
See [Releasing the software](releasing.md).

## Shipped in v0.2.0

`0.1.1`, the code that produced the published Magna results, is preserved on
the frozen [`master`](https://github.com/sgjholt/SpecMod/tree/master) branch.
It was never tagged or published to PyPI. Cite its tip,
[`453c77c`](https://github.com/sgjholt/SpecMod/commit/453c77c), as v0.1.1.

### An installable package

A `pyproject.toml`, `src/` layout, snake_case modules, linting, type checking
and a test suite on CI.

### Configuration without globals

Settings live in a `config/` package with semantic sections and layered
overrides. Every output records the configuration that produced it.

### Publishing: docs, PyPI, DOI

This site, built from the repository on every merge; automated changelog and
version derivation from tags; PyPI upload through Trusted Publishing; a Zenodo
DOI per release. A fresh clone needs the one-time repository settings in
[Releasing the software](releasing.md).

### The transform layer

One `SpectralEstimator` protocol with interchangeable implementations —
`FFTEstimator`, `WelchEstimator`, `MultitaperEstimator` and Prieto's — plus
Konno–Ohmachi smoothing and log-binning as separate, composable steps.
Multitaper is implemented natively on SciPy's DPSS tapers, and Prieto's
`multitaper` package is the optional `[multitaper]` extra. `mtspec` is not
supported; asking for it by name raises and names the two alternatives.
[Choosing a transform](choosing-a-transform.md) measures each estimator.

### Wavelets

A continuous wavelet transform alongside the Fourier estimators:
`CWTEstimator`, a `Scalogram` that tracks its cone of influence, quality
checks over it, and time-averaging back to a spectrum with ground-motion units
preserved.

### Typed, portable persistence

HDF5 for arrays and Parquet for tables. Nothing in the package writes a
pickle.

### A stable import surface

`specmod.api`: a path-free, deterministic, non-mutating import surface with
typed errors, for downstream packages.

## Shipped in v0.2.2

### The tutorial, executed

The tutorial is published as part of this site and **re-executed on every
build**. A notebook that raises fails the build.

## Shipped in v0.3.0

### The decomposition, finished

`io.py` and `plotting.py` are packages, alongside the spectral core, the
fitting layer and the pick readers; the type-checking backlog is empty.

**`specmod.preprocess` no longer modifies the stream it is given.** Every
function returns a new one, and ten were renamed (`cut_s` is `s_window`,
`set_picks` is `with_picks`). [Upgrading](upgrading.md#from-02-to-03) has the
table.

### The documentation 1.0 asked for

The amplitude convention, the Parseval contract, and the moment and magnitude
equations with their constants, in [How a spectrum is processed](processing.md).
[Upgrading](upgrading.md) covers moving code off `master`.

## Shipped in v0.4.0

### Smoothing became a choice, and the choice is applied

`[smoothing] method` is applied; before, every spectrum was log-binned. Three
methods are new:

- **`log_window`** — constant relative bandwidth over a window you name:
  boxcar, Bartlett, Hann, Hamming, Blackman or Gaussian, a fraction of an
  octave wide everywhere. Konno–Ohmachi is this family with its own window.
  `statistic="median"` discards a spike rather than averaging it in, and
  discards a genuine narrow peak with it.
- **`savitzky_golay`** — a local polynomial fit in log–log, which keeps peak
  amplitude and width.
- **`none`** — no smoothing.

Log-binning replaces the frequency axis; the others preserve it. `log_window`
weights each sample by its share of the log axis by default
([Choosing a transform](choosing-a-transform.md#smoothing)).

## Shipped in v0.5.0

### The station selection means what the config says

- Waveforms are requested by name, from the inventory the station query
  returned, so `max_radius_km` applies to them.
- The radius is cut against the WGS84 epicentral distance, in kilometres.
- `channel_priorities` and `location_priorities` rank co-sited instruments;
  the first match wins per station.

## Shipped in v0.6.0

### The default is FFT with Konno-Ohmachi smoothing

The default estimator and smoother were multitaper and log-binning. Measured
on the 28 windows of the PNR tutorial event, each fitted independently on
velocity, against that pair:

| | Median ΔMw | Per-station ΔMw | `fc` ratio, median (range) |
|---|---|---|---|
| `fft` + `log_bins` | −0.079 | −0.71 to +0.23 | 0.91 (0.18 to 3.9) |
| `fft` + `konno_ohmachi` | −0.068 | −0.25 to +0.19 | 0.82 (0.17 to 3.5) |

The two FFT rows fit identical amplitudes and differ only in the frequency
band fitted, which Konno–Ohmachi makes wider. **Every result moves** unless a configuration pinned
both settings; [Upgrading](upgrading.md#from-05-to-06) has what to pin.

### A configuration can be held across an ambient read

`config.using()` pins one configuration for everything inside the block. The
golden references carry their own settings in `tests/golden/reference.toml`.

## Shipped in v0.7.0

### Names on disk carry no colons

Event directories and their files are named in ISO 8601 basic format,
`20190826T073047.000000Z`, from `specmod.datasets.path_name`.
`specmod migrate-names` renames data written earlier; until 1.0, unmigrated
data is still found, with a warning.
[Upgrading](upgrading.md#from-06-to-07) has the steps.

## Shipped in v0.8.0

### A fit says how well it was constrained

`specmod.plotting.plot_loss` draws the misfit around one station's fit, along
each parameter and over each pair; `plot_loss_set` draws one pair for every
station on a shared scale. By default the other parameters are held at their
fitted values; `profile=True` refits them at every point.

A fit whose parameter finishes against a bound fails `pass_fitting` and does
not vote in the event value. `fit_spectra` logs a warning for each, with the
`set_bounds` call that opens the search space, and `near_bounds()` returns the
list.

## In progress — not yet released

Merged on `main`, and it will name its version when a release goes out.

### Spectrum selection and windows read the configuration

- `[snr] assert_bandwidths` is applied: a signal-noise pair is rejected unless
  its signal-to-noise ratio reaches `[snr] tolerance` in every band of
  `[snr] bands`. `[snr] band_snr_method` sets whether each band's ratio is
  taken on the unbinned or the log-binned spectra.
- The windowing functions in `specmod.preprocess` take unset arguments from
  `[windows]`. `[windows] arrival_distance` sets the distance arrivals are
  timed over.
- `preprocess.to_radial_transverse` rotates each station's horizontals to
  radial and transverse by their inventory azimuths, keeping the component
  `[windows] component` names.
- A configuration that sets a setting no code reads to a non-default value is
  refused.

[Upgrading](upgrading.md#from-08-to-the-next-release) lists what changes for
an existing configuration.

### Event Mw as the Magna paper computes it

- `event_magnitude(statistic="median", station_corrections=...)` gives the
  median of station Mw with station corrections, and reports the standard
  deviation and standard error.
- `spreading.Tabulated.from_log10` reads a published `log10 G(R)` table.
- `LayeredMedium.from_model96` reads a layered velocity model, and
  `event_magnitude(medium=..., source_depth_km=...)` takes ρ and β at each
  event's source depth ([moment and magnitude](processing.md#the-medium-at-the-source)).

### Processing a catalogue

- `specmod fetch-catalogue` fetches every event in a catalogue file, each
  with its hypocentre from the catalogue.
- `studies/magna_2020/process.py` processes fetched events into spectra and
  fits, resumably, one event per worker.
- `docs/notebooks/magna-mw-comparison.ipynb` compares each event's Mw from a
  run with the Magna catalogue.

## Planned

### 1.0 — the API stops moving

1.0 means names, signatures and behaviour stop moving without a deprecation
cycle. It waits on a release that changes none of them. Every release from
v0.3.0 to v0.8.0 changed one:

| Release | What moved |
|---|---|
| v0.3.0 | ten `preprocess` functions renamed; the tutorial page moved |
| v0.4.0 | `[smoothing] method` applied, so results move for `konno_ohmachi` and `none` |
| v0.5.0 | radii cut in kilometres; zero, negative and inverted radii refused |
| v0.6.0 | default estimator and smoother; `load_config`'s first argument positional-only |
| v0.7.0 | names on disk, with `specmod migrate-names` and a fallback until 1.0 |
| v0.8.0 | `pass_fitting` fails a fit at a bound; `fit_spectra(bound_tolerance=None)` refused |

1.0 also ends the one open deprecation: reading pre-0.7 directory names.

### Reproducing the Magna paper

Rerunning Figure 2, the per-trace fits of Table S2, and the event Mw from the
data. [The plan](notes/magna-reproduction.md) covers the data, the steps, how
each is validated, and what is still to build.

```{toctree}
:hidden:

notes/magna-reproduction
```

### Spectral inversion

`specmod.inversion`, in the `inversion` extra: least squares over terms
written as functions, with hard and soft constraints; the plateau inversion
for spreading and site terms; the generalised inversion for source, path and
site spectra at each frequency; and 2D and 3D path terms. Next, a
comparison of the generalised inversion with GITpy, then Snoke's method.
[The design](notes/inversion.md) lists what is built and what is open.

```{toctree}
:hidden:

notes/inversion
```

## After 1.0

Designed, and each waiting on an input, mostly a real file from a real tool:

- **Presets for picker output** (PhaseNet, EQTransformer, SeisBench), so those
  users write no column mapping.
- **Confirming two more pick formats** (NonLinLoc `.hyp`, IMS/GSE bulletins),
  which cannot be round-tripped through ObsPy.
- **SeisComP picks**, which ObsPy's SCML reader currently discards. A test
  fails when that starts working upstream.
- **Recording pick-resolution policy in the configuration**, alongside the
  provenance stamp.
- **A fuller `specmod fetch --verify`** that re-fetches and diffs against the
  manifest.

## How this page works

Each shipped entry names the version that carries it. Merged but unreleased
work sits under *In progress — not yet released*; with none, there is no such
section. The release pull request renames it to *Shipped in vX.Y.Z*, through
`tools/file_roadmap.py` (see
[Releasing the software](releasing.md#keeping-the-roadmap-honest)).
`tests/test_release_config.py` fails if a released minor version is ahead of
every version this page names.

The full changelog is in
[`CHANGELOG.md`](https://github.com/sgjholt/SpecMod/blob/main/CHANGELOG.md).
