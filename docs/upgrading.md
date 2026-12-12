# Upgrading

Eight moves are documented here. Most readers porting code want `0.2` to
`0.3`, which renamed ten functions in `specmod.preprocess` and changed what
they do with the stream they are given. Four of the moves above it rename
nothing: they change what a setting does, which one is the default, or which
fits pass, so the break is in the numbers rather than in the call. `0.6` to
`0.7` renames files on disk, and comes with a command that does it for you.
The newest makes settings that used to do nothing take effect, and refuses
the ones that still do nothing.

## From 0.8 to the next release

**Nothing moves unless a configuration sets one of the settings below.** With
no study file or `specmod.toml`, every result is the same as in 0.8.

**`[snr] assert_bandwidths` is applied.** With it on, a pair is rejected
unless its signal-to-noise ratio is at least `[snr] tolerance` in every band
of `[snr] bands`. Before, the setting was accepted and did nothing. The ratio
in each band is the mean unbinned signal amplitude over the mean unbinned
noise amplitude, as 0.1.1 measured it, and each pair's
`meta["required_band_snr"]` and `meta["failed_bands"]` record the result. A
configuration that turned it on, such as `studies/magna_2020_paper.toml`, now
selects fewer pairs. Outside configuration, pass `require_bands=[(2, 4), ...]`
to `SpectrumPair.compare`.

The new `[snr] band_snr_method = "binned"` measures each band on the smoothed
spectra the band search uses instead. On the PNR windows a band's ratio
differs between the two by up to 19%, and no pair changes verdict. The Magna
study pins `"unbinned"`, which reproduces the paper's selection.

**The windowing functions read `[windows]`.** Each argument left unset comes
from the configuration:

| Function | Arguments | Settings |
|---|---|---|
| `with_theoretical_picks` | `p`, `s`, `dmetric` | `p_velocity`, `s_velocity`, `arrival_distance` |
| `with_picks` | `emergency_ratio` | `emergency_ratio` |
| `s_window` | `rafp`, `tafs`, `time_after`, `sta_shift`, `refine_window`, `refine_percentiles` | `s_start_ratio`, `s_length`, `s_length_mode`, `station_shifts`, `refine`, `refine_percentiles` |
| `p_window` | `bf`, `tafp`, `time_after`, `sta_shift`, `refine_percentiles` | `p_before`, `p_length`, `p_length_mode`, `station_shifts`, `refine_percentiles` |
| `get_noise_p` | `bshift` | `noise_shift` |
| `get_noise_s` | `bf`, `bshift` | `noise_length`, `noise_shift` |

`arrival_distance` is new, `"repi"` as shipped, and separate from
`[geometry] distance_measure`, which weights the event fit. The Magna study
sets both to `"rhyp"`, because the paper timed arrivals hypocentrally.

The shipped settings equal the old literal defaults, so a call without a
configuration cuts the same windows. A configuration that set any of these
now changes the cut; the Magna study's `s_velocity = 3.4` and
`noise_shift = 0.5` are the cases that matter. `refine_percentiles` is a new
argument of `s_window` and `p_window`, and before it no caller could change
the percentiles.

**New: `preprocess.to_radial_transverse`.** It rotates each station's
horizontals to radial and transverse, using the inventory azimuths, so 1/2
sensors and misoriented N/E sensors need no vertical. It keeps the component
`[windows] component` names: `"T"` as shipped, `"R"`, or `"RT"` for both.

**A setting that no code reads is refused.** `load_config`, `config.using`
and `specmod config show` raise `ValueError` when a file, the environment or
an argument sets one of the settings in `specmod.config.sections.UNREAD` to a
value other than its default. The message names each one, the layer that set
it, and why nothing reads it. Setting one to its default is still accepted,
which keeps `specmod config freeze` output loadable.

| Setting | Why nothing reads it |
|---|---|
| all of `[acquire]` | `specmod fetch` reads `datasets/*.toml`, not this section |
| `[windows] pad_seconds`, `pad_value` | `padded` takes its arguments directly |
| `[transform] wavelet` | Morlet is the only wavelet |
| `[transform] welch_segment_length` | the Welch estimator's parameter is `segment_length` |
| `[snr] min_points`, `interpolate_noise`, `rotation_increment` | nothing takes them |

To migrate, delete these keys from your configuration. Acquisition settings
belong in the file you pass to `specmod fetch`. The Magna study file's
`[acquire]` table was removed for this reason; `datasets/magna_2020.toml`
holds the same request.

## From 0.7 to 0.8

**A fit that finishes against a bound now fails `pass_fitting`.** A parameter
within 1% of a bound, measured against the largest of its fitted value, the
bound and its starting value, fails the fit. Before, the flag compared
`value ± stderr` with the bound, and under Powell, which reports no `stderr`,
only a value exactly on the bound failed.

What changes for you depends on your bounds:

- **With the shipped bounds**, nothing changes on the PNR event: no fit
  finishes near one, under Powell or `leastsq`.
- **With bounds of your own**, fits pinned just short of one now fail. By
  default a failed fit does not vote in `fit_event`, so the event value can
  move. On PNR, a corner-frequency floor of 8 Hz pins 23 of 28 fits; 7 failed
  before and all 23 fail now.

`fit_spectra` logs a warning for each such station, naming the parameter and
the `set_bounds` call that opens the search space. The fix is usually that
call. To keep the stations voting regardless, pass
`selection=ChannelSelection(require_pass=False)` to `fit_event`. To change how
near counts, pass `bound_tolerance` to `fit_spectra` or `fit_event`.

**A stream with a repeated trace id is refused.** `spectrum_set_from_streams`
raises `ValueError` naming the id. A record with a gap reads as several traces
sharing one id, and before only the last was kept, silently. Merge the
segments first:

```python
stream.merge(method=1)   # or select the segment to keep
```

**New: `plot_loss` and `plot_loss_set`** in `specmod.plotting` draw the misfit
around a fit. The tutorial's *Is the value constrained?* shows both.

**Reading pre-0.7 directory names is kept until 1.0**, not removed in 0.8 as
the 0.7.0 notes said.

## From 0.6 to 0.7

**Times in file and directory names no longer contain colons.** An event
directory and the files inside it were named by the origin as ObsPy prints it,
`2019-08-26T07:30:47.000000Z`. They are now named in ISO 8601 basic format,
`20190826T073047.000000Z`, through `specmod.datasets.path_name`. Nothing in any
file changes, only names; no result moves.

The old names had two problems. Windows does not allow a colon in a file name,
so the repository could not be checked out there, and uv 0.13 refuses to build
a source distribution containing one, which stopped the release.

| | Before 0.7 | From 0.7 |
|---|---|---|
| Event directory | `events/2019-08-26T07:30:47.000000Z/` | `events/20190826T073047.000000Z/` |
| Waveform file | `LV.L001..HHE_2019-08-26T07:30:47.000000Z` | `LV.L001..HHE_20190826T073047.000000Z` |
| Pick file | `picks/2019-08-26T07:30:47.000000Z.picks` | `picks/20190826T073047.000000Z.picks` |
| `manifest.json` `files` keys | the old paths | the new paths |

**`specmod fetch` writes the new names.** Data you fetched with an earlier
version keeps the old ones until you migrate it.

**To migrate a directory**, point the command at anything that contains event
data — one fetch, a tree of them, or a checkout's `tutorial/data/events`:

```bash
specmod migrate-names build/magna_2020 --dry-run   # list what would change
specmod migrate-names build/magna_2020
specmod fetch datasets/magna_2020.toml -o build/magna_2020 --verify
```

It rewrites every extended-format time in every name under the directory, and
the `files` keys of any `manifest.json` there, so `fetch --verify` still passes:
the hashes are of file contents, which the migration does not touch. From
Python it is `specmod.datasets.migrate_names(root, dry_run=False)`, which
returns the `(old, new)` pairs. Running it twice is safe; the second run finds
nothing to do. It refuses, before renaming anything, when a new name is
already taken, which happens when one event exists in both layouts. Which copy
to keep is yours to decide.

**Unmigrated data is still read, until 1.0.** `Event.directory()` looks for the
new name first and falls back to the old one with a `DeprecationWarning` naming
the command to run. The fallback is kept through every `0.x` release and goes
in 1.0. The 0.7.0 release notes said 0.8; that was moved back.

**Code that built a path from the origin string** has to call `path_name`
instead:

```python
from specmod.datasets import path_name

event_dir = out / path_name(event.origin)        # was: out / event.origin
save(spectra_dir / path_name(spectra.event), s)  # was: spectra_dir / spectra.event
```

The origin itself is unchanged everywhere it is a time rather than a name:
`Event.origin`, `datasets/*.toml`, the manifest's `resolved.origin`, and
`SpectrumSet.event` all keep the extended format.

`0.x` ships breaking changes in minor bumps without a deprecation cycle,
because shimming an API still being worked out costs more than it protects.
See [Releasing the software](releasing.md#what-a-version-number-means-while-this-is-0x).

## From 0.5 to 0.6

**The default estimator is `fft` and the default smoother is `konno_ohmachi`.**
They were `multitaper` and `log_bins`. Nothing is renamed; **every result
changes** unless your configuration already pinned both.

The two do different jobs. The estimator sets the spectrum that is fitted.
The smoother sets the band the fit is confined to — the signal-to-noise ratio
and the gate are computed on the smoothed spectra — but **by default the fit
reads the unsmoothed spectrum inside that band** (`[fitting] fit_bins = false`),
so the smoother reaches the result only through the band.

On the 28 PNR channels, each fitted independently on velocity, against the old
pair:

| | Median ΔMw | Per-station ΔMw | `fc` ratio, median (range) | Median band (decades) |
|---|---|---|---|---|
| `multitaper` + `log_bins` (0.5) | — | — | — | 1.73 |
| `fft` + `log_bins` | −0.079 | −0.71 to +0.23 | 0.91 (0.18 to 3.9) | 1.55 |
| `fft` + `konno_ohmachi` | −0.068 | −0.25 to +0.19 | 0.82 (0.17 to 3.5) | 1.68 |

The two FFT rows fit identical amplitudes; they differ only in the band.
Konno–Ohmachi gives a wider one — a median 120 points fitted per channel
against 107 — and that is what narrows the per-station spread.

**To keep the old numbers**, pin both:

```toml
[transform]
estimator = "multitaper"

[smoothing]
method = "log_bins"
```

Two things worth knowing:

- **`[fitting] fit_bins = true` fits the smoothed spectrum instead.** Under
  Konno–Ohmachi that is the same frequencies with the scatter averaged down;
  on PNR the per-station range becomes −0.25 to +0.15. Neighbouring smoothed
  points share samples, so they are not independent. The tutorial's *What the
  fit reads* compares the two.
- **Published results should pin the version anyway**, but this is the release
  that shows why: a re-run under 0.6 of an analysis done under 0.5 will not
  reproduce it, and nothing in the call changed to warn you.

**New: `specmod.config.using()`**, a context manager that holds one
configuration across the ambient reads the pipeline makes. This is what lets a
regression test fix the settings its numbers were produced under — most of the
pipeline reads settings from functions that take no configuration argument, so
passing one down was not possible before:

```python
from specmod import config

with config.using("studies/my_study.toml"):
    result = spectrum_set_from_streams(signal, noise)
```

The local file and the environment are excluded inside the block, and an
explicit `load_config(project_file=...)` still wins.

**The first argument of `load_config` is positional-only.**
`load_config(start=path)` now reads `start` as a configuration section and
raises `ValueError: Configuration section [start] must be a table`; write
`load_config(path)`. The keyword arguments are unchanged.

## From 0.4 to 0.5

**`max_radius_km` and `min_radius_km` now mean kilometres.** They were converted
to degrees at a fixed 111.195 km per degree and handed to the station query. A
degree of arc is 110.574 km at the equator and 111.691 km at the poles, so the
boundary moved with latitude — up to 0.3 km on a 50 km radius and 2 km on 400
km. The query is now sent deliberately wide and the cut made locally against the
true WGS84 epicentral distance. **A config whose radius falls near a station's
distance can select a different set of stations than it did before**, and
`verify` on an existing artefact is unaffected: nothing on disk changes.

Three more changes to the same block:

| Before | From 0.5 |
|---|---|
| `min_radius_km` was only sent alongside `max_radius_km`, so on its own it did nothing | It applies on its own |
| `max_radius_km = 0`, a negative radius, or `min_radius_km >= max_radius_km` selected nothing, silently | Each raises `ValueError` when the config is read |
| Waveforms were requested with the config's wildcards, so the radius reached the station query and never the download | Waveforms are requested by name, from the inventory the station query returned |

**New:** `channel_priorities` and `location_priorities` rank co-sited
instruments, first match wins per station. Leaving them unset fetches every
channel as before and warns, naming the stations that carry more than one
instrument. See
[Publishing a dataset](releasing-data.md#picking-one-instrument-per-station).

## From 0.3 to 0.4

**`[smoothing] method` is applied.** It selected nothing: every spectrum was
log-binned whatever the setting said, and `log_bins`, `konno_ohmachi` and
`none` produced bit-identical output. A config that set `konno_ohmachi` or
`none` was getting log-binned spectra and now gets what it asked for, so
**results move for those two values** — `none` most of all, since it now means
no smoothing rather than the default binning.

`log_window` and `savitzky_golay` are new, and nothing needs changing to keep
the previous behaviour: `log_bins` is still the default.

## From 0.2 to 0.3

**`specmod.preprocess` no longer modifies the stream it is given.** Every
function returns a new one and leaves the caller's untouched — the rule
`specmod.core` has always followed, and the last item 1.0 was waiting on.

Every rename below exists *because* of that. A function that started returning
instead of mutating while keeping its name would leave every existing call
compiling, running, and silently doing nothing: un-cut records read as cut
windows, and a wrong magnitude with no error anywhere. Renaming makes the break
an `AttributeError` on the first line that uses one, which is the same reason
nothing was aliased in `0.2`.

| 0.2.x | 0.3.x |
|---|---|
| `set_stream_distance(st, ...)` | `st = with_distance(st, ...)` |
| `set_picks(st, ...)` | `st = with_picks(st, ...)` |
| `set_origin_time(tr, ot)` | `tr = with_origin_time(tr, ot)` |
| `basic_set_theoreticals(st, ...)` | `st = with_theoretical_picks(st, ...)` |
| `link_window_to_trace(tr, s, e)` | `tr = with_window(tr, s, e)` |
| `cut_p(st, ...)` | `sig = p_window(st, ...)` |
| `cut_s(st, ...)` | `sig = s_window(st, ...)` |
| `cut_c(st, ...)` | `coda = coda_window(st, ...)` |
| `pad_traces(st, ...)` | `st = padded(st, ...)` |
| `get_signal(st, cut_s, **kw)` | `sig = s_window(st, **kw)` |

`get_signal` is **removed** rather than renamed. It existed only to copy a
stream before handing it to a mutating function; with the cutters returning new
streams there is nothing left for it to do.

`get_noise_p` and `get_noise_s` are unchanged. They already returned new
streams, so neither their names nor their call sites move.

### What a script looks like after

```python
import specmod.preprocess as pre

# 0.2.x — every call wrote into `st`, and `get_signal` copied it first
# so the cut did not consume the stream the noise still needed.
pre.set_stream_distance(st, olat, olon, odep, otime, inventory=inv, dtype="mseed")
pre.set_picks(st, "event.xml")
sig = pre.get_signal(st, pre.cut_s, rafp=0.8, tafs=20)
noise = pre.get_noise_p(st, sig)
```

```python
import specmod.preprocess as pre

# 0.3.x — each step returns the next stream, and `st` is still the
# untouched record the noise is measured from.
st = pre.with_distance(st, olat, olon, odep, otime, inventory=inv, dtype="mseed")
st = pre.with_picks(st, "event.xml")
sig = pre.s_window(st, rafp=0.8, tafs=20)
noise = pre.get_noise_p(st, sig)
```

The mechanical rule: bind the result. A call whose result is discarded now
does nothing at all, and that is the one mistake this rename cannot make loud
for you.

### Two deprecation shims are gone

| Removed in 0.3.0 | Use instead |
|---|---|
| `preprocess.set_picks_from_pyrocko` | `preprocess.with_picks` |
| `with_distance(dtype="none")` | `with_distance(dtype="list")` |

`dtype="none"` now raises rather than warning, and names the accepted values.
`fitting.PLOT_COLUMNS` is untouched and still dated `0.4.0`.

### The tutorial moved

`tutorial/SpecModTutorial.ipynb` is now `tutorial/specmod-tutorial.ipynb`, and
its page is `/tutorial/specmod-tutorial.html`. A filename is a URL, and the
rest of the site kebab-cased its own before the first release; this one was
missed. Bookmarks to released versions still work — `/en/v0.2.3/…` is frozen
and keeps serving the old name — and a redirect covers `stable` and `latest`.

## From 0.1.1 to 0.2

The version the Magna paper used is `0.1.1`, preserved on the frozen
[`master`](https://github.com/sgjholt/SpecMod/tree/master) branch. It was never
tagged or published to PyPI, so "upgrading" here means moving code written
against that branch onto a released `0.2.x` — and then through the section
above.

Nothing is aliased. Modules moved, were renamed to snake_case, and several were
deleted outright — a `0.1` script will fail at its imports rather than run and
give different numbers, which is the intended failure mode.

### Modules

| 0.1.1 | 0.2.x | |
|---|---|---|
| `specmod.PreProcess` | `specmod.preprocess` | renamed |
| `specmod.Fitting` | `specmod.fitting` | now a package |
| `specmod.config` | `specmod.config` | now a package, layered |
| `specmod.utils` | `specmod.utils` | reduced to what has callers |
| `specmod.Spectral` | `specmod.core` | **deleted** — see below |
| `specmod.Models` | `specmod.sources` | **deleted** |
| `specmod.ModelGuess` | `specmod.fitting` | **deleted** |
| `specmod.Ratios` | — | **deleted**, no replacement |

The import that breaks first is usually `import specmod.PreProcess as pre`.
It is `import specmod.preprocess as pre`.

### Containers

`Spectral.py` held `Spectrum`, `Signal`, `Noise`, `SNP` and `Spectra`. Those
are replaced by two typed containers in `specmod.core.collection`:

| 0.1.1 | 0.2.x |
|---|---|
| `SNP` | `SpectrumPair` — a signal spectrum and its noise |
| `Spectra` | `SpectrumSet` — a mapping of channel id to pair |
| `Signal`, `Noise` | `core.Spectrum`, distinguished by what holds it |

The difference that matters is not the names. **A `core.Spectrum` carries its
ground-motion domain and amplitude convention as typed attributes**, where the
old `Spectrum` carried neither and the domain lived in `Models.MOTION`, a
module global read at import time that you had to keep in sync by hand with
however many times you had called `.inte()` or `.diff()`. Getting it wrong
returned a wrong seismic moment with no error anywhere. It is now a type error.

See [§4](processing.md#4-amplitude-convention) for the conventions themselves.

### Models and guesses

`Models.py` bound a source shape and a ground-motion domain together at import
time — `MODEL = which_model(...)` and `MOTION` read from config — which is why
a Brune and a Boatwright could not be fitted in one session. Attenuation was
not import-bound; it was chosen per call site by reaching for `simple_model`
or `simple_model_fdep`. All three are now separate and composed:

| 0.1.1 | 0.2.x |
|---|---|
| `which_model` | `sources.get_source_model` |
| `scale_to_motion` | `sources.motion_scaling` (note the argument order flipped) |
| `source` | `SourceModel.log10_shape` — the source term alone |
| `simple_model`, `simple_model_fdep` | `sources.SpectralModel`, built by `build_model` or `from_config`, then `.evaluate()` |
| `t_star`, `t_star_freq` | `AttenuationModel.log10_decay` |
| `create_simple_guess`, `create_simple_guess_fdep` | `fitting.initial_guess` |

The composed model is a sum of three log-space terms — source, attenuation,
motion — written out in [§8](processing.md#8-source-model).

**Reach for `SpectralModel`, not `log10_shape`, when porting `simple_model`.**
`log10_shape` is only the source term of the three; calling it in place of the
old `simple_model` silently drops attenuation and motion, which is a wrong
number rather than an error.

### Persistence

`write_methods` and `read_methods` pickled. Nothing in the package can write a
pickle now:

| 0.1.1 | 0.2.x |
|---|---|
| `write_methods` / `read_methods` | `specmod.io.save` / `specmod.io.load` |
| `.spec` pickle | `.h5` (HDF5) for arrays, `.parquet` for tables |

**Old `.spec` files cannot be read by 0.2.x.** A pickle stores the import path
of every class it holds, and those paths no longer exist. If you need the
contents, read them with a `0.1.1` checkout of `master` and re-save, or re-run
the pipeline — which is cheaper than it sounds and gives you a file that does
not depend on the code that wrote it.

Reading and writing needs the `io` extra: `pip install "specmod[io]"`.

### Configuration

Settings were module-level constants, read at import. They are now a layered
`specmod.config` with semantic sections, resolved per access.

The practical consequence: **overriding a setting after import now works.**
Under `0.1.1` a constant read at import time had already been captured by
whatever read it, so a late override silently did nothing. Every output now
also records the configuration that produced it and a hash of it, so a run is
reproducible from its own outputs.

```sh
specmod config show      # resolved values, and which layer set each one
specmod config freeze    # emit TOML to commit alongside a result
```

### Results will not match `0.1.1` bit for bit

**The pipeline is continuous in its input**, where `0.1.1` had discontinuities
that made a last-bit difference between two machines move the noise by up to
82% and a band edge by 13 bins. Removing them changes results by design, and
they were not reproducible before. See
[Reproducibility](processing.md#reproducibility).

Multitaper adaptive weighting is on by default, as it was in `0.1.1` and as
`mtspec` had it, so nothing needs passing to keep it.
[Choosing a transform](choosing-a-transform.md) explains why.

### The one remaining deprecation shim

One name still works and warns, rather than failing:

| Name | Use instead | Removed |
|---|---|---|
| `fitting.PLOT_COLUMNS` | `fitting.plot_columns()` | **0.4.0** |

The two `preprocess` shims that used to sit beside it were removed in `0.3.0`
— see [above](#two-deprecation-shims-are-gone).

## The shortest path

If you are porting a script rather than a package, the
[tutorial](tutorial/specmod-tutorial.ipynb) is the same pipeline written against
the current release, executed on every documentation build so it cannot
describe an API that no longer exists. Reading it beside your own script is
usually faster than working through the tables above.

For a stable, path-free surface that will move less than the internals,
`specmod.api` is 21 names covering estimate, compare, fit and configure — see
the [API reference](api.md).
