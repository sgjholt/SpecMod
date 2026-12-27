# From a fit table to Mw

How to compute seismic moment and moment magnitude, per station and per event,
from a fit table, with `specmod.magnitude` and `specmod.spreading`. The
equations and default constants are in
[How a spectrum is processed, §9](processing.md#9-moment-and-magnitude).

A **fit table** has one row per channel and is what these produce:

- `FitSpectra.table`, after `FitSpectra.fit_spectra()`;
- `StagedFit.table`, the stage-two table from `specmod.staged.fit_event`;
- a file written by `FitSpectra.write_flatfile` or `specmod.tables.write_table`,
  read back with `specmod.tables.read_table` or `pandas.read_csv`.

The magnitude functions read three of its columns:

| Column | Contents |
|---|---|
| `id` | channel id, `NET.STA.LOC.CHA` |
| `llpsp` | $\log_{10}\Omega$, the fitted long-period displacement plateau, in m s |
| `rhyp` | hypocentral distance, km |

The code blocks on this page run in order, in one Python session, from a
source checkout of SpecMod; `tests/test_magnitude_guide.py` runs them.

## A fit table to work from

This block fits the PNR tutorial event (the Mw 2.9 Preston New Road earthquake
of 2019, 28 horizontal-component windows at 14 stations) and writes the
stage-two fit table to `pnr_fits.csv`. The
[tutorial](tutorial/specmod-tutorial.ipynb) explains each step.

```python
import warnings
from pathlib import Path

import obspy

import specmod
import specmod.preprocess as pre
from specmod.datasets import PNR_2019
from specmod.pipeline import spectrum_set_from_streams
from specmod.staged import fit_event
from specmod.tables import read_table, write_table

ROOT = Path(specmod.__file__).resolve().parents[2]  # the source checkout
paths = PNR_2019.directory(ROOT)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    inventory = obspy.read_inventory(str(paths.inventory))
    stream = obspy.read(paths.waveform_glob("*HH[EN]*"))
    stream = pre.with_distance(
        stream,
        PNR_2019.latitude,
        PNR_2019.longitude,
        PNR_2019.depth_km,
        obspy.UTCDateTime(PNR_2019.origin),
        inventory=inventory,
        dtype="mseed",
    )
    stream = pre.with_picks(stream, str(paths.picks_file()))
    stream.detrend("demean")
    stream.taper(0.05)
    stream.remove_response(inventory, output="VEL")
    signal = pre.s_window(stream)
    noise = pre.get_noise_p(stream, signal)
    staged = fit_event(spectrum_set_from_streams(signal, noise))

write_table("pnr_fits.csv", staged.table)
fits = read_table("pnr_fits.csv")
print(len(fits), "channels")
```

## Station M0 and Mw

`station_moments(table)` returns a copy of the table with two columns added:
`m0`, the seismic moment in N m, and `mw`, the moment magnitude. A row with no
`llpsp` or no distance gets `NaN` in both.

```python
from specmod.magnitude import station_moments

stations = station_moments(fits)
print(stations[["id", "rhyp", "llpsp", "m0", "mw"]].head())
```

Keyword arguments:

| Argument | Default | Sets |
|---|---|---|
| `constants` | `MediumConstants()` | density, shear-wave velocity, radiation pattern, free surface, reference distance ([below](#the-constants)) |
| `spreading` | `PowerLaw()`, $1/R$ | geometrical spreading $G(R)$ ([below](#geometrical-spreading)) |
| `distance_measure` | `"rhyp"` | the distance column $G(R)$ is evaluated at |
| `plateau_column` | `"llpsp"` | the $\log_{10}\Omega$ column |
| `station_corrections` | `None` | per-station corrections ([below](#station-corrections)) |

`station_moments` raises `ValueError` when the table lacks `id`, the plateau
column or the distance column.

## The constants

`MediumConstants` holds density, shear-wave velocity, radiation pattern, free
surface and reference distance, all at the source. Each field and its default
is listed in [How a spectrum is processed, The constants](processing.md#the-constants).
Fields left out keep their defaults:

```python
from specmod.magnitude import MediumConstants

crust = MediumConstants(density=2800.0, velocity=3500.0)
print(station_moments(fits, constants=crust)["mw"].head())
```

`LayeredMedium` gives density and velocity at a depth; `source_constants`
returns the constants at a source depth and a label naming where they came
from. Layer tops are in km, velocity in m/s, density in kg/m³:

```python
from specmod.magnitude import LayeredMedium, source_constants

two_layers = LayeredMedium(
    tops_km=(0.0, 2.0), velocity=(2500.0, 3300.0), density=(2400.0, 2650.0),
    name="two-layer",
)
at_source, label = source_constants(two_layers, PNR_2019.depth_km)
print(label, at_source.density, at_source.velocity)
print(station_moments(fits, constants=at_source)["mw"].head())
```

`LayeredMedium.from_model96(path)` reads a model in the `model96` format
([The medium at the source](processing.md#the-medium-at-the-source)).

## Geometrical spreading

`spreading` is any `specmod.spreading` model, evaluated at the distance column
in km:

| Model | Form |
|---|---|
| `PowerLaw(exponent=1.0, reference_km=1.0)` | $(R_0/R)^n$ |
| `Piecewise(segments=((n1, upper1), ...))` | a contiguous piecewise power law; `HOLT_2019_UTAH` is the Utah model of Holt (2019), fitted for 1–400 km |
| `Tabulated.from_log10(distances_km, log10_values)` | a published $\log_{10} G(R)$ table, interpolated in log–log |

```python
from specmod.spreading import HOLT_2019_UTAH, PowerLaw, Tabulated

r_squared = station_moments(fits, spreading=PowerLaw(exponent=2.0))
utah = station_moments(fits, spreading=HOLT_2019_UTAH)
table = Tabulated.from_log10([1.0, 10.0, 100.0], [0.0, -1.1, -2.3])
tabulated = station_moments(fits, spreading=table)
print(r_squared["mw"].mean(), utah["mw"].mean(), tabulated["mw"].mean())
```

## One value per station

The fit table has one row per channel, so a station with two horizontal
components contributes two magnitudes. To combine them first, average `llpsp`
per station (the mean of $\log_{10}\Omega$ is the geometric mean of the
plateau), keep one distance, and give each row an `id`:

```python
fitted = fits[fits["pass_fitting"]]
per_station = fitted.groupby(["network", "station"], as_index=False).agg(
    llpsp=("llpsp", "mean"), rhyp=("rhyp", "first")
)
per_station["id"] = per_station["network"] + "." + per_station["station"]
per_station = station_moments(per_station)
print(per_station[["id", "mw"]])
```

`id` can be `NET.STA`: [station corrections](#station-corrections) read the
station code from its second field.

## Event Mw

`event_magnitude(staged)` aggregates station magnitudes into one value for the
event. `staged` is any object with a `.table` attribute holding a fit table;
an optional `.contributing` collection of channel ids, when not empty,
restricts the table to those ids. A `StagedFit` from `fit_event` has both, and passes as it is:

```python
from specmod.magnitude import event_magnitude

event = event_magnitude(staged)
print(event.value, len(event.stations), event.excluded)
```

For a fit table held as a DataFrame, wrap it:

```python
from types import SimpleNamespace

event = event_magnitude(SimpleNamespace(table=per_station, contributing=()))
print(event.value, event.std, event.std_err)
```

Keyword arguments, beyond those `station_moments` takes:

| Argument | Default | Sets |
|---|---|---|
| `statistic` | `"mean"` | `"mean"` or `"median"` of the station Mw |
| `outlier_sigma` | 2.5 | reject stations further than this many standard deviations from the mean, in one pass; `0` turns rejection off |
| `min_stations` | 3 | fewest station values; fewer raises `ValueError` |
| `medium`, `source_depth_km` | `None` | a `LayeredMedium` and the depth to read density and velocity at, through `source_constants` ([above](#the-constants)); `constants` supplies the other fields |

If rejecting outliers would leave fewer than `min_stations`, no station is
rejected. The mean is taken of magnitudes, which is the geometric mean of the
moments.

```python
median = event_magnitude(
    SimpleNamespace(table=per_station, contributing=()),
    statistic="median",
    outlier_sigma=0,
    min_stations=1,
)
print(median.value, median.statistic)
```

The result is a `MomentMagnitude`:

| Attribute | Contents |
|---|---|
| `value`, `m0` | event Mw, and the moment it implies |
| `stations`, `station_magnitudes` | the ids and Mw that were aggregated |
| `excluded` | id → reason, for each row left out: an outlier, or a station missing from `station_corrections` |
| `std`, `std_err` | sample standard deviation (`ddof=1`) and standard error of the station Mw; `nan` from one station |
| `statistic`, `station_corrected` | how the value was formed |
| `constants`, `spreading_model`, `distance_measure`, `medium` | the inputs used |
| `spread()` | `n`, `min`, `max`, `median` and `std` of the station Mw |

## Station corrections

`station_corrections` maps a station code to a correction $S$ in $\log_{10}$
units, which divides each station's $M_0$ by $10^S$. A key naming two co-sited
stations, `"COY/UT01"`, applies to both. A station missing from the mapping
gets no `m0` or `mw`, and `event_magnitude` lists it in `excluded`.

```python
corrections = {code: 0.0 for code in per_station["station"]}
corrections["L001"] = 0.2
corrected = event_magnitude(
    SimpleNamespace(table=per_station, contributing=()),
    station_corrections=corrections,
)
print(corrected.value, corrected.station_corrected)

partial = event_magnitude(
    SimpleNamespace(table=per_station, contributing=()),
    station_corrections={"L001": 0.0, "L002": 0.0, "L006": 0.0},
)
print(len(partial.stations), "used;", len(partial.excluded), "excluded")
```

`station_moments(..., station_corrections=...)` also adds a
`station_correction` column holding the value applied.

## Arrays

`seismic_moment(omega, distance_km)` and `moment_magnitude(m0)` work on arrays.
`omega` is $\Omega$ itself, not its logarithm; a non-positive plateau raises
`ValueError`.

```python
import numpy as np

from specmod.magnitude import moment_magnitude, seismic_moment

omega = np.power(10.0, fitted["llpsp"].to_numpy())
m0 = seismic_moment(omega, fitted["rhyp"].to_numpy())
print(moment_magnitude(m0)[:3])
```

## Saving the result

`write_table` writes CSV or Parquet, chosen by the suffix:

```python
write_table("pnr_station_mw.csv", per_station)
print(read_table("pnr_station_mw.csv")[["id", "mw"]].head(3))
```

A `.parquet` path needs the `io` extra (`pip install specmod[io]`) and stores
`meta=` key-value pairs, such as the SpecMod version and the constants, in the
file; CSV drops `meta`.
