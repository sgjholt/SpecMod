# Reading picks, and adding a format

`specmod.preprocess.with_picks` returns a copy of a stream with P and S
arrivals attached:

```python
import specmod.preprocess as pre

stream = pre.with_picks(stream, "event.xml")
```

The format is detected from the file, not from its name.

## What is read out of the box

Two readers ship:

| Reader | Formats |
|---|---|
| `obspy_events` | everything `obspy.read_events` parses — QuakeML, SEISAN Nordic, HypoDD `.pha`, NonLinLoc `.hyp`, IMS/GSE bulletins, and more |
| `snuffler` | Snuffler / Pyrocko marker files |

Measured, by writing each format and reading it back: **QuakeML, Nordic and
HypoDD** carry their picks through intact. **SC3ML/SCML does not** — ObsPy
1.5.0 writes the `<pick>` elements and drops them on read, so SeisComP output
does not work today. NonLinLoc and the bulletins are expected to work but are
not yet confirmed against a real file.

Detection requires exactly one reader to claim a file. If none or several do,
the error says which were tried. To force one:

```python
stream = pre.with_picks(stream, "picks.txt", format="obspy_events")
```

## If your format is an event file, register it with ObsPy

A format registered through ObsPy's plugin entry points is readable by
`obspy.read_events`, and so by SpecMod's `obspy_events` reader **with no
SpecMod-side registration**. Prefer this route.

```toml
[project.entry-points."obspy.plugin.event"]
MYFORMAT = "my_package.io"

[project.entry-points."obspy.plugin.event.MYFORMAT"]
isFormat = "my_package.io:_is_myformat"
readFormat = "my_package.io:_read_myformat"
```

Detection calls ObsPy's `isFormat` functions, so the format is read once
installed.

## If it is not an event file

Register picker output, associator output and in-house arrival tables with
SpecMod.

### A delimited table

For one-row-per-arrival tables, with your column mapping:

```python
import specmod.picks as pk

reader = pk.CSVPickReader(
    columns={
        "station": "station",       # required
        "phase": "phase_type",      # required
        "time": "arrival_time",     # required
        "network": "net",
        "location": "loc",
        "channel": "chan",
        "weight": "probability",
    },
    reader_name="phasenet",
)
pk.register_reader(reader)

stream = pre.with_picks(stream, "picks.csv")   # detected by its column headings
```

Four classes, differing only in how a line is split:

| Class | Separator | Suffixes |
|---|---|---|
| `CSVPickReader` | `,`, with `csv` quoting | `.csv` |
| `TSVPickReader` | a tab | `.tsv`, `.tab` |
| `WhitespacePickReader` | runs of spaces or tabs | `.txt`, `.dat`, `.lst` |
| `DelimitedPickReader` | whatever you pass as `delimiter` | whatever you pass as `file_suffixes` |

The first three are `DelimitedPickReader` with the delimiter and suffixes set.
Use the base for anything else:

```python
pk.DelimitedPickReader(
    columns={...}, reader_name="piped", delimiter="|", file_suffixes=(".dat",)
)
```

`delimiter` is one character, or `None` for whitespace, which has no quoting:
cells cannot contain spaces.

**`WhitespacePickReader` also claims tab-separated files.** Registering it and
`TSVPickReader` with the same columns makes every tab-separated file
ambiguous. Register one, or pass `format=`.

Mappable fields are `station`, `phase`, `time`, `network`, `location`,
`channel`, `weight`, `uncertainty`, `polarity` and `author`. Phase values fold
to `P` or `S` on the first letter, with the original kept as `raw_phase`; rows
that are neither are skipped.

**No presets ship for PhaseNet, EQTransformer or SeisBench**, which write
several column layouts across versions. Map the columns of the file you have.

A mapped `location` column that is blank states an *empty* location code; an
unmapped one states nothing, and the pick matches any location code at that
station (see matching, below).

### Your own reader

Anything satisfying the `PickReader` protocol can be registered:

```python
class MyReader:
    name = "my_format"
    suffixes = (".arr",)

    def can_read(self, source) -> bool: ...
    def read(self, source) -> list[PickSet]: ...
```

`can_read` must be cheap — read a header, not the file — and **must not raise**
on a missing, empty, truncated or binary file, or on any other format's files.
`read` returns one `PickSet` per event in the file.

For a reader in an installed package, advertise it instead of calling
`register_reader`:

```toml
[project.entry-points."specmod.pick_readers"]
my_format = "my_package.picks:MyReader"
```

The entry point names a zero-argument callable returning the reader.
Discovery happens on first use of the registry. A plugin that fails to import
warns, naming its distribution, and is skipped. A plugin cannot take a
built-in name.

`tests/test_pick_readers.py::TestReaderContract` is parameterised over every
registered reader — run it against yours.

## How a pick reaches a trace

Picks are matched **per sensor**, `NET.STA.LOC`, not per channel: an S picked
on `HHN` reaches every component of that sensor.

A pick matches a trace when every field it **states** agrees, so a
station-only pick reaches its sensor. Then:

- **one match** — attached;
- **no match** — the pick is unused, and counted in the report;
- **several matches** — an error naming the candidates.

Several matches means a station with two instruments differing by location
code, typically surface and borehole. Choose:

```python
stream = pre.with_picks(stream, "picks.csv", on_ambiguous="broadcast")  # co-located
stream = pre.with_picks(stream, "picks.csv", on_ambiguous="skip")       # drop them
```

### Several picks for one arrival

Reduced by a policy: `prefer_reviewed` (the default: an analyst's pick over an
automatic one, then earliest), `earliest`, `highest_weight`, or `error`.

### Several events in one file

A multi-event source raises unless you select one:

```python
stream = pre.with_picks(stream, "bulletin.ims", event_id="smi:local/12345")
```

### What was actually attached

```python
report = []
stream = pre.with_picks(stream, "picks.csv", report=report)
print(report[0].summary())
# 28 attached to 14 sensors, 2 unused, 0 ambiguous, 0 resolved by policy
```

A large `unused` count usually means the pick file and the waveforms disagree
about station naming.
