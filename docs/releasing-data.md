# Publishing a dataset

How to take an event from an FDSN archive to a hash-pinned entry in
`specmod.datasets.REGISTRY`.

Datasets are versioned **by registry name**: `magna_2020_v1` and
`magna_2020_v2` are separate entries, and a result pinned to v1 keeps fetching
v1. An entry is never revised in place.

## Before you start

- Network access to the data centres named in the config (IRIS for waveforms,
  USGS for the catalogue, in Magna's case).
- Push access to the repository, and permission to create releases.
- `specmod` installed from the working tree: `uv pip install -e '.[dev]'`.
- **`pyproject.toml`'s `tag_regex`**, so the `data-v1` tag from step 3 does
  not become the package version. See "The tag prefix" below.

## 1. Fetch

```bash
specmod fetch datasets/magna_2020.toml -o build/magna_2020
```

It resolves the hypocentre from the catalogue service named in the config,
expands the station wildcards against the data centre, cuts each channel to
the window relative to origin, and writes an `EventDirectory` with a
`manifest.json` beside it. Magna (88 stations, seven networks) takes a few
minutes.

The event directory and each waveform file carry the origin in ISO 8601 basic
format, `20200318T130931.000000Z`. For a fetch made before 0.7, run
`specmod migrate-names build/magna_2020` before archiving it.

**Check the manifest**, which records what came back:

```bash
python -m json.tool build/magna_2020/manifest.json | head -40
```

- `event.origin`, `event.latitude/longitude/depth_km`: check against the USGS
  event page for `uu60363602`. A wrong ComCat id gives a wrong event, not an
  error.
- `channels`: the list after wildcard expansion. A short list usually means a
  network was not open at that time.
- `channels_available`, `channels_requested` — what the station query offered,
  and what was asked for after the priority lists narrowed it. A large gap
  between `channels_requested` and `channels` means the archive did not serve
  what its own metadata advertises.
- `data_centre`, `obspy_version`, `specmod_version`, `fetched_at`: provenance.
  FDSN is not content-addressed, so a re-fetch can differ.

If any of that is wrong, fix the config and re-fetch before archiving.

### Picking one instrument per station

A `channel` pattern naming several instruments, `HH*,BH*,HN*,EN*`, returns every
one of them at every station (507 channels for Magna's 88 stations); a station
with a broadband and an accelerometer then counts twice.

`channel_priorities` ranks them: the first pattern that matches anything at a
station wins. Here, a broadband if there is one, otherwise an accelerometer:

```toml
[stations]
channel = "HH*,BH*,HN*,EN*"
channel_priorities = ["HH[ZNE]", "BH[ZNE]", "HN[ZNE]", "EN[ZNE]"]
location_priorities = ["", "00", "10"]
```

`channel` says what the data centre may offer; the priorities say which to
keep. A station matching no pattern is dropped, and `inventory.xml` is pruned
to match.

Patterns are matched case-sensitively against SEED codes. `["*"]` keeps
everything. With no list, `fetch` warns about co-sited instruments and names
the stations.

### What the radius means

`max_radius_km` and `min_radius_km` are kilometres of WGS84 epicentral
distance. The station query is sent wide and the cut made locally.

The radii are epicentral, not hypocentral.

## 2. Archive and hash

```bash
tar -czf magna_2020_v1.tar.gz -C build magna_2020
shasum -a 256 magna_2020_v1.tar.gz
```

- **`-C build magna_2020`** gives the tarball a single top-level directory,
  which `datasets.load()` expects.
- **The digest is the pin.** It goes in the registry entry; a download that
  does not match fails.

GitHub release assets are capped at 2 GB.

## 3. Publish

Create a release tagged **`data-v1`** — not `v1`, not `1.0` — and attach the
tarball.

```bash
gh release create data-v1 magna_2020_v1.tar.gz \
  --title "Data release 1" \
  --notes "Magna, Utah, Mw 5.7, 2020-03-18. 88 stations, raw counts plus
response. Built with: specmod fetch datasets/magna_2020.toml"
```

Or through the web UI: Releases → Draft a new release → tag `data-v1` →
attach → publish.

Then copy the asset's download URL. It looks like:

```
https://github.com/sgjholt/SpecMod/releases/download/data-v1/magna_2020_v1.tar.gz
```

### The tag prefix

Two things read tags:

- **hatch-vcs** derives `specmod.__version__` from `git describe`.
  `pyproject.toml` constrains `git_describe_command` (`--match "v[0-9]*"`) and
  `tag_regex`, so a `data-v1` tag is not read as version `1`;
  `tests/test_versioning.py` pins it.
- **release-please** is configured manifest-first
  (`.release-please-manifest.json`), so a `data-v*` tag is not read as a code
  release. See [Releasing the software](releasing.md).

## 4. Register

Two additions to `src/specmod/datasets.py`, in the same change as the asset
they point at, never before.

First the event. `DatasetSpec` needs an `Event`. **Take the values from the
manifest**:

```python
MAGNA_2020 = Event(
    origin="2020-03-18T13:09:31.000000Z",   # from manifest.json
    latitude=...,
    longitude=...,
    depth_km=...,
    catalogue_magnitude=5.7,
    catalogue_magnitude_type="Mw",
)
```

Then the registry entry:

```python
REGISTRY: dict[str, DatasetSpec] = {
    "magna_2020_v1": DatasetSpec(
        name="magna_2020_v1",
        url="https://github.com/sgjholt/SpecMod/releases/download/data-v1/magna_2020_v1.tar.gz",
        sha256="sha256:<the digest from step 2>",
        event=MAGNA_2020,
        # Only if the event directory is nested inside the tarball rather than
        # being its single top-level directory. Following step 2, it is not.
        # member="",
    ),
}
```

Then verify it end to end from a cold cache:

```bash
SPECMOD_DATA_DIR=$(mktemp -d) python -c "
from specmod.datasets import load
d = load('magna_2020_v1')
print(len(d.stream()), 'traces')
print(d.inventory())
print(d.catalog())
"
```

A second run against the same `SPECMOD_DATA_DIR` prints the same without
downloading.

## 5. Test

Mark tests that need a fetched dataset, so `pytest -m "not dataset"` runs
offline:

```python
@pytest.mark.dataset
def test_magna_loads() -> None:
    dataset = load("magna_2020_v1")
    ...
```

Run them once locally (`pytest -m dataset`), then confirm the offline suite is
still complete (`pytest -m "not dataset"`).

## If something goes wrong

**The digest does not match on download.** Re-hash the local tarball. If it
matches locally but not through pooch, the upload was truncated: delete the
asset and re-attach it. Do not update the hash to match the download.

**To change a published artefact**, publish `data-v2` and add a
`magna_2020_v2` entry. The old entry stays.

**The tag went out without the `data-` prefix.** Delete the tag and the release
(`gh release delete v1 --cleanup-tag`), confirm `hatchling version` reports a
`0.1.0.post*` string again, and re-publish under the right name. A wheel built
in between has the wrong version.

**`load()` says "Unknown dataset".** The registry entry is not in the installed
copy of the package — likely an editable install pointing elsewhere, or the
entry was added but not saved.
