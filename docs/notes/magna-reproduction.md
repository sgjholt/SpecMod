# Reproducing the Magna paper: experiment plan

The plan for reproducing Holt *et al.*, "Towards Robust and Routine
Determination of Mw for Small Earthquakes: Application to the 2020 Mw 5.7
Magna, Utah, Seismic Sequence" (*SRL*) with the current SpecMod. The run
itself is meant for a Windows workstation, because the full dataset is too
large for a cloud session. Nothing here has been fetched or run against Magna
data yet. Every number is labelled as one of three kinds:

- **published**: it comes from the paper, as transcribed in
  [`studies/magna_2020_paper.toml`](https://github.com/sgjholt/SpecMod/blob/main/studies/magna_2020_paper.toml)
  and §5.2.4 of
  [`REFACTOR_PLAN.md`](https://github.com/sgjholt/SpecMod/blob/main/docs/REFACTOR_PLAN.md);
- **measured**: it was measured in the repository, with the place stated;
- **estimate**: it is arithmetic on the other two, to be replaced by a pilot
  measurement.

Where the paper or the data cannot settle something, it is listed under
[Open questions](#open-questions) and not guessed.

## What is being reproduced

| Target | Paper item | SpecMod route | Status |
|---|---|---|---|
| One spectrum and its fit, US.DUG, mainshock | **Figure 2** | `spectrum_set_from_streams`, then `fit_event` | Runnable once gap G1 is closed |
| Per-trace Ω, `f_c`, `t*` | **Table S2** (11,226 Ω, published) | the same, over every event | Needs G1–G5 |
| Spectrum selection: which (event, channel) pairs pass | Implied by Table S2's rows | `[snr]` three-band gate | **Gap G1**: the gate is configured but not applied |
| Two-stage fit: event `f_c` as the inverse-hypocentral-distance-weighted mean, then a refit | Method section | `specmod.staged.fit_event`, `[geometry] distance_measure = "rhyp"` | Built |
| Event Mw | Main result; **Table S1** (nine MT-constrained events, Mw 3.40–5.54, published) | `specmod.magnitude.event_magnitude` | Needs G6: G(R), site terms and source-depth medium values |
| Throughput: 96,169 waveforms in ~4 h on one core (published) | Performance claim | Measured during the run | Recorded, not pass/fail |

The rest of the paper's figures and tables are not transcribed anywhere in the
repository, so this plan does not name them. Open question 1 asks for them.

Out of scope, because SpecMod does not do them: the coda-envelope Mw the paper
compares against, the ML values, and the moment-tensor inversions behind
Table S1. Those come in as reference values.

## Data

| | Value | Kind |
|---|---|---|
| Events | 2,103 UUSS-located, 2020-03-18 to 2020-04-30, ML 0.7 to Mw 5.7 | published |
| Stations | 88 within 400 km: UU 73 (42 broadband, 31 strong motion), IW 5, US 4, IE 3, N4/NN/RE 1 each | published |
| Source | IRIS/EarthScope FDSN; event ids from USGS ComCat (`uu60363602` is the mainshock) | published, `datasets/magna_2020.toml` |
| Window per channel | 60 s before origin to 300 s after: 36,000 samples at 100 Hz | config |
| Channels per event | ~507 for 88 stations, when HH, BH, HN and EN are all fetched | measured in a live fetch, REFACTOR_PLAN §5.2.1 |
| Format | miniSEED (raw counts) plus StationXML with responses, plus QuakeML for the event | `specmod.acquire` |

**Size.** The waveform figure scales the shipped PNR event: its miniSEED
averages **3.54 bytes per sample** (Steim-1, 46 traces), and its StationXML
**7.0 kB per channel**, both measured in this repository. PNR records are
7 s long, so record headers weigh more there than they will on 360 s records,
and the per-sample figure probably overstates Magna's.

| Item | Per event | 2,103 events | Kind |
|---|---|---|---|
| Waveforms, all components | 507 × 36,000 × 3.54 B ≈ 65 MB | **≈ 136 GB** | estimate |
| Waveforms, horizontals only | ≈ 43 MB | ≈ 90 GB | estimate |
| StationXML copied into every event | 507 × 7.0 kB ≈ 3.5 MB | ≈ 7.5 GB | estimate |
| StationXML shared, written once | — | ≈ 3.5 MB | estimate |
| Spectra (HDF5) | 17 kB per spectrum (483 kB for the 28 tutorial spectra, measured) | 96,169 × 17 kB ≈ 1.7 GB | estimate |
| Fit tables (Parquet) | — | under 100 MB | estimate |

Budget **250 GB free** on the data drive. The pilot (stage 2 below) measures
the real per-event size, and that figure replaces the estimate.

**Layout on disk.** `D:\magna` stands for any short path on a local NTFS
drive.

```text
D:\magna\
  reference\                 published values, read-only
    table_s1.csv
    table_s2.csv
    figure2_dug.csv          digitised or exported Figure 2, if available
  catalogue\
    events.csv               id, origin, lat, lon, depth_km, ML, source catalogue
    events.xml               the same as QuakeML, as fetched
  stations\
    inventory.xml            one StationXML for every channel and epoch (gap G3)
  events\
    <path_name(origin)>\     one specmod.datasets.EventDirectory per event
      event.xml
      manifest.json          written last by fetch: its presence marks the fetch done
      waveforms\*.mseed
      stations\inventory.xml only while G3 is open
      spectra\<path_name(origin)>.h5
  results\
    run.json                 SpecMod commit, study-file hash, start and end, host
    fits\<path_name(origin)>.parquet     per-event stage-1 and stage-2 rows
    fits.parquet             merged after the run
    failures.csv             event, phase, exception, message
    logs\
  compare\                   outputs of the validation step
```

Event directories use `specmod.datasets.path_name`, which gives
`20200318T130931.000000Z`. Windows needs those colon-free names: NTFS refuses
`:` in a file name. Data written by SpecMod older than 0.7 must be converted
with `specmod migrate-names` before it goes on this drive.

## Preprocessing, per event

This is the published workflow, mapped onto current calls. The study file
supplies every value. Steps marked **G2** are settings in the study file that
no code reads yet, so the run script has to pass them explicitly.

1. **Read** `waveforms\*` and the inventory. Drop any trace with a gap inside
   its signal or noise window. How 0.1.1 handled gaps is open question 9.
2. **Choose an instrument at co-sited stations** (HH or BH beside HN or EN).
   The paper uses both broadband and strong-motion stations, but its rule for a
   station that has both is not transcribed (open question 10). Until it is
   answered, keep both and record the instrument in each row.
3. **Correct the response to ground velocity.** `demean`, `taper`, then
   `remove_response(inventory, output="VEL")`. The paper states no `pre_filt`
   (open question 11).
4. **Rotate to the transverse.** First `Stream.rotate("->ZNE", inventory=inv)`,
   which handles 1/2-oriented sensors. Then set `back_azimuth` with
   `specmod.preprocess.with_distance` and call `rotate("NE->RT")`. Keep T. This
   is ObsPy; SpecMod has no wrapper for it.
5. **Arrivals** from group velocities: `with_theoretical_picks(st, otime,
   p=5.9, s=3.4, dmetric=...)` (**G2**). The function's defaults are `s=2.9`
   and `dmetric="repi"`, so both must be passed explicitly. Which distance the
   paper timed arrivals from is open question 12.
6. **Signal window**: `s_window(st, rafp=0.8, tafs=20,
   time_after="absolute_time", refine_window=True)`. That is 20 s from 80% of
   the Pg–Sg time, refined to the 1st–99th percentiles of the cumulative
   squared integral (**G2**).
7. **Noise window**: `get_noise_p(st, sig, bshift=0.5)`. It ends 0.5 s before
   Pg and has the signal window's length (**G2**).
8. **Spectra**: `spectrum_set_from_streams(signal=sig, noise=noise)` inside
   `with specmod.config.using("studies/magna_2020_paper.toml"):`, which pins
   the study file for every read in the block and leaves out the local file and
   the environment. That gives multitaper with
   NW 3 and K 5, adaptive weighting, normalisation to the variance, 151
   log-spaced bins, and the `[snr]` noise settings.
9. **Selection**: keep a spectrum only if its SNR exceeds 3 in **each** of the
   2–4, 4–6 and 6–8 Hz bands (**G1**).
10. **Fit**: `fit_event(spectra)`, in the same `using` block, with a Brune velocity model, Powell, and
    inverse-`rhyp` weighting. Stage 1 fits Ω, `f_c` and `t*` free. Stage 2
    fixes the event `f_c` and refits Ω and `t*`. Both stages are written out.

## Gaps to build first

Each gap is one PR with tests, merged before the run that needs it. They are
ordered by the stage they block.

| | Gap | Evidence | Blocks |
|---|---|---|---|
| **G1** | **The three-band SNR gate is not applied.** `[snr] assert_bandwidths` and `bands` exist in `SnrConfig` and load from the study file (`specmod config show` lists them), but nothing in `src/specmod` reads either. `SpectrumPair.compare` rejects them as arguments. A study file that turns on the paper's selection criterion silently gets none. | `grep -rn assert_bandwidths src/specmod` finds only its definition | Stage 1 |
| **G2** | **`[windows]` and the study file's `[acquire]` are not read.** No code consumes `config.windows`, so `s_velocity = 3.4` and `noise_shift = 0.5` take effect only where a script passes them. The study file's `[acquire] channels` (`HH?, BH?, EN?`) also disagrees with `datasets/magna_2020.toml` (`HH*, BH*, HN*, EN*`). | `grep -rn "config\.windows" src/specmod` finds nothing | Stage 1 (the script works around it); a `specmod run` later |
| **G3** | **Acquisition is one event per config.** `specmod.acquire.fetch` takes a single `[event]`. 2,103 events need a catalogue-driven loop that generates per-event specs, retries, skips events whose `manifest.json` already verifies, and writes the inventory once instead of once per event. | `EventSpec` holds one event | Stage 3 |
| **G4** | **No batch runner with checkpoints.** A per-event driver that runs preprocessing and fitting, writes outputs atomically, records failures, and resumes. See [Chunking and resuming](#chunking-and-resuming). | — | Stage 2 (pilot) |
| **G5** | **Comparison against Table S2.** It joins on (event, network.station, channel) and reports per-row differences and selection overlap. It belongs in `studies/magna_2020/`, not in the package. | — | Stage 1 |
| **G6** | **Mw inputs.** The paper used a non-parametric G(R)/site inversion that is not in SpecMod. `spreading.Tabulated` can take a published G(R) as data, but `station_moments` applies no site terms. `MediumConstants` is a single scalar set, while the paper used Herrmann *et al.* (2011) Western-US values **at each source depth**. The paper's constants map directly: `reference_distance_m = 1000`, `free_surface = 2`, `radiation_pattern = 0.55`. | `magnitude.py` | Stage 4 |
| G7 | Optional: **the 0.1.1 environment** (ObsPy 1.2.0, SciPy 1.4.1, NumPy 1.18, pandas 1.0.0, mtspec with gfortran; published). The repository has no Dockerfile. | — | Stage 5 |

G1 and G6 change what SpecMod computes, so each needs its own tests and a
changelog entry. G3–G5 are orchestration; build them as scripts under
`studies/magna_2020/` first, and move anything general into the package once
it has run once.

## Run stages

Each stage has a gate: the next stage starts only when this one passes, or
when its misses are explained one by one. The tolerances are proposals, and
they are agreed **before** the stage runs (open question 13). Choosing them
afterwards is how a reproduction gets tuned to its answer.

| Stage | Scope | Passes when (proposed) |
|---|---|---|
| 0. Environment | Install, `pytest -m "not dataset"` on Windows | Suite green |
| 1. Figure 2 | Mainshock, US.DUG transverse | Passes the SNR gate. \|Δlog₁₀Ω\| ≤ 0.05 (≈ 0.03 in Mw), `f_c` within 10%, `t*` within 10%, all against that row of Table S2. Overlays Figure 2 by eye. |
| 2. Pilot | 20–40 spectra: mainshock plus 3–4 aftershocks of ML ~1–4; broadband stations spread evenly in log distance over 4.5–400 km, US.DUG and one near-source station included (REFACTOR_PLAN §5.2.6) | ≥ 90% of rows within stage-1 tolerances, and every miss explained. Same pass/fail verdict on the SNR gate for every row. Fetch time, per-event disk and runtime measured. |
| 3. Full catalogue | All 2,103 events | Selected-pair count within 2% of Table S2's. Overlap of the (event, channel) sets ≥ 0.95 (intersection over union). Median \|Δlog₁₀Ω\| ≤ 0.02, 95th percentile ≤ 0.10. No trend of Δ with distance or magnitude (slope consistent with zero). |
| 4. Mw | Every event with ≥ 3 stations, once G6 is in | \|ΔMw\| ≤ 0.1 against the published spectral Mw for each Table S1 event. Median \|ΔMw\| ≤ 0.05 over the catalogue. |
| 5. Legacy re-run (only if stage 1 or 2 misses) | Pilot set under 0.1.1 at commit `453c77c` | Separates what the misses are due to: parameters, code version, or environment. The free variable to search first is noise rotation (off, `rotate`, `boost`), and only after a miss (study file note). |

Run stage 1 with the study file exactly as committed. Its UNVERIFIED values
(noise rotation, adaptive weighting, `resolution_floor = false`) are tested by
the result. Change one only to explain a recorded miss, and write the value
that matches back into the study file as determined.

## Commands (Windows, PowerShell)

These commands exist today:

```powershell
# Once. uv 0.13.7 is the version CI pins.
git clone https://github.com/sgjholt/SpecMod.git D:\src\SpecMod
cd D:\src\SpecMod
git checkout <tag that contains G1-G5>
uv venv --python 3.11
uv pip install -e ".[io,dev]"
uv run pytest -m "not dataset" -q                  # stage 0

# The resolved study configuration, and where each value came from
uv run specmod config show -c studies\magna_2020_paper.toml --no-local --no-env

# Stage 1: the mainshock alone
uv run specmod fetch datasets\magna_2020.toml -o D:\magna\events\20200318T130931.000000Z
uv run specmod fetch datasets\magna_2020.toml -o D:\magna\events\20200318T130931.000000Z --verify
```

These are the scripts G3–G5 add. The names are proposals:

```powershell
uv run python studies\magna_2020\catalogue.py --out D:\magna\catalogue
uv run python studies\magna_2020\fetch_all.py --catalogue D:\magna\catalogue\events.csv `
    --root D:\magna --workers 2
uv run python studies\magna_2020\process.py --study studies\magna_2020_paper.toml `
    --root D:\magna --workers 6 [--events <id,...>] [--retry-failed]
uv run python studies\magna_2020\compare.py --reference D:\magna\reference\table_s2.csv `
    --fits D:\magna\results\fits.parquet --out D:\magna\compare
```

What the scripts must get right on Windows:

- **Worker processes start by `spawn`.** Every script needs an
  `if __name__ == "__main__":` guard, and each worker function must be
  picklable at module level.
- **One BLAS thread per worker.** Set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`
  and `MKL_NUM_THREADS` to `1` in the parent before NumPy is imported, so N
  workers use N cores rather than N² threads.
- **Atomic outputs.** Write to `<name>.tmp` and then `os.replace` it, which is
  atomic within one NTFS volume. Never leave a half-written `.h5` or `.parquet`
  where a resumed run would trust it.
- **One writer per HDF5 file.** Per-event files give each its own writer. If the
  data root is a network share, set `HDF5_USE_FILE_LOCKING=FALSE`.
- **Paths.** Keep the root short and local. Avoid a OneDrive-synced folder,
  whose sync would contend with the writers. Excluding the data root from
  real-time antivirus scanning may speed up reading many small miniSEED files
  (untested).
- **Power.** Disable sleep for the duration of the run. A Remote Control session
  that drops must not lose work: the resume rule below covers that.

## Compute, memory and disk

**Measured** with
[`studies/magna_2020/bench_per_waveform.py`](https://github.com/sgjholt/SpecMod/blob/main/studies/magna_2020/bench_per_waveform.py)
and
[`bench_response.py`](https://github.com/sgjholt/SpecMod/blob/main/studies/magna_2020/bench_response.py)
in a cloud container: Linux, 4 vCPU, one BLAS thread, synthetic records, the
study file's transform and SNR settings. The figures are the range over four
runs of 500 waveforms, and two of 215 records. These are not Windows numbers.
The pilot reruns both scripts on the workstation, and only those figures go
into the budget.

| Step | Cost |
|---|---|
| Multitaper of signal and noise, 2,000 samples each (20 s at 100 Hz) | 9.5–9.7 ms per waveform |
| `SpectrumPair.compare` | 1.7 ms per waveform |
| One Powell fit | 13.0–13.4 ms per waveform |
| Together | **40–41 waveforms/s on one core** |
| `remove_response` on a 360 s record (PNR responses, 100 and 200 Hz) | **10.7–11.4 ms per channel** |

**Estimates** for the full run, single core, before I/O:

| Step | Arithmetic | Time |
|---|---|---|
| Stage 1 for 96,169 waveforms | 96,169 × 24.3 ms | ≈ 39 min |
| Stage 2 refits, assuming one fit's cost each | 96,169 × 13.1 ms | ≈ 21 min |
| Response removal for the horizontals (≈ 338 of 507 channels) | 2,103 × 338 × 10.7 ms | ≈ 2.1 h |
| **Total** | | **≈ 3.2 h**, plus reading and writing |

Because events are independent, N workers should cut the wall time by up to N,
as long as the disk keeps up (untested). A
6-worker run would be about 35–60 min of compute. The fetch is not estimated:
FDSN is unreachable from the environment this plan was written in, so
the pilot's per-event fetch time sets that budget. Keep fetch concurrency low
(2 workers) and check EarthScope's current usage policy before raising it.

**Memory (estimate).** One copy of one event as float64 is 507 × 36,000 × 8 B ≈
146 MB. Raw counts, velocity, rotated and windowed copies together come to
about **0.6 GB peak per worker**. Workers = min(cores − 1, free RAM in GB ÷ 1).

## Chunking and resuming

- **The unit of work is one event, in three phases.** Each phase's output marks
  it done:

  | Phase | Done when |
  |---|---|
  | fetch | `manifest.json`, and `specmod fetch --verify` passes |
  | spectra | `spectra\<event>.h5` |
  | fit | `results\fits\<event>.parquet` |

- **On start**, skip every phase whose output exists **and** whose recorded
  study-file hash and SpecMod commit match the current ones. SpecMod already
  writes the configuration, its hash and its version into every output.
  Anything else is redone.
- **Chunks** are 50 events in origin-time order. `results\run.json` records
  each completed chunk, so progress is visible and a partial run can be
  compared before the rest finishes.
- **A failure is a row, not a crash**: event, phase, exception and message go
  to `failures.csv`, and the run continues. `--retry-failed` reruns only those
  rows.
- **Pin the code.** Install from a tag, and record `git rev-parse HEAD` and
  `uv pip freeze` in `run.json`. Never change the study file during a run; a
  changed hash makes the next start redo everything it touches, which is the
  intended behaviour.

## Open questions

1. **Which figures and tables are in scope** beyond Figure 2, Table S1 and
   Table S2. The repository transcribes only those three.
2. **Table S2 as a file**: where it is, its columns and units, whether Ω is from
   stage 1 or stage 2, and which identifiers join it to SpecMod's rows (event
   id, `NET.STA.LOC.CHA`).
3. **The event list.** Is the list of 2,103 UUSS events available as a file, or
   is it to be rebuilt from ComCat (`uu` ids, 2020-03-18 to 2020-04-30, inside
   400 km)? A ComCat query may not return the same set.
4. **Locations.** Were distances computed from UUSS relocations or from the
   ComCat solutions? Hypocentral distance at the nearest stations depends on
   it.
5. **What the counts mean.** 96,169 waveforms against 11,226 Ω is about 46 traces
   but only 5.3 Ω per event. Which rule turned one into the other: the SNR
   gate, the event-level selection, or the G(R) inversion's requirement that an
   event span a fifth of the distance range?
6. **The fit band**: fixed at 0.6–35 Hz, or taken from each trace's SNR?
7. **0.1.1's fit bounds and initial guess.** The near-bound rule of `pass_fitting`
   (0.8.0) can drop stations that 0.1.1 kept.
8. **The study file's UNVERIFIED values**, if anyone remembers them: noise
   rotation, adaptive weighting, log-bin edges, `resolution_floor`.
9. **Gaps in records**: whether a trace with a gap inside its windows was
   dropped, merged, or filled.
10. **Co-sited instruments**: which one was used where a broadband sits beside a
    strong-motion sensor, especially near the source where broadbands clip.
11. **`pre_filt`** for the response correction.
12. **Which distance timed the arrivals**, epicentral or hypocentral.
13. **Tolerances**: accept, tighten or replace the proposed gates before stage 1
    runs.
14. **Mw inputs**: are the inverted G(R) and site terms available as tables, and
    which Herrmann *et al.* (2011) values were used at what depths? Without them
    stage 4 cannot run.
15. **Stage 5**: is the 0.1.1 legacy re-run wanted? On Windows it needs Docker
    Desktop or WSL 2.
16. **The workstation**: cores, RAM, free space on the data drive, and network
    bandwidth. These set the worker counts and decide whether to fetch
    horizontals only.
17. **The vertical component**: keep it in the archive, as
    `datasets/magna_2020.toml` does, at about +45 GB, or fetch horizontals only?
