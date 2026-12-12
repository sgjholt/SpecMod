# Reproducing the Magna paper: experiment plan

The plan for reproducing Holt *et al.*, "Towards Robust and Routine
Determination of Mw for Small Earthquakes: Application to the 2020 Mw 5.7
Magna, Utah, Seismic Sequence" (*SRL*) with the current SpecMod. The run
itself is meant for a Windows workstation, because the full dataset is too
large for a cloud session. Nothing here has been fetched or run against Magna
data yet. Every number is labelled as one of three kinds:

- **published**: it comes from the paper. Two manuscript versions have been
  read against this plan: the third revision (`...SRL3`) and the revised
  submission (`SRL-D-20-00320_R1`). Where they differ, the version is named.
  [`studies/magna_2020_paper.toml`](https://github.com/sgjholt/SpecMod/blob/main/studies/magna_2020_paper.toml)
  transcribes the workflow;
- **measured**: it was measured in the repository, with the place stated;
- **estimate**: it is arithmetic on the other two, to be replaced by a pilot
  measurement.

Where the paper or the data cannot settle something, it is listed under
[Open questions](#open-questions) and not guessed.

## What is being reproduced

| Target | Paper item | SpecMod route | Status |
|---|---|---|---|
| One spectrum and its fit, US.DUG (broadband, **40 Hz**), mainshock | **Figure 2** | `spectrum_set_from_streams`, then `fit_event` | Runnable once G1 and G2 are merged (#61) |
| Per-trace Ω, `f_c`, `t*` | **Table S2** (11,226 Ω, published) | the same, over every event | Needs G3–G5 |
| Fit band per trace: the SNR > 3 bandwidth, mostly 0.6–35 Hz | Figure 2 caption, **Figure S1** | `[snr]` band selection | Built |
| Spectrum selection: which (event, channel) pairs pass | Implied by Table S2's rows | `[snr]` three-band gate | **G1**, closed by #61 |
| Two-stage fit: event `f_c` as the inverse-hypocentral-distance-weighted mean, then a refit | Method section | `specmod.staged.fit_event`, `[geometry] distance_measure = "rhyp"` | Built |
| G(R) at 18 distance nodes and 88 station corrections | **Tables S3, S4**; **Figures 3–6**; `DistanceCorrection.csv`, `StationCorrections.csv` | Used as data (G6); recomputing them is G8 | Needs G6; the data is committed |
| Event Mw for 635 events: the **median** of station Mw, with its count, standard deviation and standard error, with station corrections and without | **Table S7**; **Figures 12, 13**; `CombinedCatalogFinal.csv` | `specmod.magnitude.event_magnitude` | Needs G6 and G9; the target is committed |
| The nine MT-constrained events, Mw 3.40–5.54 | **Table S1** | Reference values | — |
| Throughput: 96,169 waveforms in ~4 h on one core (published) | Performance claim | Measured during the run | Recorded, not pass/fail |

**Supplement names differ between versions.** This plan uses the SRL3 names.
Every item except the Ω database is now committed, byte for byte from the
paper's working folder, under
[`studies/magna_2020/reference/`](https://github.com/sgjholt/SpecMod/tree/main/studies/magna_2020/reference).
Its README gives each file's provenance and hash, and
`tests/test_magna_reference.py` pins them and the facts below.

| Item | SRL3 | R1 | Committed as |
|---|---|---|---|
| The Ω database, 11,226 rows | Table S2 | `DSMDatabase.csv`, which the text still cites as Table S3 | **Not found** in the working folder (open question 1) |
| G(R) at 18 hypocentral-distance nodes from 1 to 400 km, with standard errors | Table S3 | Table S3 (main-text Table 1 in the version before) | `DistanceCorrection.csv`; `Metadata/DISTCORS.out` is the same values as the inversion wrote them |
| Station corrections S_j with standard errors, elevation, V_S30 and instrument type (BB or SM) | Table S4 | Table S4 (main-text Table 2 in the version before) | `StationCorrections.csv`; `Metadata/STACORS.out` |
| Event Mw: 635 events, the mean, median, count, standard deviation and standard error of station Mw, with station corrections (`mw_direct`) and without (`nsc_mw_direct`), plus both coda Mw | Table S7 | — | `CombinedCatalogFinal.csv` |
| The inversion's index files: events, stations, nodes and the 20 smoothing factors | — | — | `Metadata/EVCODES.out`, `STACODES.out`, `NODECODES.out`, `SMOOTHINGPARS.out` |

What the committed files settle, measured from them:

- **The 11,226 Ω are the station values behind the 635 event Mw.**
  `count_mw_direct` sums to exactly 11,226 over the catalogue.
- **The event Mw is the median** (`median_mw_direct`), which confirms G9. The
  mainshock's is 5.624 from 56 stations.
- **Eleven events have fewer than three stations** (one has one, ten have
  two). The catalogue does not apply the inversion's three-station rule, so
  stage 4 compares every event, not only those with three.
- **The inversion used 551 events**, all in the catalogue (`EVCODES.out`). The
  manuscript says 541 (open question 14).
- **COY and UT01 share one station correction**, and the row's instrument type
  is SM, while R1 says UT01, the broadband, was preferred (open question 8).

Out of scope, because SpecMod does not do them: the coda-calibration Mw
(Figures 7–11, Tables S5 and S6, from the Coda Calibration Tool), the ML and
MC values, and the moment-tensor inversions behind Table S1. Those come in as
reference values. Figure 11 and the combined magnitude in Figures 12 and 13
need the coda catalogue as input.

## Data

| | Value | Kind |
|---|---|---|
| Events | 2,103 UUSS-located, 2020-03-18 to 2020-04-30, ML 0.7 to Mw 5.7 | published |
| Catalogue | 763 events with a preferred ML (0.20–4.19) and 1,311 with a preferred MC (−0.56–4.17), from the UUSS Magna sequence catalogue | published |
| Stations | 88 within 400 km: UU 73 (42 broadband at 100 Hz, 2 of them also at 40 Hz; 31 strong motion at 100 Hz), and 15 other broadband (6 at 100 Hz, 9 at 40 Hz) from IE 3, IW 5, N4 1, NN 1, RE 1, US 4 | published |
| Source | IRIS/EarthScope FDSN for waveforms and metadata. The events were "detected and located by UUSS", and Data and Resources cites the UUSS Magna sequence catalogue, so distances use the UUSS locations. ComCat ids such as `uu60363602` (the mainshock) are only a way to request the data | published, `datasets/magna_2020.toml` |
| Window per channel | 60 s before origin to 300 s after: 36,000 samples at 100 Hz | config |
| Channels per event | ~507 for 88 stations, when HH, BH, HN and EN are all fetched with their verticals | measured in a live fetch, REFACTOR_PLAN §5.2.1 |
| Component | **Transverse only.** Step 2 rotates the horizontals to radial and transverse, steps 4 and 6 cut signal and noise from the transverse, and Figure 2 shows US.DUG's transverse trace | published (R1) |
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

**Fetch the horizontals only, about 90 GB.** The analysis reads only the
transverse, and Pg and Sg come from group velocities, not picks, so no step
reads the vertical. `datasets/magna_2020.toml` fetches all three components
as an archive choice; the run's fetch configs (G3) take `HH[EN12]`,
`BH[EN12]`, `HN[EN12]` and `EN[EN12]` instead. The one case that needs a
vertical is orientation: see step 4 and G10.

Budget **150 GB free** on the data drive for the horizontals-only fetch. The
pilot (stage 2 below) measures the real per-event size, and that figure
replaces the estimate.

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

This is the published workflow, mapped onto current calls, and checked against
the manuscript's nine steps. The study file supplies every value. With #61
merged every step reads its values from the study file; without it, the
steps marked **G2** must be passed by hand.

1. **Read** `waveforms\*` and the inventory. Drop any trace with a gap inside
   its signal or noise window. How 0.1.1 handled gaps is open question 7.
2. **Choose an instrument at co-sited stations** (HH or BH beside HN or EN).
   The paper uses both broadband and strong-motion stations. R1 states one
   case: where COY and UT01 share a site, UT01 (broadband) is preferred. It
   gives no general rule (open question 8), so apply that one and, elsewhere,
   keep both and record the instrument in each row.
3. **Correct the response to ground velocity.** `demean`, `taper`, then
   `remove_response(inventory, output="VEL", pre_filt=...)`. The manuscript says
   each trace is converted "for the frequency range specified by that
   station's response file", so the pre-filter follows each response's usable
   band rather than one fixed band. SRL3 and R1 use the same words and neither
   names a pre-filter. How that band was read off the response is open
   question 9.
4. **Rotate to the transverse and keep T.** `specmod.preprocess.with_distance`
   sets each trace's `back_azimuth`, and ObsPy's `Stream.rotate("NE->RT")`
   reads it from there. Measured on the shipped PNR event, with `HHN` and `HHE`
   response-corrected: 28 horizontals become 28 R and T traces; one station's T
   equals an explicit rotation by its back azimuth; and N² + E² = R² + T².
   The transverse then windows and transforms like any channel: 14 transverse
   pairs, all passing the band search. `studies/magna_2020/check_rotation.py`
   reproduces each of these.

   SpecMod has no rotation or component-selection step of its own, so the run
   script calls ObsPy (G10). `NE->RT` takes N and E at their channel codes and
   assumes they point at 0° and 90°. A sensor labelled 1/2, or N/E with an
   inventory azimuth that is not 0°/90°, must be brought to N/E first. ObsPy's
   `rotate("->ZNE", inventory=...)` does that only for a complete set of three
   components, so for those stations it needs the vertical. The PNR inventory
   has no azimuths, so this step is untested here and goes into the pilot.
   `[snr] rotation_increment` is unrelated: it belongs to the noise model,
   which "rotates" the noise spectrum towards the signal, and no code reads
   it.
5. **Arrivals** from group velocities: `with_theoretical_picks(st, otime)`,
   which reads `p_velocity = 5.9`, `s_velocity = 3.4` and `arrival_distance =
   "rhyp"` from the study file (**G2**). Arrivals were timed over hypocentral
   distance: the author confirmed it, since the manuscript doesn't say.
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
   2–4, 4–6 and 6–8 Hz bands (**G1**). The study measures each band as a ratio
   of unbinned means (`band_snr_method = "unbinned"`), as 0.1.1 did. The
   manuscript lists binning (its step 8) before selection (step 9), which
   reads as a test on the binned spectra. `"binned"` is the first setting to
   try if stage 3's selection misses Table S2. An exact match is not required:
   the goal is the closest reproduction, and a definition that turns out
   better is kept.
10. **Fit**: `fit_event(spectra)`, in the same `using` block, with a Brune velocity model, Powell, and
    inverse-`rhyp` weighting. Stage 1 fits Ω, `f_c` and `t*` free. Stage 2
    fixes the event `f_c` and refits Ω and `t*`. Both stages are written out.

## Gaps to build first

Each gap is one PR with tests, merged before the run that needs it. They are
ordered by the stage they block.

| | Gap | Evidence | Blocks |
|---|---|---|---|
| G1 | **The three-band SNR gate is applied.** **Closed by #61**, together with the `band_snr_method` choice. | — | Stage 1 |
| G2 | **The windowing functions read `[windows]`**, including the new `arrival_distance`. **Closed by #61**, which also makes `load_config` refuse any setting no code reads and removes the study file's unread `[acquire]` table. | — | Stage 1 |
| **G3** | **Acquisition is one event per config.** `specmod.acquire.fetch` takes a single `[event]`. 2,103 events need a catalogue-driven loop that generates per-event specs, retries, skips events whose `manifest.json` already verifies, and writes the inventory once instead of once per event. It requests the horizontals only, plus the vertical at the stations G10 names. | `EventSpec` holds one event | Stage 3 |
| **G4** | **No batch runner with checkpoints.** A per-event driver that runs preprocessing and fitting, writes outputs atomically, records failures, and resumes. See [Chunking and resuming](#chunking-and-resuming). | — | Stage 2 (pilot) |
| **G5** | **Comparison against Table S2.** It joins on (event, network.station, channel) and reports per-row differences and selection overlap. It belongs in `studies/magna_2020/`, not in the package. | — | Stage 1 |
| **G6** | **Mw inputs.** The supplement publishes G(R) at its distance nodes (Table S3) and the station corrections S_j (Table S4), so both can come in as data. `spreading.Tabulated` takes G(R) directly, interpolated against hypocentral distance as Equation 2 does. `station_moments` has no term for S_j and needs one. `MediumConstants` is a single scalar set, while the paper takes V_S and ρ from the Western-US model of Herrmann *et al.* (2011) **at each source depth**, which needs a depth lookup. Neither version tabulates the values, so they come from the model itself. The other constants map directly: `reference_distance_m = 1000`, `free_surface = 2`, `radiation_pattern = 0.55`. | `magnitude.py` | Stage 4 |
| **G9** | **The event Mw is a median.** The paper takes the median of station Mw and reports its standard deviation and standard error; `CombinedCatalogFinal.csv` carries all of them, and the count. `event_magnitude` takes the mean after rejecting stations beyond 2.5 standard deviations (Holt 2019). It needs a median option, both uncertainties, and a path with no station corrections, to compare against the `nsc_` columns. | `magnitude.event_magnitude` | Stage 4 |
| G7 | Optional: **the 0.1.1 environment** (ObsPy 1.2.0, SciPy 1.4.1, NumPy 1.18, pandas 1.0.0, Matplotlib 3.2.1 from Data and Resources; mtspec with gfortran). The repository has no Dockerfile. | — | Stage 5 |
| **G10** | **Rotation to radial and transverse.** SpecMod has no step for it and nothing in the configuration selects a component. The script can call ObsPy, as step 4 does. A SpecMod step would rotate each station's two horizontals by their inventory azimuths in 2-D, so that 1/2-labelled and misoriented sensors need no vertical, and select the component the study names. Its configuration key, a `component = "T"`, lands with the code that reads it: #61 makes `load_config` refuse a key nothing reads. Until then the run fetches the vertical only for stations whose horizontals are not N/E at 0°/90°, which the inventory shows before any waveform is fetched. | `grep -rn "NE->RT" src/specmod` finds nothing | Stage 1 |
| G8 | Optional: **the non-parametric G(R) inversion**, to reproduce Tables S3 and S4 and Figures 3–5 rather than read them. The manuscript and `NODECODES.out` specify it: 18 nodes in all, 15 evenly spaced in log distance over 10–400 km plus nodes at 1, 5.5 and 8 km; an iterative least-squares solve with Lagrange multipliers for ten constraints, which tie nine log₁₀ M0 to the Pang *et al.* (2020) moment tensors and set the station corrections to sum to zero; first- and second-derivative smoothing with SF = 1.35, taken from an L-curve over 20 values from 0.01 to 5.00. The data selection is: stations with Ω from at least five events; events with at least three stations spanning a fifth of 4.5–400 km, one of them UU.ASU4, UU.ASU5 or UU.NOQ. The manuscript reports 10,700 observations, 541 events and 88 stations; `EVCODES.out` lists 551 events. The published G(R) and S_j are committed, so a rebuilt inversion has a target. | — | Not needed for stages 1–4 |

G6 and G9 change what SpecMod computes, so each needs its own tests and a
changelog entry. G3–G5 are orchestration; build them as scripts under
`studies/magna_2020/` first, and move anything general into the package once
it has run once.

## Run stages

Each stage has a gate: the next stage starts only when this one passes, or
when its misses are explained one by one. The tolerances are proposals, and
they are agreed **before** the stage runs (open question 10). Choosing them
afterwards is how a reproduction gets tuned to its answer.

| Stage | Scope | Passes when (proposed) |
|---|---|---|
| 0. Environment | Install, `pytest -m "not dataset"` on Windows | Suite green |
| 1. Figure 2 | Mainshock, US.DUG transverse | Passes the SNR gate. \|Δlog₁₀Ω\| ≤ 0.05 (≈ 0.03 in Mw), `f_c` within 10%, `t*` within 10%, all against that row of Table S2. Overlays Figure 2 by eye. |
| 2. Pilot | 20–40 spectra: mainshock plus 3–4 aftershocks of ML ~1–4; broadband stations spread evenly in log distance over 4.5–400 km, US.DUG and one near-source station included (REFACTOR_PLAN §5.2.6) | ≥ 90% of rows within stage-1 tolerances, and every miss explained. Same pass/fail verdict on the SNR gate for every row. Fetch time, per-event disk and runtime measured. |
| 3. Full catalogue | All 2,103 events | Selected-pair count within 2% of Table S2's. Overlap of the (event, channel) sets ≥ 0.95 (intersection over union). Median \|Δlog₁₀Ω\| ≤ 0.02, 95th percentile ≤ 0.10. No trend of Δ with distance or magnitude (slope consistent with zero). |
| 4. Mw | Every event in `CombinedCatalogFinal.csv`, once G6 and G9 are in, with G(R) and S_j from `DistanceCorrection.csv` and `StationCorrections.csv` | Per event, against `median_mw_direct`: \|ΔMw\| ≤ 0.1 for each Table S1 event, median \|ΔMw\| ≤ 0.05 over the 635. The same without station corrections, against the `nsc_mw_direct` columns. The station count per event matches `count_mw_direct` for at least 95% of events, which checks the selection independently of the magnitudes. Figures 12 and 13 redrawn from the result. |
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

1. **The Ω database.** G(R), S_j and the Mw catalogue are committed. The Ω
   database (SRL3 Table S2, R1 `DSMDatabase.csv`) is not in the working
   folder under either name. Stages 1–3 compare against it. Where is it?
2. **The Ω database's columns**: units, whether Ω is from stage 1 or stage 2,
   and which identifiers join it to SpecMod's rows (event id,
   `NET.STA.LOC.CHA`).
3. **The 2020 UUSS catalogue.** Both versions take events and locations from
   UUSS. Is the catalogue as it stood then still available? UUSS may have
   revised locations since, and the nearest stations' hypocentral distances
   depend on them.
4. **What the counts mean.** The 11,226 Ω are settled: one per event and
   station behind the 635 Mw. They were "generated by fitting 96,169
   waveforms", about 46 per catalogued event, and R1 doesn't say what removed
   the rest: the three-band gate, the stage-2 requirements, or events left
   without an Mw. The inversion then used 10,700 of the 11,226.
5. **0.1.1's fit bounds and initial guess.** The near-bound rule of
   `pass_fitting` (0.8.0) can drop stations that 0.1.1 kept.
6. **The study file's UNVERIFIED values**, if anyone remembers them: noise
   rotation, adaptive weighting, log-bin edges, `resolution_floor`.
7. **Gaps in records**: whether a trace with a gap inside its windows was
   dropped, merged, or filled.
8. **Co-sited instruments.** R1 prefers UT01 (broadband) over COY where the two
   share a site, but `StationCorrections.csv` gives their shared row the type
   SM. Which instrument produced that correction? And was "prefer the
   broadband" the rule everywhere, or a decision for that site? Near the
   source, where broadbands clip, it matters.
9. **The response band.** Both versions convert each trace "for the frequency
   range specified by that station's response file" and name no pre-filter.
   Was the band taken from each response's stage gains, a fixed fraction of
   Nyquist, or something else?
10. **Tolerances**: accept, tighten or replace the proposed gates before stage 1
    runs.
11. **The source-depth medium.** Neither version tabulates V_S and ρ. Which
    version of the Herrmann *et al.* (2011) Western-US model, interpolated how
    between layers, and at the UUSS depth of each event?
12. **Stage 5**: is the 0.1.1 legacy re-run wanted? On Windows it needs Docker
    Desktop or WSL 2.
13. **The workstation**: cores, RAM, free space on the data drive, and network
    bandwidth. These set the worker counts.
14. **541 or 551 events in the inversion.** The manuscript says 541;
    `EVCODES.out` lists 551. Is one of them a later run, or were ten events
    dropped after the output was written?
