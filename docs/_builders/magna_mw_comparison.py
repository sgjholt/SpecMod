"""Build ``magna-mw-comparison.ipynb``.

One builder per notebook, named after the notebook it writes.

Run it from anywhere:

    uv run python docs/_builders/magna_mw_comparison.py
"""

from _notebook import builder_for

notebook = builder_for(__file__)
md = notebook.md
code = notebook.code


md("""
# Magna 2020: event Mw against the published catalogue

Holt *et al.* report Mw for 635 events of the 2020 Magna, Utah, sequence in
`CombinedCatalogFinal.csv` (Table S7). This notebook computes the same
magnitudes from a SpecMod run and compares them, event by event.

**Inputs**

- the `--out` directory of `studies/magna_2020/process.py`, named by the
  `MAGNA_RESULTS` environment variable. Its `fits/` hold each channel's
  long-period plateau Ω, so the paper's Ω database (`DSMDatabase.csv`, not
  available) is replaced by this run's own fits;
- `studies/magna_2020/reference/`: the catalogue, G(R) (Table S3) and the
  station corrections S_j (Table S4), as published;
- `studies/magna_2020/model/WUS.model96`: the Western-US model of Herrmann
  *et al.* (2011), for V_S and ρ at each catalogue depth.

**The recipe**, as the paper states it:

$$M_0 = \\frac{4\\pi \\rho V_S^3 R_0 \\, \\Omega}{F \\, \\Theta \\, G(R) \\, 10^{S_j}}, \\qquad M_w = \\tfrac{2}{3}(\\log_{10} M_0 - 9.1)$$

with $R_0 = 1000$ m, $F = 2$, $\\Theta = 0.55$, $G(R)$ interpolated at
hypocentral distance, and the event Mw the **median** of station Mw. Ω is each
channel's stage-two plateau, fitted with the event corner fixed.

**What it can show.** Whatever subset of events the run fitted is compared;
nothing assumes all 635. The Mw checks in docs/notes/magna-reproduction.md
are measured over this subset only, so they describe the subset, not the full
catalogue.
""")

code("""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import specmod

STUDY = Path(specmod.__file__).resolve().parents[2] / "studies" / "magna_2020"
if not (STUDY / "compare_mw.py").is_file():
    raise FileNotFoundError(
        f"{STUDY} is not the study folder; run from a source checkout "
        f"installed with `pip install -e .`"
    )
sys.path.insert(0, str(STUDY))
import compare_mw

if "MAGNA_RESULTS" not in os.environ:
    raise RuntimeError(
        "set MAGNA_RESULTS to the --out directory of studies/magna_2020/process.py"
    )
RESULTS = Path(os.environ["MAGNA_RESULTS"])
pd.set_option("display.precision", 3)
print(f"run: {RESULTS}")
""")

md("""
## 1. What the run did

One status file per event the run attempted. Only events marked `done`
have fits; a failed event records why.
""")

code("""
status = compare_mw.read_status(RESULTS)
print(status["status"].value_counts().to_string())
failed = status[status["status"] != "done"]
failed[["error"]]
""")

md("""
## 2. The reference values

G(R) is used as published, not re-inverted. A record beyond the table's
1–400 km takes the end value, and §4 counts any that do.
""")

code("""
catalogue = compare_mw.read_catalogue()
g_of_r = compare_mw.read_distance_correction()
stations = compare_mw.read_station_corrections()
wus = compare_mw.medium.wus()

print(f"catalogue: {len(catalogue)} events")
print(f"G(R): {len(g_of_r.distances_km)} nodes, {g_of_r.distances_km[0]:g} to {g_of_r.distances_km[-1]:g} km")
print(f"S_j: {len(stations.corrections)} rows, {len(stations.instrument)} station codes")
pd.DataFrame(
    {"top_km": wus.tops_km, "vs_m_s": wus.velocity, "rho_kg_m3": wus.density}
)
""")

md("""
## 3. Which channels give an Ω

A channel counts when its final-stage fit gives a plateau and passed. Table S4
types every station as broadband or strong motion, so where one station has
both, the channel of its type is kept and the other is dropped.
""")

code("""
fits = compare_mw.read_fits(RESULTS)
channels, dropped = compare_mw.select_channels(fits, stations)
print(f"{fits['event'].nunique()} events, {len(fits)} channels fitted, {len(channels)} kept")
dropped.groupby("reason").size().rename("channels").to_frame()
""")

md("""
## 4. Event magnitudes

With S_j, against `median_mw_direct`, and without, over the same stations,
against `median_nsc_mw_direct`. A station Table S4 does not correct is left
out of both, as it would have no corrected value. The table counts events by the
V_S and ρ the WUS model gave them; `medium` names the depth for each.
""")

code("""
magnitudes = compare_mw.event_magnitudes(
    channels, catalogue, g_of_r=g_of_r, stations=stations
)
print(f"{magnitudes['in_catalogue'].sum()} of {len(magnitudes)} fitted events are in the catalogue")
print(f"{magnitudes['channels_without_sj'].sum()} channels at stations without S_j")
print(f"{magnitudes['beyond_g_of_r'].sum()} channels beyond the G(R) table")
magnitudes.groupby(["vs", "rho"], dropna=False).size().rename("events").to_frame()
""")

md("""
## 5. Against the catalogue

ΔMw is SpecMod minus the paper; Δcount is the number of stations minus
`count_mw_direct`. A count that matches says the same stations were selected,
independently of the magnitudes.
""")

code("""
comparison = compare_mw.compare(magnitudes, catalogue)
columns = ["depth_km", "mw", "median_mw_direct", "dmw", "count", "count_mw_direct", "dcount", "dmw_nsc"]
comparison[columns].sort_values("median_mw_direct", ascending=False)
""")

code("""
comparison[["dmw", "dmw_nsc", "dcount"]].describe()
""")

code("""
def plot(comparison):
    paper, ours = comparison["median_mw_direct"], comparison["mw"]
    every = comparison[["median_mw_direct", "mw", "median_nsc_mw_direct", "mw_nsc"]]
    low, high = np.nanmin(every.to_numpy()) - 0.2, np.nanmax(every.to_numpy()) + 0.2
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    ax = axes[0]
    ax.plot([low, high], [low, high], color="0.6", lw=1)
    ax.scatter(paper, ours, s=12, label="with S_j")
    ax.scatter(
        comparison["median_nsc_mw_direct"],
        comparison["mw_nsc"],
        s=12,
        marker="x",
        label="without S_j",
    )
    ax.set(xlabel="Mw, paper", ylabel="Mw, SpecMod", xlim=(low, high), ylim=(low, high))
    ax.legend()

    ax = axes[1]
    ax.axhline(0, color="0.6", lw=1)
    ax.axhspan(-0.1, 0.1, color="0.9")
    ax.scatter(paper, comparison["dmw"], s=12)
    ax.set(xlabel="Mw, paper", ylabel="ΔMw, SpecMod − paper")

    ax = axes[2]
    top = max(comparison["count_mw_direct"].max(), comparison["count"].max()) + 2
    ax.plot([0, top], [0, top], color="0.6", lw=1)
    ax.scatter(comparison["count_mw_direct"], comparison["count"], s=12)
    ax.set(xlabel="stations, paper", ylabel="stations, SpecMod", xlim=(0, top), ylim=(0, top))
    fig.tight_layout()


computed = comparison[comparison["mw"].notna()]
if computed.empty:
    print("no event has both a SpecMod Mw and a catalogue Mw to plot")
else:
    plot(computed)
""")

md("""
## 6. Mw checks, over this subset

The Mw checks in docs/notes/magna-reproduction.md: median |ΔMw| ≤ 0.05, every
Table S1 event within 0.1, and the station count matching for at least 95% of
events. The nine Table S1 events are not identified in the reference files,
so the 0.1 row reports the share of all compared events instead, with no
verdict.
""")

code("""
compare_mw.gates(comparison)
""")

md("""
## 7. Events without a comparison

Fitted events that are not in the catalogue, and catalogue events whose Mw
could not be computed, with the reason.
""")

code("""
not_in_catalogue = magnitudes.index[~magnitudes["in_catalogue"]]
print(f"fitted but not in the catalogue: {list(not_in_catalogue)}")
comparison.loc[comparison["mw"].isna(), ["error", "channels", "channels_without_sj"]]
""")

md("""
## What this does not settle

- **Ω is this run's.** The paper's Ω database is not available, so a ΔMw mixes
  any difference in the fits with any in the magnitude step.
- **Channel choice.** Table S4 gives COY and UT01 one row, typed SM, while the
  R1 manuscript says UT01 was preferred
  (open question 8 in docs/notes/magna-reproduction.md).
- **The medium.** No interpolation between layers, and a depth on a layer top
  takes the layer below (open question 11 in docs/notes/magna-reproduction.md).
- **541 or 551 events** in the inversion behind G(R) and S_j
  (open question 14 in docs/notes/magna-reproduction.md).
""")

notebook.write()
