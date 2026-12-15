"""Magna reproduction: event Mw from a run's fits, against the paper.

``process.py`` writes ``fits/<event>.parquet`` for every event it fits. This
takes those fits, computes each event's Mw as the paper does, and lines it up
with ``CombinedCatalogFinal.csv``:

- Omega is each channel's ``llpsp`` from the final stage: stage two, with the
  event corner fixed, where the event has one, else stage one;
- G(R) is the published table, ``DistanceCorrection.csv`` (Table S3), against
  hypocentral distance;
- S_j is ``StationCorrections.csv`` (Table S4), and a station without one does
  not contribute;
- V_S and rho are the WUS model at the catalogue depth (``medium.py``);
- the event Mw is the median over stations, with no outlier rejection and no
  station minimum.

The same is done without station corrections, over the same stations, for the
catalogue's ``nsc_`` columns. Nothing here assumes the run covered every
event: whatever subset has fits is compared, and the rest is counted.

``docs/notebooks/magna-mw-comparison.ipynb`` is the report built on this.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from specmod.datasets import path_name
from specmod.spreading import Tabulated

sys.path.insert(0, str(Path(__file__).resolve().parent))
import medium

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference"
CATALOGUE = REFERENCE / "CombinedCatalogFinal.csv"
DISTANCE_CORRECTION = REFERENCE / "DistanceCorrection.csv"
STATION_CORRECTIONS = REFERENCE / "StationCorrections.csv"

#: Channels whose instrument code (the second letter) marks an accelerometer.
#: Every other channel is read as a velocity sensor.
STRONG_MOTION_CODES = frozenset("N")

#: The Mw checks in ``docs/notes/magna-reproduction.md``.
GATE_MEDIAN_ABS_DMW = 0.05
GATE_EVENT_ABS_DMW = 0.1
GATE_COUNT_MATCH = 0.95


# --------------------------------------------------------------- reference data


def read_catalogue(path: Path = CATALOGUE) -> pd.DataFrame:
    """The paper's catalogue, indexed by event name as ``process.py`` writes it."""
    catalogue = pd.read_csv(path)
    catalogue["event"] = [path_name(t) for t in catalogue["origin_time[UTC]"]]
    if catalogue["event"].duplicated().any():
        raise ValueError(f"{path} has two events with the same origin time")
    return catalogue.set_index("event")


def read_distance_correction(path: Path = DISTANCE_CORRECTION) -> Tabulated:
    """G(R) as published: log10 G at each hypocentral-distance node."""
    table = pd.read_csv(path)
    return Tabulated.from_log10(
        table["Rn[km]"].to_numpy(dtype=np.float64),
        table["G(Rn)"].to_numpy(dtype=np.float64),
        name="magna_table_s3",
    )


@dataclass(frozen=True)
class StationCorrections:
    """S_j by station code, and each station's instrument type."""

    #: ``log10`` units. A ``"COY/UT01"`` key is kept as published;
    #: :func:`specmod.magnitude.station_moments` applies it to both.
    corrections: Mapping[str, float]
    #: Station code to ``"BB"`` or ``"SM"``, with shared rows split.
    instrument: Mapping[str, str]

    def has(self, station: str) -> bool:
        return station in self.instrument


def read_station_corrections(path: Path = STATION_CORRECTIONS) -> StationCorrections:
    """Table S4. The file starts with a byte-order mark."""
    table = pd.read_csv(path, encoding="utf-8-sig")
    corrections = {str(row["Station"]): float(row["Sj"]) for _, row in table.iterrows()}
    instrument = {
        code.strip(): str(row["Instrument Type"]).strip()
        for _, row in table.iterrows()
        for code in str(row["Station"]).split("/")
    }
    return StationCorrections(corrections=corrections, instrument=instrument)


# ---------------------------------------------------------------------- a run


def read_fits(results: Path) -> pd.DataFrame:
    """Every event's final-stage fit table from a ``process.py`` output directory.

    Stage two where the event has it, else stage one, as
    :attr:`specmod.staged.StagedFit.table` chooses.
    """
    paths = sorted(
        p for p in (results / "fits").glob("*.parquet") if ".partial" not in p.name
    )
    if not paths:
        raise FileNotFoundError(
            f"no fits under {results / 'fits'}; point this at the --out "
            f"directory of a studies/magna_2020/process.py run"
        )
    fits = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    final = fits.groupby("event")["stage"].transform("max")
    return fits[fits["stage"] == final].reset_index(drop=True)


def read_status(results: Path) -> pd.DataFrame:
    """One row per event the run attempted, from ``status/<event>.json``."""
    rows = [
        json.loads(p.read_text()) for p in sorted((results / "status").glob("*.json"))
    ]
    columns = ["event", "status", "channels", "pairs_passing", "fitted", "error"]
    frame = pd.DataFrame(rows)
    for column in columns:
        if column not in frame:
            frame[column] = None
    return frame[columns].set_index("event")


def instrument_type(channel: str) -> str:
    """``"SM"`` for an accelerometer channel, else ``"BB"``."""
    return "SM" if len(channel) > 1 and channel[1] in STRONG_MOTION_CODES else "BB"


def select_channels(
    fits: pd.DataFrame,
    stations: StationCorrections,
    *,
    require_pass_fitting: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The channels that give an Omega, one per station, and why the rest do not.

    Table S4 gives each station one instrument type, so where a station has a
    broadband and a strong-motion channel, the one matching its type is kept.
    A station with no row in Table S4 keeps its channels here; the corrected
    Mw then leaves it out, and says so.
    """
    usable = fits["llpsp"].notna() & fits["rhyp"].notna()
    if require_pass_fitting and "pass_fitting" in fits:
        usable &= fits["pass_fitting"].astype(bool)
    reasons = pd.Series("", index=fits.index)
    reasons[~fits["llpsp"].notna() | ~fits["rhyp"].notna()] = "no Omega or distance"
    reasons[(reasons == "") & ~usable] = "fit failed"

    kept = fits[usable]
    shared = kept.groupby(["event", "station"])["id"].transform("size") > 1
    for (_event, station), group in kept[shared].groupby(["event", "station"]):
        want = stations.instrument.get(str(station))
        if want is None:
            continue
        match = group["channel"].map(instrument_type) == want
        if match.sum() == 1:
            reasons[group.index[~match]] = f"{station} is {want} in Table S4"
    chosen = fits[reasons == ""]
    dropped = fits.loc[reasons != "", ["event", "id"]].assign(
        reason=reasons[reasons != ""]
    )
    return chosen.reset_index(drop=True), dropped.reset_index(drop=True)


# ------------------------------------------------------------------- magnitude


def event_magnitudes(
    channels: pd.DataFrame,
    catalogue: pd.DataFrame,
    *,
    g_of_r: Tabulated,
    stations: StationCorrections,
) -> pd.DataFrame:
    """Each event's Mw, with station corrections and without, as the paper has it.

    ``channels`` is :func:`select_channels`' first result. Both values use the
    stations Table S4 corrects, so their counts are the same, as the
    catalogue's are. The depth is the catalogue's, so an event the catalogue
    lacks gets the fallback medium and is marked as not in the catalogue.
    """
    rows: list[dict[str, Any]] = []
    for event, table in channels.groupby("event", sort=True):
        in_catalogue = event in catalogue.index
        depth = float(catalogue.at[event, "dep[km]"]) if in_catalogue else None
        corrected = table[table["station"].map(stations.has)]
        row: dict[str, Any] = {
            "event": event,
            "in_catalogue": in_catalogue,
            "depth_km": depth if depth is not None else math.nan,
            "channels": len(table),
            "channels_without_sj": int((~table["station"].map(stations.has)).sum()),
            "beyond_g_of_r": int(
                (
                    (table["rhyp"] < g_of_r.distances_km[0])
                    | (table["rhyp"] > g_of_r.distances_km[-1])
                ).sum()
            ),
        }
        for suffix, corrections in (("", stations.corrections), ("_nsc", None)):
            try:
                result = medium.event_magnitude(
                    _Staged(corrected),
                    depth_km=depth,
                    spreading=g_of_r,
                    station_corrections=corrections,
                )
            except ValueError as error:
                row[f"mw{suffix}"] = math.nan
                row[f"count{suffix}"] = 0
                row[f"std{suffix}"] = math.nan
                row[f"std_err{suffix}"] = math.nan
                row[f"error{suffix}"] = str(error)
                continue
            row[f"mw{suffix}"] = result.value
            row[f"count{suffix}"] = len(result.stations)
            row[f"std{suffix}"] = result.std
            row[f"std_err{suffix}"] = result.std_err
            row[f"error{suffix}"] = ""
            row["medium"] = result.medium
            row["vs"] = result.constants.velocity
            row["rho"] = result.constants.density
        rows.append(row)
    return pd.DataFrame(rows).set_index("event")


@dataclass(frozen=True)
class _Staged:
    """What :func:`specmod.magnitude.event_magnitude` reads from a fit."""

    table: pd.DataFrame
    contributing: tuple[str, ...] = ()


# ------------------------------------------------------------------ comparison


def compare(magnitudes: pd.DataFrame, catalogue: pd.DataFrame) -> pd.DataFrame:
    """Each computed event beside the catalogue's values, and the differences."""
    published = catalogue[
        [
            "median_mw_direct",
            "count_mw_direct",
            "std_mw_direct",
            "median_nsc_mw_direct",
            "count_nsc_mw_direct",
            "catmag",
            "magtype",
        ]
    ]
    joined = magnitudes[magnitudes["in_catalogue"]].join(published, how="inner")
    joined["dmw"] = joined["mw"] - joined["median_mw_direct"]
    joined["dmw_nsc"] = joined["mw_nsc"] - joined["median_nsc_mw_direct"]
    joined["dcount"] = joined["count"] - joined["count_mw_direct"]
    return joined


def gates(comparison: pd.DataFrame) -> pd.DataFrame:
    """The Mw checks in ``docs/notes/magna-reproduction.md``, over the events compared.

    ``docs/notes/magna-reproduction.md`` states them over all 635 events and
    the nine Table S1 events. Measured over a subset only, they describe the
    subset, not the full catalogue.
    """
    rows = []
    for label, column in (("corrected", "dmw"), ("uncorrected", "dmw_nsc")):
        dmw = comparison[column].dropna().abs()
        rows.append(
            {
                "check": f"median |ΔMw|, {label}",
                "gate": f"≤ {GATE_MEDIAN_ABS_DMW}",
                "value": float(dmw.median()) if len(dmw) else math.nan,
                "events": len(dmw),
                "passes": bool(dmw.median() <= GATE_MEDIAN_ABS_DMW)
                if len(dmw)
                else None,
            }
        )
        rows.append(
            {
                "check": f"share with |ΔMw| ≤ {GATE_EVENT_ABS_DMW}, {label}",
                "gate": "every Table S1 event",
                "value": float((dmw <= GATE_EVENT_ABS_DMW).mean())
                if len(dmw)
                else math.nan,
                "events": len(dmw),
                "passes": None,
            }
        )
    counted = comparison["mw"].notna()
    share = (
        float((comparison.loc[counted, "dcount"] == 0).mean())
        if counted.any()
        else math.nan
    )
    rows.append(
        {
            "check": "station count equals count_mw_direct",
            "gate": f"≥ {GATE_COUNT_MATCH:.0%} of events",
            "value": share,
            "events": int(counted.sum()),
            "passes": bool(share >= GATE_COUNT_MATCH) if counted.any() else None,
        }
    )
    return pd.DataFrame(rows).set_index("check")
