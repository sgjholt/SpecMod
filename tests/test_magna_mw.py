"""Stage 4 of the Magna reproduction: event Mw from a run's fits, against the paper.

``studies/magna_2020/compare_mw.py`` reads ``process.py``'s fits and the
paper's reference files and computes each event's Mw as the paper does. The
run here is synthetic: each channel's plateau is the one that gives the
catalogue's Mw back through the published G(R), S_j and the WUS medium, so
any error in the joins, the units, the depth lookup or the corrections shows
as a nonzero ΔMw. The notebook built on the module is executed against it.
"""

from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "studies" / "magna_2020"
NOTEBOOK = ROOT / "docs" / "notebooks" / "magna-mw-comparison.ipynb"


def _load() -> Any:
    if str(STUDY) not in sys.path:
        sys.path.insert(0, str(STUDY))
    return importlib.import_module("compare_mw")


compare_mw = _load()
CATALOGUE = compare_mw.read_catalogue()
G_OF_R = compare_mw.read_distance_correction()
STATIONS = compare_mw.read_station_corrections()

BROADBAND = sorted(
    key
    for key in STATIONS.corrections
    if "/" not in key and STATIONS.instrument[key] == "BB"
)
STRONG_MOTION = sorted(
    key
    for key in STATIONS.corrections
    if "/" not in key and STATIONS.instrument[key] == "SM"
)


def _events_with(count: int, n: int) -> list[str]:
    chosen = CATALOGUE.index[CATALOGUE["count_mw_direct"] == count]
    return list(chosen[:n])


#: Three catalogue events small enough to give every station, and one that is
#: not in the catalogue at all.
EVENT_A, EVENT_B = _events_with(3, 2)
(EVENT_C,) = _events_with(4, 1)
STRANGER = "20200101T000000.000000Z"


def _plateau(mw: float, rhyp: float, depth_km: float, s_j: float) -> float:
    """``log10 Omega`` that gives ``mw`` back after ``s_j`` is removed."""
    medium = compare_mw.medium.constants_at(depth_km)
    m0 = 10.0 ** (1.5 * mw + 9.1) * 10.0**s_j
    omega = (
        m0
        * float(G_OF_R(rhyp))
        * medium.radiation_pattern
        * medium.free_surface
        / (
            4.0
            * math.pi
            * medium.density
            * medium.velocity**3
            * medium.reference_distance_m
        )
    )
    return math.log10(omega)


def _row(
    event: str, station: str, channel: str, llpsp: float, rhyp: float, **extra: Any
) -> dict[str, Any]:
    return {
        "event": event,
        "id": f"UU.{station}.01.{channel}",
        "network": "UU",
        "station": station,
        "location": "01",
        "channel": channel,
        "llpsp": llpsp,
        "rhyp": rhyp,
        "pass_fitting": True,
        "stage": 2,
        **extra,
    }


def _event_rows(
    event: str, stations: list[str], *, mw: float, depth: float
) -> list[dict[str, Any]]:
    rows = []
    for k, station in enumerate(stations):
        rhyp = 8.0 + 30.0 * k
        channel = "HNT" if STATIONS.instrument[station] == "SM" else "HHT"
        s_j = STATIONS.corrections[station]
        rows.append(_row(event, station, channel, _plateau(mw, rhyp, depth, s_j), rhyp))
    return rows


def _write_run(out: Path) -> Path:
    """A ``process.py`` output directory for four events."""
    (out / "fits").mkdir(parents=True)
    (out / "status").mkdir()
    fits: dict[str, list[dict[str, Any]]] = {}

    a = CATALOGUE.loc[EVENT_A]
    stations_a = [BROADBAND[0], BROADBAND[1], STRONG_MOTION[0]]
    rows = _event_rows(
        EVENT_A, stations_a, mw=a["median_mw_direct"], depth=a["dep[km]"]
    )
    # A strong-motion channel at a broadband station: the BB one is kept.
    rows.append(_row(EVENT_A, BROADBAND[0], "HNT", -1.0, 8.0))
    # A station Table S4 does not correct: in neither Mw.
    rows.append(_row(EVENT_A, "ZZZZ", "HHT", -1.0, 50.0))
    # Stage one, with plateaus nothing should read.
    rows += [dict(r, stage=1, llpsp=5.0) for r in rows]
    fits[EVENT_A] = rows

    b = CATALOGUE.loc[EVENT_B]
    rows = _event_rows(
        EVENT_B, BROADBAND[2:5], mw=b["median_mw_direct"], depth=b["dep[km]"]
    )
    rows.append(_row(EVENT_B, BROADBAND[5], "HHT", -1.0, 20.0, pass_fitting=False))
    fits[EVENT_B] = rows

    c = CATALOGUE.loc[EVENT_C]
    rows = _event_rows(
        EVENT_C,
        BROADBAND[6:9] + STRONG_MOTION[1:2],
        mw=c["median_mw_direct"],
        depth=c["dep[km]"],
    )
    fits[EVENT_C] = [dict(r, stage=1) for r in rows]  # no stage two

    fits[STRANGER] = _event_rows(STRANGER, BROADBAND[:3], mw=2.0, depth=5.0)

    for event, rows in fits.items():
        pd.DataFrame(rows).to_parquet(out / "fits" / f"{event}.parquet")
        status = {
            "event": event,
            "status": "done",
            "channels": len(rows),
            "fitted": len(rows),
        }
        (out / "status" / f"{event}.json").write_text(json.dumps(status))
    # A half-written file from a stopped run, and an event that failed.
    pd.DataFrame(fits[STRANGER]).to_parquet(out / "fits" / "x.partial.parquet")
    failed = {"event": "20200102T000000.000000Z", "status": "failed", "error": "boom"}
    (out / "status" / "20200102T000000.000000Z.json").write_text(json.dumps(failed))
    return out


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write_run(tmp_path_factory.mktemp("magna") / "results")


@pytest.fixture(scope="module")
def comparison(run: Path) -> pd.DataFrame:
    channels, _ = compare_mw.select_channels(compare_mw.read_fits(run), STATIONS)
    magnitudes = compare_mw.event_magnitudes(
        channels, CATALOGUE, g_of_r=G_OF_R, stations=STATIONS
    )
    return compare_mw.compare(magnitudes, CATALOGUE)


class TestTheReferenceFiles:
    def test_the_catalogue_is_keyed_as_the_run_names_events(self) -> None:
        assert len(CATALOGUE) == 635
        assert CATALOGUE.index[0] == "20200318T130931.530000Z"

    def test_g_of_r_is_the_published_table(self) -> None:
        assert G_OF_R.distances_km[0] == 1.0
        assert G_OF_R.distances_km[-1] == 400.0
        assert math.log10(float(G_OF_R(1.0))) == pytest.approx(0.009)

    def test_station_corrections_split_the_shared_row(self) -> None:
        assert len(STATIONS.corrections) == 88
        assert STATIONS.instrument["COY"] == STATIONS.instrument["UT01"] == "SM"
        assert STATIONS.has("UT01")
        assert not STATIONS.has("ZZZZ")

    @pytest.mark.parametrize(
        ("channel", "kind"),
        [("HNT", "SM"), ("ENT", "SM"), ("HHT", "BB"), ("BHT", "BB")],
    )
    def test_instrument_type(self, channel: str, kind: str) -> None:
        assert compare_mw.instrument_type(channel) == kind


class TestReadingARun:
    def test_it_takes_stage_two_where_there_is_one(self, run: Path) -> None:
        fits = compare_mw.read_fits(run)
        assert set(fits.loc[fits["event"] == EVENT_A, "stage"]) == {2}
        assert set(fits.loc[fits["event"] == EVENT_C, "stage"]) == {1}

    def test_it_ignores_a_half_written_file(self, run: Path) -> None:
        assert compare_mw.read_fits(run)["event"].nunique() == 4

    def test_an_empty_directory_says_what_it_wanted(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match=r"process\.py"):
            compare_mw.read_fits(tmp_path)

    def test_the_status_keeps_failures(self, run: Path) -> None:
        status = compare_mw.read_status(run)
        assert status.loc["20200102T000000.000000Z", "error"] == "boom"
        assert (status["status"] == "done").sum() == 4


class TestChannelSelection:
    def test_what_is_dropped_and_why(self, run: Path) -> None:
        _, dropped = compare_mw.select_channels(compare_mw.read_fits(run), STATIONS)
        reasons = dict(zip(dropped["id"], dropped["reason"], strict=True))
        assert reasons == {
            f"UU.{BROADBAND[0]}.01.HNT": f"{BROADBAND[0]} is BB in Table S4",
            f"UU.{BROADBAND[5]}.01.HHT": "fit failed",
        }

    def test_a_failed_fit_can_be_kept(self, run: Path) -> None:
        channels, _ = compare_mw.select_channels(
            compare_mw.read_fits(run), STATIONS, require_pass_fitting=False
        )
        assert f"UU.{BROADBAND[5]}.01.HHT" in set(channels["id"])


class TestTheComparison:
    def test_the_catalogue_mw_comes_back(self, comparison: pd.DataFrame) -> None:
        assert set(comparison.index) == {EVENT_A, EVENT_B, EVENT_C}
        assert np.allclose(comparison["dmw"], 0.0, atol=1e-9)

    def test_the_station_counts_match(self, comparison: pd.DataFrame) -> None:
        assert (comparison["dcount"] == 0).all()

    def test_without_corrections_each_station_keeps_its_s_j(
        self, comparison: pd.DataFrame
    ) -> None:
        stations = [BROADBAND[0], BROADBAND[1], STRONG_MOTION[0]]
        expected = np.median(
            [
                CATALOGUE.at[EVENT_A, "median_mw_direct"]
                + (2.0 / 3.0) * STATIONS.corrections[s]
                for s in stations
            ]
        )
        assert comparison.at[EVENT_A, "mw_nsc"] == pytest.approx(expected)
        assert comparison.at[EVENT_A, "count_nsc"] == 3

    def test_the_medium_is_wus_at_the_catalogue_depth(
        self, comparison: pd.DataFrame
    ) -> None:
        depth = CATALOGUE.at[EVENT_A, "dep[km]"]
        assert comparison.at[EVENT_A, "medium"] == f"WUS at {depth:g} km"
        assert (
            comparison.at[EVENT_A, "vs"] == compare_mw.medium.wus().at(depth).velocity
        )

    def test_a_station_without_s_j_is_counted_not_used(
        self, comparison: pd.DataFrame
    ) -> None:
        assert comparison.at[EVENT_A, "channels_without_sj"] == 1

    def test_an_event_outside_the_catalogue_is_kept_out(self, run: Path) -> None:
        channels, _ = compare_mw.select_channels(compare_mw.read_fits(run), STATIONS)
        magnitudes = compare_mw.event_magnitudes(
            channels, CATALOGUE, g_of_r=G_OF_R, stations=STATIONS
        )
        assert not magnitudes.at[STRANGER, "in_catalogue"]
        assert magnitudes.at[STRANGER, "medium"] == "constant (no source depth)"

    def test_the_gates(self, comparison: pd.DataFrame) -> None:
        gates = compare_mw.gates(comparison)
        assert gates.loc["median |ΔMw|, corrected", "passes"]
        assert gates.loc["station count equals count_mw_direct", "value"] == 1.0
        assert gates.loc["median |ΔMw|, corrected", "events"] == 3

    def test_no_events_gives_no_verdict(self, comparison: pd.DataFrame) -> None:
        gates = compare_mw.gates(comparison.iloc[:0])
        assert gates["passes"].isna().all()


@pytest.mark.notebook
def test_the_notebook_runs_on_a_partial_run(
    run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The report executes on a run that covers four events, not 635."""
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    monkeypatch.setenv("MAGNA_RESULTS", str(run))
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbclient.NotebookClient(
        notebook,
        timeout=300,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOK.parent)}},
    ).execute()
    gates = next(
        output
        for cell in notebook.cells
        if cell.cell_type == "code" and "compare_mw.gates" in cell.source
        for output in cell.outputs
    )
    assert "station count equals count_mw_direct" in json.dumps(gates)
