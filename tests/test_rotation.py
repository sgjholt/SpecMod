"""Rotation to radial and transverse: ``preprocess.to_radial_transverse``.

The S-wave methods here read SH on the transverse. A station's horizontals are
rotated by their inventory azimuths in the horizontal plane, so a sensor
labelled 1/2, or labelled N/E and installed a few degrees off, comes out right
with no vertical. Each test builds the horizontals from a known radial and
transverse and asks for them back.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

obspy = pytest.importorskip("obspy")

from obspy.core.inventory import (  # noqa: E402
    Channel,
    Inventory,
    Network,
    Site,
    Station,
)

import specmod.preprocess as pre  # noqa: E402
from specmod import config  # noqa: E402

STUDY = Path(__file__).resolve().parents[1] / "studies" / "magna_2020_paper.toml"
BACK_AZIMUTH = 37.0
RATE = 100.0
START = obspy.UTCDateTime("2020-03-18T13:09:31")


def _truth(n: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    return rng.normal(size=n), rng.normal(size=n)


def _horizontal(code: str, data: np.ndarray, station: str = "DUG") -> Any:
    tr = obspy.Trace(
        np.asarray(data, dtype=np.float64),
        header={
            "network": "US",
            "station": station,
            "location": "00",
            "channel": code,
            "sampling_rate": RATE,
            "starttime": START,
        },
    )
    tr.stats["back_azimuth"] = BACK_AZIMUTH
    tr.stats["rhyp"] = 120.0
    return tr


def _sensor(azimuths: dict[str, float], station: str = "DUG") -> Any:
    """Horizontals pointing where ``azimuths`` says, recording a known R and T."""
    radial, transverse = _truth()
    ba = np.radians(BACK_AZIMUTH)
    # The inverse of ObsPy's rotate_ne_rt, then a projection onto each azimuth.
    north = -radial * np.cos(ba) + transverse * np.sin(ba)
    east = -radial * np.sin(ba) - transverse * np.cos(ba)
    traces = []
    for code, azimuth in azimuths.items():
        a = np.radians(azimuth)
        traces.append(
            _horizontal(code, north * np.cos(a) + east * np.sin(a), station=station)
        )
    return obspy.Stream(traces)


def _inventory(azimuths: dict[str, float], station: str = "DUG") -> Any:
    channels = [
        Channel(
            code=code,
            location_code="00",
            latitude=40.0,
            longitude=-112.0,
            elevation=1500.0,
            depth=0.0,
            azimuth=azimuth,
            dip=0.0,
            sample_rate=RATE,
            start_date=obspy.UTCDateTime("2000-01-01"),
        )
        for code, azimuth in azimuths.items()
    ]
    site = Station(
        code=station,
        latitude=40.0,
        longitude=-112.0,
        elevation=1500.0,
        channels=channels,
        site=Site(name=station),
        creation_date=obspy.UTCDateTime("2000-01-01"),
    )
    return Inventory(networks=[Network(code="US", stations=[site])], source="test")


def _components(st: Any) -> dict[str, np.ndarray]:
    return {tr.stats.channel[-1]: tr.data for tr in st}


class TestItRecoversTheTruth:
    def test_north_and_east_by_code_alone(self) -> None:
        radial, transverse = _truth()
        got = _components(
            pre.to_radial_transverse(_sensor({"HHN": 0.0, "HHE": 90.0}), component="RT")
        )
        assert got["R"] == pytest.approx(radial)
        assert got["T"] == pytest.approx(transverse)

    def test_it_agrees_with_obspy_for_north_and_east(self) -> None:
        st = _sensor({"HHN": 0.0, "HHE": 90.0})
        ours = _components(pre.to_radial_transverse(st, component="RT"))
        theirs = st.copy()
        theirs.rotate("NE->RT", back_azimuth=BACK_AZIMUTH)
        assert ours["T"] == pytest.approx(theirs.select(channel="HHT")[0].data)
        assert ours["R"] == pytest.approx(theirs.select(channel="HHR")[0].data)

    def test_one_and_two_from_the_inventory(self) -> None:
        """What ObsPy's ->ZNE could do only with a vertical."""
        azimuths = {"HH1": 32.0, "HH2": 122.0}
        radial, transverse = _truth()
        got = _components(
            pre.to_radial_transverse(
                _sensor(azimuths), _inventory(azimuths), component="RT"
            )
        )
        assert got["R"] == pytest.approx(radial)
        assert got["T"] == pytest.approx(transverse)

    def test_a_misoriented_north_is_corrected_by_the_inventory(self) -> None:
        installed = {"HHN": 8.0, "HHE": 98.0}
        st = _sensor(installed)
        _, transverse = _truth()
        right = _components(pre.to_radial_transverse(st, _inventory(installed)))
        by_code = _components(pre.to_radial_transverse(st))
        assert right["T"] == pytest.approx(transverse)
        assert not np.allclose(by_code["T"], transverse)

    def test_non_orthogonal_horizontals(self) -> None:
        azimuths = {"HH1": 10.0, "HH2": 80.0}
        _, transverse = _truth()
        got = _components(
            pre.to_radial_transverse(_sensor(azimuths), _inventory(azimuths))
        )
        assert got["T"] == pytest.approx(transverse)


class TestWhatComesOut:
    def test_the_transverse_by_default(self) -> None:
        with config.using():
            out = pre.to_radial_transverse(_sensor({"HHN": 0.0, "HHE": 90.0}))
        assert [tr.stats.channel for tr in out] == ["HHT"]

    def test_the_configured_component(self) -> None:
        with config.using(windows={"component": "R"}):
            out = pre.to_radial_transverse(_sensor({"HHN": 0.0, "HHE": 90.0}))
        assert [tr.stats.channel for tr in out] == ["HHR"]

    def test_the_magna_study_keeps_the_transverse(self) -> None:
        with config.using(STUDY):
            out = pre.to_radial_transverse(_sensor({"HHN": 0.0, "HHE": 90.0}))
        assert [tr.stats.channel for tr in out] == ["HHT"]

    def test_an_unknown_component_is_refused(self) -> None:
        with pytest.raises(ValueError, match="component='Z'"):
            pre.to_radial_transverse(_sensor({"HHN": 0.0, "HHE": 90.0}), component="Z")

    def test_other_stats_survive(self) -> None:
        (tr,) = pre.to_radial_transverse(_sensor({"HHN": 0.0, "HHE": 90.0}))
        assert tr.stats["rhyp"] == 120.0
        assert tr.stats["back_azimuth"] == BACK_AZIMUTH
        assert tr.id == "US.DUG.00.HHT"

    def test_the_input_is_left_alone(self) -> None:
        st = _sensor({"HHN": 0.0, "HHE": 90.0})
        before = [tr.data.copy() for tr in st]
        pre.to_radial_transverse(st)
        assert all(np.array_equal(a, tr.data) for a, tr in zip(before, st, strict=True))

    def test_verticals_are_dropped(self) -> None:
        st = _sensor({"HHN": 0.0, "HHE": 90.0})
        st.append(_horizontal("HHZ", np.zeros(2000)))
        out = pre.to_radial_transverse(st, component="RT")
        assert sorted(tr.stats.channel for tr in out) == ["HHR", "HHT"]

    def test_stations_and_instruments_are_rotated_separately(self) -> None:
        st = _sensor({"HHN": 0.0, "HHE": 90.0}, station="DUG")
        st += _sensor({"HNN": 0.0, "HNE": 90.0}, station="DUG")
        st += _sensor({"HHN": 0.0, "HHE": 90.0}, station="NOQ")
        out = pre.to_radial_transverse(st)
        assert sorted(tr.id for tr in out) == [
            "US.DUG.00.HHT",
            "US.DUG.00.HNT",
            "US.NOQ.00.HHT",
        ]


class TestWhatItRefuses:
    def test_one_horizontal_is_left_out_and_named(self) -> None:
        st = _sensor({"HHN": 0.0, "HHE": 90.0})
        st.remove(st[1])
        with pytest.warns(UserWarning, match=r"US\.DUG\.00\.HH\?: 1 horizontal"):
            out = pre.to_radial_transverse(st)
        assert len(out) == 0

    def test_nearly_parallel_horizontals_are_left_out(self) -> None:
        azimuths = {"HH1": 0.0, "HH2": 20.0}
        with pytest.warns(UserWarning, match="within 30 degrees of parallel"):
            out = pre.to_radial_transverse(_sensor(azimuths), _inventory(azimuths))
        assert len(out) == 0

    def test_an_unknown_orientation_is_refused(self) -> None:
        with pytest.raises(ValueError, match="orientation is unknown"):
            pre.to_radial_transverse(_sensor({"HH1": 30.0, "HH2": 120.0}))

    def test_a_missing_back_azimuth_is_refused(self) -> None:
        st = _sensor({"HHN": 0.0, "HHE": 90.0})
        for tr in st:
            del tr.stats["back_azimuth"]
        with pytest.raises(ValueError, match="no back_azimuth"):
            pre.to_radial_transverse(st)

    def test_an_ambiguous_inventory_raises_no_rotation_warning(self) -> None:
        """Two epochs matching one channel is ObsPy's to report, not ours."""
        azimuths = {"HH1": 32.0, "HH2": 122.0}
        inventory = _inventory(azimuths)
        inventory += _inventory(azimuths)  # the same channels twice
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            (tr,) = pre.to_radial_transverse(_sensor(azimuths), inventory)
        _, transverse = _truth()
        assert tr.data == pytest.approx(transverse)

    def test_horizontals_of_different_lengths_are_cut_to_their_overlap(self) -> None:
        st = _sensor({"HHN": 0.0, "HHE": 90.0})
        st[1].data = st[1].data[100:]
        st[1].stats.starttime += 1.0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            (tr,) = pre.to_radial_transverse(st)
        assert tr.stats.starttime == START + 1.0
        assert tr.stats.npts == 1900


@pytest.mark.filterwarnings("ignore:Found more than one matching channel metadata")
def test_it_matches_obspy_on_the_shipped_event(pnr_stream) -> None:  # type: ignore[no-untyped-def]
    """Real response-corrected records, where the inventory has no azimuths."""
    import specmod.datasets as ds  # noqa: PLC0415

    st = pnr_stream()
    event = ds.PNR_2019
    paths = event.directory(Path(__file__).resolve().parents[1])
    inventory = obspy.read_inventory(str(paths.inventory))
    st = pre.with_distance(
        st,
        event.latitude,
        event.longitude,
        event.depth_km,
        obspy.UTCDateTime(event.origin),
        inventory=inventory,
        dtype="mseed",
    )
    ours = pre.to_radial_transverse(st, inventory, component="T")
    theirs = st.copy()
    theirs.rotate("NE->RT")
    theirs = theirs.select(channel="HHT")
    assert len(ours) == len(theirs) == 14
    for got in ours:
        want = theirs.select(id=got.id)[0]
        n = min(got.stats.npts, want.stats.npts)
        assert got.data[:n] == pytest.approx(want.data[:n], abs=1e-12)
