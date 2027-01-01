"""Event Mw as the Magna paper computes it: median, corrected, with its spread.

``event_magnitude`` followed Holt (2019): the mean of station Mw after a
2.5-sigma rejection, from three stations or more. The Magna paper takes the
median of station Mw over every station, after a station correction, and
reports the standard deviation and standard error beside it; its catalogue
includes events from one station. These tests pin that path, the pieces it
needs (a ``log10`` G(R) table and a layered medium), and that the Holt (2019)
default is unchanged.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest

from specmod.magnitude import (
    LayeredMedium,
    MediumConstants,
    event_magnitude,
    moment_magnitude,
    seismic_moment,
    station_moments,
)
from specmod.spreading import PowerLaw, Tabulated

#: Five channels at five distances. The plateaus are set so the uncorrected
#: station Mw are spread enough to tell a mean from a median.
IDS = ("UU.AAA..HHT", "UU.BBB..HHT", "UU.COY..HNT", "UU.DDD..HHT", "UU.EEE..HHT")
DISTANCES = (10.0, 20.0, 40.0, 80.0, 160.0)
LLPSP = (-6.0, -6.3, -6.5, -6.7, -6.0)


def _staged(
    ids: tuple[str, ...] = IDS,
    llpsp: tuple[float, ...] = LLPSP,
    distances: tuple[float, ...] = DISTANCES,
) -> Any:
    table = pd.DataFrame({"id": ids, "llpsp": llpsp, "rhyp": distances})
    return SimpleNamespace(table=table, contributing=())


def _station_mw(**kwargs: Any) -> np.ndarray:
    m0 = seismic_moment(
        np.power(10.0, np.asarray(LLPSP)), np.asarray(DISTANCES), **kwargs
    )
    return moment_magnitude(m0)


class TestTheStatistic:
    def test_the_default_is_still_the_holt_2019_mean(self) -> None:
        event = event_magnitude(_staged())
        assert event.statistic == "mean"
        assert event.value == pytest.approx(float(np.mean(_station_mw())))

    def test_median(self) -> None:
        event = event_magnitude(_staged(), statistic="median", outlier_sigma=0)
        assert event.statistic == "median"
        assert event.value == pytest.approx(float(np.median(_station_mw())))
        assert event.value != pytest.approx(float(np.mean(_station_mw())))

    def test_the_moment_follows_the_reported_value(self) -> None:
        event = event_magnitude(_staged(), statistic="median", outlier_sigma=0)
        assert moment_magnitude(event.m0) == pytest.approx(event.value)

    def test_an_unknown_statistic_is_refused(self) -> None:
        with pytest.raises(ValueError, match="statistic='mode'"):
            event_magnitude(_staged(), statistic="mode")  # type: ignore[arg-type]


class TestTheSpread:
    def test_std_is_the_sample_deviation_and_std_err_divides_by_root_n(self) -> None:
        event = event_magnitude(_staged(), statistic="median", outlier_sigma=0)
        values = _station_mw()
        assert event.std == pytest.approx(float(np.std(values, ddof=1)))
        assert event.std_err == pytest.approx(event.std / math.sqrt(values.size))

    def test_one_station_gives_a_value_and_no_spread(self) -> None:
        """As the Magna catalogue reports it: a magnitude, blank uncertainties."""
        event = event_magnitude(
            _staged(IDS[:1], LLPSP[:1], DISTANCES[:1]),
            statistic="median",
            outlier_sigma=0,
            min_stations=1,
        )
        assert event.value == pytest.approx(float(_station_mw()[0]))
        assert math.isnan(event.std)
        assert math.isnan(event.std_err)

    def test_no_stations_is_refused_whatever_the_floor(self) -> None:
        empty = _staged((), (), ())
        with pytest.raises(ValueError, match="0 station magnitude"):
            event_magnitude(empty, min_stations=0)


class TestStationCorrections:
    CORRECTIONS: ClassVar[dict[str, float]] = {
        "AAA": 0.3,
        "BBB": -0.2,
        "COY/UT01": 0.15,
        "DDD": 0.0,
        "EEE": -0.4,
    }

    def test_a_correction_lowers_log10_m0_by_itself(self) -> None:
        plain = station_moments(_staged().table, spreading=PowerLaw())
        corrected = station_moments(
            _staged().table, spreading=PowerLaw(), station_corrections=self.CORRECTIONS
        )
        shift = np.log10(plain["m0"]) - np.log10(corrected["m0"])
        assert shift.to_numpy() == pytest.approx([0.3, -0.2, 0.15, 0.0, -0.4])
        assert corrected["station_correction"].to_numpy() == pytest.approx(
            [0.3, -0.2, 0.15, 0.0, -0.4]
        )

    def test_a_shared_key_reaches_either_station(self) -> None:
        table = _staged(("UU.UT01..HHT",), (-6.0,), (10.0,)).table
        out = station_moments(table, station_corrections={"COY/UT01": 0.15})
        assert out["station_correction"].iloc[0] == pytest.approx(0.15)

    def test_the_event_median_is_of_the_corrected_values(self) -> None:
        event = event_magnitude(
            _staged(),
            statistic="median",
            outlier_sigma=0,
            min_stations=1,
            station_corrections=self.CORRECTIONS,
        )
        corrected = _station_mw() - (2.0 / 3.0) * np.array([0.3, -0.2, 0.15, 0.0, -0.4])
        assert event.value == pytest.approx(float(np.median(corrected)))
        assert event.station_corrected

    def test_a_station_without_a_correction_is_left_out_and_named(self) -> None:
        partial = {k: v for k, v in self.CORRECTIONS.items() if k != "DDD"}
        event = event_magnitude(
            _staged(), statistic="median", outlier_sigma=0, station_corrections=partial
        )
        assert "UU.DDD..HHT" not in event.stations
        assert event.excluded["UU.DDD..HHT"] == "no station correction for DDD"
        assert len(event.stations) == 4

    def test_a_network_and_station_key_keeps_two_networks_apart(self) -> None:
        """RA.S01 and RC.S01 share a station code but are two stations: keyed as
        NET.STA, each takes its own correction; a trace with no NET.STA key falls
        back to one keyed by the code alone."""
        table = _staged(
            ("RA.S01..HHZ", "RC.S01..HHZ", "RB.S02..HHZ"),
            (-6.0, -6.0, -6.0),
            (10.0, 10.0, 10.0),
        ).table
        out = station_moments(
            table, station_corrections={"RA.S01": 0.1, "RC.S01": -0.2, "S02": 0.05}
        )
        assert out["station_correction"].to_numpy() == pytest.approx([0.1, -0.2, 0.05])

    def test_two_corrections_for_one_station_are_refused(self) -> None:
        with pytest.raises(ValueError, match="'COY' has two corrections"):
            station_moments(
                _staged().table, station_corrections={"COY": 0.1, "COY/UT01": 0.2}
            )

    def test_without_corrections_nothing_changes(self) -> None:
        plain = event_magnitude(_staged())
        assert not plain.station_corrected
        assert "station_correction" not in station_moments(_staged().table).columns


class TestTabulatedFromLog10:
    #: The first nodes of the Magna paper's DistanceCorrection.csv (Table S3).
    NODES: ClassVar[tuple[float, ...]] = (1.0, 5.5, 8.0, 10.0, 13.0)
    LOG10_G: ClassVar[tuple[float, ...]] = (0.009, -0.437, -0.538, -0.718, -0.905)

    def test_it_recovers_the_published_nodes(self) -> None:
        model = Tabulated.from_log10(self.NODES, self.LOG10_G)
        assert np.log10(model(np.asarray(self.NODES))) == pytest.approx(self.LOG10_G)

    def test_it_interpolates_in_log_log_between_nodes(self) -> None:
        model = Tabulated.from_log10(self.NODES, self.LOG10_G)
        between = math.sqrt(8.0 * 10.0)  # midway in log distance
        assert np.log10(model(between)) == pytest.approx((-0.538 - 0.718) / 2)

    def test_it_drives_a_moment(self) -> None:
        model = Tabulated.from_log10(self.NODES, self.LOG10_G)
        m0 = seismic_moment([1e-6], [10.0], spreading=model)
        expected = seismic_moment([1e-6 / 10 ** (-0.718)], [1.0], spreading=PowerLaw())
        assert m0 == pytest.approx(expected)


class TestLayeredMedium:
    MODEL: ClassVar[LayeredMedium] = LayeredMedium(
        tops_km=(0.0, 1.5, 9.0, 20.0),
        velocity=(2000.0, 3000.0, 3500.0, 3900.0),
        density=(2300.0, 2600.0, 2750.0, 2900.0),
    )

    def test_a_depth_takes_its_layer(self) -> None:
        assert self.MODEL.at(11.9) == MediumConstants(density=2750.0, velocity=3500.0)

    def test_a_depth_on_a_top_takes_the_layer_below(self) -> None:
        assert self.MODEL.at(9.0).velocity == 3500.0

    def test_the_last_layer_continues_downward(self) -> None:
        assert self.MODEL.at(60.0).velocity == 3900.0

    def test_the_other_constants_can_be_set(self) -> None:
        medium = self.MODEL.at(5.0, radiation_pattern=0.6)
        assert medium.radiation_pattern == 0.6
        assert medium.velocity == 3000.0

    def test_layers_must_be_complete_and_ordered(self) -> None:
        with pytest.raises(ValueError, match="each layer needs one of each"):
            LayeredMedium(tops_km=(0.0, 1.0), velocity=(3000.0,), density=(2600.0,))
        with pytest.raises(ValueError, match="must increase"):
            LayeredMedium(
                tops_km=(0.0, 2.0, 1.0),
                velocity=(1.0e3, 2.0e3, 3.0e3),
                density=(2.0e3, 2.0e3, 2.0e3),
            )
        with pytest.raises(ValueError, match="start it at 0 km"):
            LayeredMedium(tops_km=(1.0,), velocity=(3000.0,), density=(2600.0,))

    def test_a_velocity_in_km_per_second_is_refused_per_layer(self) -> None:
        with pytest.raises(ValueError, match="looks like km/s"):
            LayeredMedium(tops_km=(0.0,), velocity=(3.5,), density=(2700.0,))

    def test_it_feeds_an_event_magnitude(self) -> None:
        deep = event_magnitude(_staged(), constants=self.MODEL.at(25.0))
        shallow = event_magnitude(_staged(), constants=self.MODEL.at(5.0))
        # Mw moves with log10(rho beta^3) by 2/3 of it.
        ratio = (2900.0 * 3900.0**3) / (2600.0 * 3000.0**3)
        assert deep.value - shallow.value == pytest.approx((2 / 3) * math.log10(ratio))
