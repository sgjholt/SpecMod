"""The windowing functions read ``[windows]`` for every argument left unset.

Every value in ``[windows]`` used to reach the cut only if a script passed it
by hand, so a study file setting ``s_velocity = 3.4`` or ``noise_shift = 0.5``
changed nothing unless the caller also typed the number. The functions'
literal defaults were equal to the shipped configuration, which is why wiring
them moves no result for anyone running without a study file: the first class
below holds them to that.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

obspy = pytest.importorskip("obspy")

import specmod.preprocess as pre  # noqa: E402
from specmod import config  # noqa: E402
from tests.test_preprocess import _picked_stream, _picks_file  # noqa: E402

STUDY = Path(__file__).resolve().parents[1] / "studies" / "magna_2020_paper.toml"


def _stream(seconds: float = 60.0, rate: float = 100.0) -> Any:
    """One noisy trace with distance, origin and picks: P at 10 s, S at 20 s."""
    rng = np.random.default_rng(11)
    tr = obspy.Trace(
        rng.normal(0.0, 1.0, int(seconds * rate)),
        header={"sampling_rate": rate, "station": "TEST", "network": "XX"},
    )
    start = tr.stats.starttime
    tr.stats["otime"] = start
    tr.stats["repi"] = 59.0
    tr.stats["rhyp"] = 60.0
    tr.stats["p_time"] = start + 10.0
    tr.stats["s_time"] = start + 20.0
    return obspy.Stream([tr])


def _window(st: Any) -> tuple[Any, Any]:
    (tr,) = st
    return tr.stats["wstart"], tr.stats["wend"]


class TestShippedDefaultsAreUnchanged:
    """With no study file, every function cuts what its old literals cut."""

    def test_theoretical_picks(self) -> None:
        st, otime = _stream(), _stream()[0].stats["otime"]
        with config.using():
            got = pre.with_theoretical_picks(st, otime)
        old = pre.with_theoretical_picks(st, otime, p=5.9, s=2.9)
        assert got[0].stats["p_time"] == old[0].stats["p_time"]
        assert got[0].stats["s_time"] == old[0].stats["s_time"]

    def test_s_window(self) -> None:
        st = _stream()
        with config.using():
            got = pre.s_window(st)
        old = pre.s_window(
            st, rafp=0.8, tafs=20, time_after="absolute_time", refine_window=True
        )
        assert _window(got) == _window(old)

    def test_p_window(self) -> None:
        st = _stream()
        with config.using():
            got = pre.p_window(st)
        old = pre.p_window(st, bf=0, tafp=0.8, time_after="relative_time")
        assert _window(got) == _window(old)

    def test_noise_windows(self) -> None:
        st = _stream()
        sig = pre.s_window(st)
        with config.using():
            noise_p = pre.get_noise_p(st, sig)
            noise_s = pre.get_noise_s(st)
        assert _window(noise_p) == _window(pre.get_noise_p(st, sig, bshift=0.2))
        assert _window(noise_s) == _window(pre.get_noise_s(st, bf=1, bshift=0.2))

    def test_emergency_ratio(self, tmp_path: Path) -> None:
        picks = _picks_file(tmp_path, {"P": "00:00:10.0"})
        with config.using():
            got = pre.with_picks(_picked_stream(), picks)
        old = pre.with_picks(_picked_stream(), picks, emergency_ratio=1.7)
        assert got[0].stats["s_time"] == old[0].stats["s_time"]


class TestTheConfigurationIsRead:
    def test_s_velocity_sets_the_s_arrival(self) -> None:
        st = _stream()
        otime = st[0].stats["otime"]
        with config.using(windows={"p_velocity": 6.0, "s_velocity": 3.4}):
            got = pre.with_theoretical_picks(st, otime)
        assert got[0].stats["p_time"] - otime == pytest.approx(59.0 / 6.0)
        assert got[0].stats["s_time"] - otime == pytest.approx(59.0 / 3.4)

    def test_s_window_takes_start_length_and_mode(self) -> None:
        st = _stream()
        settings = {"s_start_ratio": 0.5, "s_length": 4.0, "refine": False}
        with config.using(windows=settings):
            start, end = _window(pre.s_window(st))
        p_time = st[0].stats["p_time"]
        assert start - p_time == pytest.approx(5.0)  # half of the 10 s P-S time
        assert end - start == pytest.approx(4.0)

        with config.using(windows={**settings, "s_length_mode": "relative_ps"}):
            start, end = _window(pre.s_window(st))
        assert end - start == pytest.approx(40.0)  # 4 P-S times of 10 s

    def test_station_shifts_reach_the_s_window(self) -> None:
        st = _stream()
        base = {"refine": False}
        with config.using(windows=base):
            plain, _ = _window(pre.s_window(st))
        with config.using(windows={**base, "station_shifts": {"TEST": 1.5}}):
            shifted, _ = _window(pre.s_window(st))
        assert shifted - plain == pytest.approx(1.5)

    def test_noise_shift_and_length(self) -> None:
        st = _stream()
        sig = pre.s_window(st)
        p_time = st[0].stats["p_time"]
        with config.using(windows={"noise_shift": 0.5, "noise_length": 3.0}):
            _, end_p = _window(pre.get_noise_p(st, sig))
            start_s, end_s = _window(pre.get_noise_s(st))
        assert p_time - end_p == pytest.approx(0.5)
        assert p_time - end_s == pytest.approx(0.5)
        assert end_s - start_s == pytest.approx(3.0)

    def test_p_window_takes_before_length_and_mode(self) -> None:
        st = _stream()
        settings = {"p_before": 1.0, "p_length": 2.0, "p_length_mode": "absolute_time"}
        with config.using(windows=settings):
            start, end = _window(pre.p_window(st))
        assert st[0].stats["p_time"] - start == pytest.approx(1.0)
        assert end - start == pytest.approx(2.0)

    def test_emergency_ratio(self, tmp_path: Path) -> None:
        picks = _picks_file(tmp_path, {"P": "00:00:10.0"})
        with config.using(windows={"emergency_ratio": 2.0}):
            st = pre.with_picks(_picked_stream(), picks)
        # S = P + (P - otime) * ratio = 10 + 10 * 2 = 30 s after the origin.
        assert st[0].stats["s_time"] - st[0].stats.starttime == pytest.approx(30.0)

    def test_arrival_distance_chooses_the_distance_arrivals_are_timed_over(
        self,
    ) -> None:
        st = _stream()
        otime = st[0].stats["otime"]
        with config.using():
            epicentral = pre.with_theoretical_picks(st, otime)
        with config.using(windows={"arrival_distance": "rhyp"}):
            hypocentral = pre.with_theoretical_picks(st, otime)
        assert epicentral[0].stats["s_time"] - otime == pytest.approx(59.0 / 2.9)
        assert hypocentral[0].stats["s_time"] - otime == pytest.approx(60.0 / 2.9)

    def test_the_geometry_measure_does_not_move_arrivals(self) -> None:
        """Weighting and arrivals are separate settings, so one cannot drag the
        other: a study weighting hypocentrally still times arrivals over the
        distance it asked for."""
        st = _stream()
        otime = st[0].stats["otime"]
        with config.using(geometry={"distance_measure": "rhyp"}):
            got = pre.with_theoretical_picks(st, otime)
        assert got[0].stats["s_time"] - otime == pytest.approx(59.0 / 2.9)

    def test_an_argument_still_wins(self) -> None:
        st = _stream()
        otime = st[0].stats["otime"]
        with config.using(windows={"s_velocity": 3.4}):
            got = pre.with_theoretical_picks(st, otime, s=2.0)
        assert got[0].stats["s_time"] - otime == pytest.approx(59.0 / 2.0)

    def test_the_magna_study_cuts_with_its_published_values(self) -> None:
        st = _stream()
        otime = st[0].stats["otime"]
        with config.using(STUDY):
            picked = pre.with_theoretical_picks(st, otime)
            sig = pre.s_window(picked)
            _, noise_end = _window(pre.get_noise_p(picked, sig))
        # Hypocentral (60 km): the paper timed arrivals over rhyp.
        assert picked[0].stats["s_time"] - otime == pytest.approx(60.0 / 3.4)
        # To within a sample: the trim snaps the window end onto the 100 Hz grid.
        assert picked[0].stats["p_time"] - noise_end == pytest.approx(0.5, abs=0.01)


class TestRefinePercentiles:
    """The percentiles reach :func:`signal_intensity`, which they never did."""

    @staticmethod
    def _offsets(st: Any, pctls: tuple[float, float]) -> tuple[float, float]:
        """Where the refined window should land, from the unrefined cut."""
        unrefined = pre.s_window(st, refine_window=False)
        start, _ = _window(unrefined)
        lo, hi = pre.signal_intensity(unrefined[0], pctls)
        return start + lo, start + hi

    def test_the_argument_reaches_the_s_window(self) -> None:
        st = _stream()
        with config.using():
            got = _window(pre.s_window(st, refine_percentiles=(10.0, 90.0)))
            want = self._offsets(st, (10.0, 90.0))
        assert got == want

    def test_the_configured_value_reaches_the_s_window(self) -> None:
        st = _stream()
        with config.using(windows={"refine_percentiles": [10.0, 90.0]}):
            got = _window(pre.s_window(st))
            want = self._offsets(st, (10.0, 90.0))
        assert got == want
        with config.using():
            assert _window(pre.s_window(st)) != got

    def test_the_p_window_takes_them_too(self) -> None:
        st = _stream()
        with config.using(windows={"refine_percentiles": [10.0, 90.0]}):
            narrow = _window(pre.p_window(st, refine_window=True))
        with config.using():
            wide = _window(pre.p_window(st, refine_window=True))
        assert narrow[0] > wide[0]
        assert narrow[1] < wide[1]
