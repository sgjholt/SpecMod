"""The three-band SNR gate: ``[snr] assert_bandwidths`` with ``[snr] bands``.

The published Magna run kept a spectrum only if its signal-to-noise ratio was
above 3 in each of 2-4, 4-6 and 6-8 Hz. The setting existed in the
configuration for that purpose and was read by nothing, so a study file that
asked for the gate got none. These tests pin the gate itself, the measurement
it uses, and the wiring from the configuration to it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from specmod import config
from specmod.core import Spectrum
from specmod.core.collection import SpectrumPair, SpectrumSet, band_snr
from specmod.pipeline import _compare_settings

BANDS = ((2.0, 4.0), (4.0, 6.0), (6.0, 8.0))


def _spectrum(freq: np.ndarray, amp: np.ndarray) -> Spectrum:
    return Spectrum(
        freq=freq,
        amp=amp,
        motion="velocity",
        kind="magnitude",
        duration=20.0,
        sampling_rate=100.0,
    )


def _pair_inputs(noise_lift: float = 1.0) -> tuple[Spectrum, Spectrum]:
    """A signal 10x its noise everywhere except 6-8 Hz, where the noise is lifted.

    Below the 1.0 default the noise is lifted nowhere, so every band passes.
    """
    freq = np.linspace(0.05, 50.0, 1000)
    signal = np.full(freq.size, 10.0)
    noise = np.ones(freq.size)
    noise[(freq >= 6.0) & (freq < 8.0)] *= noise_lift
    return _spectrum(freq, signal), _spectrum(freq, noise)


def _compare(noise_lift: float = 1.0, **settings: object) -> SpectrumPair:
    signal, noise = _pair_inputs(noise_lift)
    return SpectrumPair.compare(
        signal,
        noise,
        threshold=3.0,
        rotate_noise=False,
        scale_parseval=False,
        resolution_floor=False,
        **settings,  # type: ignore[arg-type]
    )


class TestBandSnr:
    def test_it_is_the_ratio_of_mean_unbinned_amplitudes(self) -> None:
        """What 0.1.1's ``__assert_bandwidths_test`` computed, line for line."""
        rng = np.random.default_rng(3)
        freq = np.linspace(0.05, 50.0, 1000)
        signal = rng.uniform(1.0, 20.0, freq.size)
        noise = rng.uniform(0.5, 5.0, freq.size)

        for low, high in BANDS:
            inds = np.where((freq >= low) & (freq < high))[0]
            legacy = np.mean(signal[inds]) / np.mean(noise[inds])
            assert band_snr(freq, signal, noise, low, high) == pytest.approx(legacy)

    def test_it_is_not_the_mean_of_the_ratio(self) -> None:
        """Ratio of means and mean of ratios differ, and the gate uses the first."""
        freq = np.array([2.0, 3.0])
        signal = np.array([1.0, 9.0])
        noise = np.array([1.0, 1.0 / 3.0])
        # means: 5 / (2/3) = 7.5. Per-frequency ratios 1 and 27 average to 14.
        assert band_snr(freq, signal, noise, 2.0, 4.0) == pytest.approx(7.5)

    def test_the_band_is_half_open(self) -> None:
        freq = np.array([2.0, 4.0])
        signal = np.array([10.0, 0.0])
        noise = np.array([1.0, 1.0])
        assert band_snr(freq, signal, noise, 2.0, 4.0) == pytest.approx(10.0)

    def test_a_band_with_no_frequencies_is_nan(self) -> None:
        freq = np.array([1.0, 10.0])
        ones = np.ones(2)
        assert np.isnan(band_snr(freq, ones, ones, 2.0, 4.0))


class TestTheGate:
    def test_off_by_default_and_leaves_nothing_in_meta(self) -> None:
        pair = _compare(noise_lift=8.0)
        assert pair.passes
        assert "failed_bands" not in pair.meta
        assert "required_band_snr" not in pair.meta
        assert pair.meta[SpectrumPair.SETTINGS_KEY]["require_bands"] is None

    def test_a_pair_passing_every_band_keeps_the_band_it_found(self) -> None:
        ungated = _compare()
        gated = _compare(require_bands=BANDS)
        assert gated.passes
        assert gated.band == ungated.band
        assert gated.meta["failed_bands"] == []
        recorded = gated.meta["required_band_snr"]
        assert [r[:2] for r in recorded] == [list(b) for b in BANDS]
        assert all(r[2] == pytest.approx(10.0) for r in recorded)

    def test_one_band_below_the_threshold_rejects_the_pair(self) -> None:
        """10/8 = 1.25 in 6-8 Hz: below 3, so the pair goes, whatever its band."""
        ungated = _compare(noise_lift=8.0)
        assert ungated.passes  # the selector alone would have kept it

        gated = _compare(noise_lift=8.0, require_bands=BANDS)
        assert gated.band is None
        assert not gated.passes
        assert gated.meta["failed_bands"] == [[6.0, 8.0]]
        assert gated.meta["required_band_snr"][2][2] == pytest.approx(1.25)

    def test_exactly_the_threshold_passes(self) -> None:
        """'Greater than 3' in the paper, ``>=`` here and in 0.1.1 (``< tol`` fails)."""
        gated = _compare(noise_lift=10.0 / 3.0, require_bands=BANDS)
        assert gated.passes

    def test_a_band_outside_the_record_fails(self) -> None:
        gated = _compare(require_bands=[(60.0, 70.0)])
        assert not gated.passes
        assert gated.meta["failed_bands"] == [[60.0, 70.0]]

    def test_the_settings_record_the_gate_so_a_replay_applies_it(self) -> None:
        gated = _compare(noise_lift=8.0, require_bands=BANDS)
        assert gated.meta[SpectrumPair.SETTINGS_KEY]["require_bands"] == [
            list(b) for b in BANDS
        ]
        replayed = gated.to_motion("displacement")
        assert not replayed.passes
        assert replayed.meta["failed_bands"] == [[6.0, 8.0]]

    def test_rejected_pairs_are_not_passed_on(self) -> None:
        good = _compare(require_bands=BANDS)
        bad = _compare(noise_lift=8.0, require_bands=BANDS)
        spectra = SpectrumSet(pairs={"good": good, "bad": bad}, event="e")
        assert spectra.passing().ids() == ["good"]

    def test_a_gated_pair_survives_a_save_and_reload(self, tmp_path: Path) -> None:
        io = pytest.importorskip("specmod.io")
        pytest.importorskip("h5py")
        bad = _compare(noise_lift=8.0, require_bands=BANDS)
        path = io.save(tmp_path / "gated.h5", SpectrumSet(pairs={"bad": bad}))
        back = io.load(path)["bad"]
        assert not back.passes
        assert back.meta["failed_bands"] == [[6.0, 8.0]]


class TestTheMeasurementIsAChoice:
    """``band_snr_method``: the ratio of unbinned means, or of the binned spectra.

    One narrow noise spike in 2-4 Hz separates them. The arithmetic mean of the
    unbinned noise carries the spike at full weight; a log bin holds a
    geometric mean, which damps it, and that bin is one of many in the band.
    """

    @staticmethod
    def _spiked(method: str) -> SpectrumPair:
        freq = np.linspace(0.05, 50.0, 1000)
        signal = np.full(freq.size, 10.0)
        noise = np.ones(freq.size)
        noise[np.argmin(np.abs(freq - 3.0))] = 100.0
        return SpectrumPair.compare(
            _spectrum(freq, signal),
            _spectrum(freq, noise),
            threshold=3.0,
            rotate_noise=False,
            scale_parseval=False,
            resolution_floor=False,
            require_bands=[(2.0, 4.0)],
            band_snr_method=method,
        )

    def test_unbinned_is_the_default(self) -> None:
        signal, noise = _pair_inputs()
        pair = SpectrumPair.compare(signal, noise, require_bands=BANDS)
        settings = pair.meta[SpectrumPair.SETTINGS_KEY]
        assert settings["band_snr_method"] == "unbinned"

    def test_each_method_measures_its_own_spectra(self) -> None:
        unbinned = self._spiked("unbinned")
        binned = self._spiked("binned")
        want_unbinned = band_snr(
            unbinned.signal.freq, unbinned.signal.amp, unbinned.noise.amp, 2.0, 4.0
        )
        want_binned = band_snr(
            binned.binned_signal.freq,
            binned.binned_signal.amp,
            binned.binned_noise.amp,
            2.0,
            4.0,
        )
        assert unbinned.meta["required_band_snr"][0][2] == pytest.approx(want_unbinned)
        assert binned.meta["required_band_snr"][0][2] == pytest.approx(want_binned)

    def test_they_can_disagree_about_a_pair(self) -> None:
        unbinned = self._spiked("unbinned")
        binned = self._spiked("binned")
        unbinned_ratio = unbinned.meta["required_band_snr"][0][2]
        binned_ratio = binned.meta["required_band_snr"][0][2]
        assert unbinned_ratio < 3.0 < binned_ratio
        assert not unbinned.passes
        assert binned.passes

    def test_the_choice_is_recorded_and_replayed(self) -> None:
        binned = self._spiked("binned")
        assert binned.meta[SpectrumPair.SETTINGS_KEY]["band_snr_method"] == "binned"
        replayed = binned.to_motion("displacement").meta[SpectrumPair.SETTINGS_KEY]
        assert replayed["band_snr_method"] == "binned"

    def test_an_unknown_method_is_refused(self) -> None:
        signal, noise = _pair_inputs()
        with pytest.raises(ValueError, match="band_snr_method='median'"):
            SpectrumPair.compare(signal, noise, band_snr_method="median")


class TestTheConfigurationReachesIt:
    def test_off_unless_assert_bandwidths_is_set(self) -> None:
        with config.using():
            assert _compare_settings()["require_bands"] is None

    def test_on_it_passes_the_configured_bands(self) -> None:
        with config.using(snr={"assert_bandwidths": True, "bands": [[1.0, 2.0]]}):
            assert _compare_settings()["require_bands"] == ((1.0, 2.0),)

    def test_the_magna_study_turns_it_on_with_the_published_bands(self) -> None:
        study = Path(__file__).resolve().parents[1] / "studies"
        with config.using(study / "magna_2020_paper.toml"):
            settings = _compare_settings()
        assert settings["require_bands"] == BANDS
        assert settings["band_snr_method"] == "unbinned"  # as 0.1.1 measured it

    def test_the_method_comes_from_the_configuration(self) -> None:
        with config.using():
            assert _compare_settings()["band_snr_method"] == "unbinned"
        with config.using(snr={"band_snr_method": "binned"}):
            assert _compare_settings()["band_snr_method"] == "binned"
