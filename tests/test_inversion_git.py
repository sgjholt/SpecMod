"""The generalised inversion: source, path and site spectra at each frequency.

The model at each frequency f is

    log10 A_ij(f) = log10 E_i(f) + log10 P(R_ij, f) + log10 Z_j(f)

with the path P non-parametric (values at distance nodes, smoothed) and
P(R_ref, f) = 1, and a site reference fixing the level between E and Z. The
tables come from specmod.inversion.synthetic: a local network (25 stations,
80 events of Mw 1.5 to 3.5, 5 to 115 km, 0.5 to 25 Hz) and a regional one
(60 stations, 60 events of Mw 3 to 5.5, 7 to 1,600 km, 0.2 to 10 Hz), with
Brune source spectra, G(R) joined power laws, Q(f) = Q0 f^eta, site
responses with a level, a slope and a kappa, noise 0.1 in log10, and records
dropped where the signal is within a factor 3 of the noise. Three rock
stations per network have known responses.

The tests check what a spectral Mw study needs back: Mw and fc with error
bars that cover their errors, and the path and site terms. Thresholds sit
about twice above what seed 0 gave.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("jax", reason="optional extra: specmod[inversion]")
pytest.importorskip("pyproj", reason="optional extra: specmod[inversion]")

from specmod.inversion import Problem, Projection, RegularGrid, Term, hard
from specmod.inversion.field import geodesic_paths
from specmod.inversion.git import (
    fit_attenuation,
    fit_sources,
    git_problem,
    invert_git,
)
from specmod.inversion.plateau import _log10_conversion
from specmod.inversion.synthetic import (
    SyntheticSpectra,
    local_spectra,
    regional_spectra,
)
from specmod.magnitude import LayeredMedium, source_constants


def _spreading(case: SyntheticSpectra):  # type: ignore[no-untyped-def]
    """The case's true G(R), for the moment at the reference distance."""
    return lambda r: 10 ** case.log10_g(np.asarray(r))


def _mw_fc_errors(fit, case: SyntheticSpectra) -> pd.DataFrame:  # type: ignore[no-untyped-def]
    both = fit.table.merge(case.events, on="event", suffixes=("", "_true"))
    log_fc = np.log10(both["fc"] / both["fc_true"])
    return pd.DataFrame(
        {
            "mw": both["mw"] - both["mw_true"],
            "mw_z": (both["mw"] - both["mw_true"]) / both["mw_stderr"],
            "log_fc": log_fc,
            "log_fc_z": log_fc / (both["fc_stderr"] / both["fc"] / np.log(10)),
            "calibrated": both.get("mw_calibrated", both["mw"]) - both["mw_true"],
        }
    )


@pytest.fixture(scope="module")
def local():  # type: ignore[no-untyped-def]
    case = local_spectra(0)
    result = invert_git(case.table, site_reference=case.reference_sites())
    attenuation = fit_attenuation(
        result, velocity_km_s=case.velocity_km_s, hinges_km=[40.0, 70.0]
    )
    sources = fit_sources(
        result,
        spreading=_spreading(case),
        known_mw=case.known_mw,
        attenuation=attenuation,
    )
    return case, result, attenuation, sources


@pytest.fixture(scope="module")
def regional():  # type: ignore[no-untyped-def]
    case = regional_spectra(0)
    result = invert_git(case.table, site_reference=case.reference_sites())
    attenuation = fit_attenuation(
        result, velocity_km_s=case.velocity_km_s, hinges_km=[100.0]
    )
    sources = fit_sources(
        result,
        spreading=_spreading(case),
        known_mw=case.known_mw,
        attenuation=attenuation,
    )
    return case, result, attenuation, sources


class TestLocalNetwork:
    """Rock stations LA.S01 to LA.S03 as the site reference, their responses
    known."""

    def test_every_frequency_is_solved_to_the_noise(self, local) -> None:  # type: ignore[no-untyped-def]
        """All 14 frequencies solved, each misfit within 15% of the 0.1 noise
        (0.093 to 0.098 measured)."""
        _, result, *_ = local
        assert (result.frequencies["status"] == "solved").all()
        assert result.frequencies["misfit"].between(0.085, 0.115).all()

    def test_the_two_references_hold(self, local) -> None:  # type: ignore[no-untyped-def]
        """At every frequency the path is exactly 0 in log10 at the reference
        distance, and the reference stations' terms average their known
        responses."""
        case, result, *_ = local
        at_reference = result.paths[
            np.isclose(result.paths["distance_km"], result.reference_km)
        ]
        assert at_reference["log10_p"].abs().max() < 1e-12
        known = case.reference_sites()
        for f, rows in result.sites.groupby("frequency"):
            chosen = rows[rows["station"].isin(known)]
            offset = chosen["log10_z"] - [known[s](f) for s in chosen["station"]]
            assert abs(offset.mean()) < 1e-10

    def test_path_and_sites_come_back(self, local) -> None:  # type: ignore[no-untyped-def]
        """The path within 0.08 rms of the truth relative to the reference
        distance (0.024 measured), the site responses within 0.03 (0.015)."""
        case, result, *_ = local
        paths = result.paths[result.paths["covered"] & (result.paths["stderr"] > 0)]
        truth = case.true_path(paths["distance_km"], paths["frequency"])
        truth = truth - case.true_path(result.reference_km, paths["frequency"])
        assert np.sqrt(np.mean((paths["log10_p"] - truth) ** 2)) < 0.08
        sites = result.sites
        true_sites = [
            case.true_site(s, f)
            for s, f in zip(sites["station"], sites["frequency"], strict=True)
        ]
        assert np.sqrt(np.mean((sites["log10_z"] - true_sites) ** 2)) < 0.03

    def test_mw_and_fc_come_back_within_their_errors(self, local) -> None:  # type: ignore[no-untyped-def]
        """Brune fits to the source spectra give Mw within 0.02 rms (0.011) and
        fc within 0.09 in log10 (0.026). The errors over their standard errors
        spread by 0.79 and 0.80: the error bars cover the errors, a little
        wide."""
        case, *_, sources = local
        errors = _mw_fc_errors(sources, case)
        assert np.sqrt(np.mean(errors["mw"] ** 2)) < 0.02
        assert np.sqrt(np.mean(errors["log_fc"] ** 2)) < 0.09
        assert 0.3 < errors["mw_z"].std() < 1.5
        assert 0.3 < errors["log_fc_z"].std() < 1.5


class TestRegionalNetwork:
    """Rock stations RA.S01 to RA.S03 as the site reference."""

    def test_every_frequency_is_solved_to_the_noise(self, regional) -> None:  # type: ignore[no-untyped-def]
        _, result, *_ = regional
        assert (result.frequencies["status"] == "solved").all()
        assert result.frequencies["misfit"].between(0.085, 0.115).all()

    def test_path_comes_back_to_1600_km(self, regional) -> None:  # type: ignore[no-untyped-def]
        """The path within 0.13 rms (0.063 measured) over 7 to 1,600 km."""
        case, result, *_ = regional
        paths = result.paths[result.paths["covered"] & (result.paths["stderr"] > 0)]
        truth = case.true_path(paths["distance_km"], paths["frequency"])
        truth = truth - case.true_path(result.reference_km, paths["frequency"])
        assert np.sqrt(np.mean((paths["log10_p"] - truth) ** 2)) < 0.13

    def test_mw_and_fc_come_back(self, regional) -> None:  # type: ignore[no-untyped-def]
        """Mw within 0.045 rms (0.015, biased -0.014) and fc within 0.1 in log10
        (0.009); the errors over their standard errors spread by 1.26 and
        0.93."""
        case, *_, sources = regional
        errors = _mw_fc_errors(sources, case)
        assert np.sqrt(np.mean(errors["mw"] ** 2)) < 0.045
        assert np.sqrt(np.mean(errors["log_fc"] ** 2)) < 0.1
        assert 0.3 < errors["mw_z"].std() < 1.5

    def test_known_mw_takes_out_the_level_offset(self, regional) -> None:  # type: ignore[no-untyped-def]
        """The eight known events put the fitted log10 M0 0.024 low; shifted by
        that, the Mw bias falls from -0.014 to +0.002. Under 0.01 here."""
        case, *_, sources = regional
        errors = _mw_fc_errors(sources, case)
        assert sources.known == 8
        assert sources.offset > 0
        assert abs(errors["calibrated"].mean()) < 0.01
        assert abs(errors["calibrated"].mean()) < abs(errors["mw"].mean())

    def test_q_comes_back_above_1_hz(self, regional) -> None:  # type: ignore[no-untyped-def]
        """Q(f) = 300 f^0.5 from the path terms, with G(R) as power laws joined
        at 100 km: within 25% at 1 Hz and above (9 to 19% high measured).
        Below 1 Hz, over these distances, G and Q trade off and Q comes out up
        to 1.6 times too high."""
        case, _, attenuation, _ = regional
        rows = attenuation.quality[attenuation.quality["frequency"] >= 1.0]
        ratio = rows["q"] / case.quality(rows["frequency"])
        assert ratio.between(0.75, 1.25).all()


class TestSiteReference:
    """What fixes the level between source and site, and what reaches the
    source spectra from it."""

    @pytest.fixture(scope="class")
    def summed(self, local):  # type: ignore[no-untyped-def]
        case, reference_result, *_ = local
        return case, invert_git(
            case.table, site_reference="sum", smoothing=reference_result.smoothing
        )

    def test_sum_to_zero_puts_the_mean_kappa_into_fc(self, summed) -> None:  # type: ignore[no-untyped-def]
        """With the site terms summing to zero, the mean site response goes into
        every source spectrum. Its kappa (0.024 s on average here) steepens
        them: without the shared correction, fc comes out 0.39 low in log10.
        Recorded: more than 0.25 low."""
        case, result = summed
        assert set(result.site_reference.values()) == {"mean of all 25 site terms = 0"}
        fit = fit_sources(result, spreading=_spreading(case), correction=False)
        assert fit.correction is None
        errors = _mw_fc_errors(fit, case)
        assert errors["log_fc"].mean() < -0.25

    def test_the_shared_correction_takes_it_out(self, summed) -> None:  # type: ignore[no-untyped-def]
        """c(f), one value per frequency shared by every event and 0 at the
        lowest, on by default after a sum reference: fc within 0.05 on average
        and 0.06 rms (0.003 and 0.025 measured), error bars matching (spread
        0.99). Mw sits 0.024 low before the known-Mw offset and 0.003 high
        after it."""
        case, result = summed
        fit = fit_sources(result, spreading=_spreading(case), known_mw=case.known_mw)
        errors = _mw_fc_errors(fit, case)
        assert abs(errors["log_fc"].mean()) < 0.05
        assert np.sqrt(np.mean(errors["log_fc"] ** 2)) < 0.06
        assert 0.5 < errors["log_fc_z"].std() < 1.5
        assert abs(errors["calibrated"].mean()) < 0.02
        correction = fit.correction
        assert correction["c"].iloc[0] == 0.0
        assert np.isfinite(correction["stderr"].iloc[1:]).all()
        # The correction holds the sites' mean kappa: it falls with frequency.
        assert correction["c"].iloc[-1] < -0.3

    def test_the_correction_needs_events_of_different_sizes(self, summed) -> None:  # type: ignore[no-untyped-def]
        """Two events cannot fix a shared c(f) against their own corners: refused,
        naming why."""
        _, result = summed
        with pytest.raises(ValueError, match="different corner frequencies"):
            fit_sources(result, events=["ev000", "ev001"])

    def test_each_frequency_reports_its_reference(self, local) -> None:  # type: ignore[no-untyped-def]
        _, result, *_ = local
        assert set(result.site_reference.values()) == {
            "mean over 3 reference stations of (site - known) = 0"
        }
        assert (result.frequencies["reference_stations"] == 3).all()

    def test_a_reference_station_not_in_the_table_is_refused(self, local) -> None:  # type: ignore[no-untyped-def]
        case, *_ = local
        with pytest.raises(ValueError, match="not in the table at any frequency"):
            invert_git(case.table, site_reference={"XX.NOPE": 0.0}, smoothing=0.02)

    def test_a_sum_over_changing_stations_is_reported(self) -> None:
        """A station missing at some frequencies changes what the sum averages
        over: a warning, and the count per frequency. LB.S01 is dropped above
        5 Hz; the signal-to-noise cut drops others here and there."""
        case = local_spectra(0, n_events=20)
        table = case.table
        label = table["network"] + "." + table["station"]
        gone = (label == "LB.S01") & (table["frequency"] > 5.0)
        with pytest.warns(UserWarning, match="different stations at different"):
            result = invert_git(table[~gone], smoothing=0.02)
        counts = result.frequencies.set_index("frequency")["reference_stations"]
        assert counts[counts.index > 5.0].max() <= 24
        assert counts.max() == 25


class TestCornerFrequencies:
    """Corners the band resolves, and those it does not."""

    @pytest.mark.parametrize("seed", [1, 4, 6, 8])
    def test_other_seeds_fit_without_failing(self, seed: int) -> None:
        """Seeds where undamped Gauss-Newton steps failed: every event now gets a
        status, every resolved corner lies inside its grid, and the resolved
        corners come back within 0.1 rms in log10."""
        case = local_spectra(seed, n_events=40)
        result = invert_git(
            case.table, site_reference=case.reference_sites(), smoothing=0.015
        )
        fit = fit_sources(result, spreading=_spreading(case))
        table = fit.table
        assert set(table["fc_status"]) <= {
            "resolved",
            "above band",
            "below band",
            "unresolved",
        }
        resolved = table[table["fc_status"] == "resolved"]
        assert resolved["fc"].max() < 3 * case.frequencies.max()
        assert table.loc[table["fc_status"] != "resolved", "fc"].isna().all()
        errors = _mw_fc_errors(fit, case)
        assert np.sqrt(np.mean(errors["log_fc"] ** 2)) < 0.1
        assert np.sqrt(np.mean(errors["mw"] ** 2)) < 0.05

    def test_a_corner_above_the_band_is_a_lower_limit(self) -> None:
        """Seed 8 has small events whose corners lie above 25 Hz. They come back
        as "above band", fc nan and fc_lower a limit, and their true corners lie
        above 0.9 times it. Their Mw is kept."""
        case = local_spectra(8)
        result = invert_git(
            case.table, site_reference=case.reference_sites(), smoothing=0.015
        )
        fit = fit_sources(result, spreading=_spreading(case))
        both = fit.table.merge(case.events, on="event", suffixes=("", "_true"))
        above = both[both["fc_status"] == "above band"]
        assert len(above) >= 3
        assert above["fc"].isna().all()
        assert (above["fc_true"] >= 0.9 * above["fc_lower"]).all()
        assert above["mw"].notna().all()


class TestReferenceDistance:
    """By default the path is pinned at the smallest node with at least
    ``reference_records`` (20) records between its neighbouring nodes at every
    solved frequency. The source spectra are at that distance, so M0 holds the
    spreading to it; with the default 1/R the known-Mw offset takes out the
    difference from the true G(R)."""

    def test_the_default_is_the_first_well_sampled_node(self, local, regional) -> None:  # type: ignore[no-untyped-def]
        for case, result in ((local[0], local[1]), (regional[0], regional[1])):
            solved = result.frequencies[result.frequencies["status"] == "solved"]
            assert solved["reference_records"].min() >= 20
            assert result.reference_km > case.table["rhyp"].min()
        assert local[1].reference_km < 20.0
        assert 20.0 < regional[1].reference_km < 100.0

    def test_a_number_overrides_it(self) -> None:
        case = local_spectra(0, n_events=20)
        result = invert_git(
            case.table,
            frequencies=[case.frequencies[4]],
            smoothing=0.02,
            reference_km=30.0,
        )
        assert result.reference_km == 30.0

    def test_too_few_records_anywhere_is_refused(self) -> None:
        case = local_spectra(0, n_events=20)
        with pytest.raises(ValueError, match="reference_records"):
            invert_git(
                case.table,
                smoothing=0.02,
                site_reference=case.reference_sites(),
                reference_records=10_000,
            )

    def test_mw_with_the_default_spreading(self, local, regional) -> None:  # type: ignore[no-untyped-def]
        """With 1/R in place of the true G(R) to the reference distance (9.5
        km local, where G falls as R^-1.1; 52 km regional, where G is 1/R),
        Mw before the offset is -0.058 and -0.014 off (seed 0); after it,
        +0.003 and +0.002, rms 0.008 and 0.006."""
        for case, result, attenuation, _ in (local, regional):
            fit = fit_sources(result, known_mw=case.known_mw, attenuation=attenuation)
            errors = _mw_fc_errors(fit, case)
            assert abs(errors["calibrated"].mean()) < 0.02
            assert np.sqrt((errors["calibrated"] ** 2).mean()) < 0.04


class TestSourceFrequencyRange:
    """``frequency_range`` as one range, a mapping per event, or a function
    of Mw: each event is fitted over its own range."""

    def test_one_range_for_all(self, local) -> None:  # type: ignore[no-untyped-def]
        case, result, attenuation, _ = local
        fit = fit_sources(result, attenuation=attenuation, frequency_range=(1.0, 10.0))
        used = case.frequencies[(case.frequencies >= 1.0) & (case.frequencies <= 10.0)]
        assert fit.table["frequencies"].max() <= len(used)

    def test_a_range_per_event(self, local) -> None:  # type: ignore[no-untyped-def]
        _, result, attenuation, _ = local
        events = sorted(result.sources["event"].unique())
        ranges = dict.fromkeys(events[:10], (2.0, 25.0))
        fit = fit_sources(result, attenuation=attenuation, frequency_range=ranges)
        rows = result.sources[np.isfinite(result.sources["stderr"])]
        for event in events[:10]:
            part = rows[rows["event"] == event]
            expected = ((part["frequency"] >= 2.0) & (part["frequency"] <= 25.0)).sum()
            got = fit.table.set_index("event").loc[event, "frequencies"]
            assert got == expected
        other = fit.table.set_index("event").loc[events[10], "frequencies"]
        assert other == (rows["event"] == events[10]).sum()

    def test_a_range_by_magnitude(self, local) -> None:  # type: ignore[no-untyped-def]
        """Events under Mw 2.5 fitted from 1 Hz, the rest from 0.5 Hz: Mw
        and fc still come back (seed 0: Mw rms 0.009, fc rms 0.027)."""
        case, result, attenuation, _ = local
        fit = fit_sources(
            result,
            spreading=_spreading(case),
            known_mw=case.known_mw,
            attenuation=attenuation,
            frequency_range=lambda mw: (1.0, 25.0) if mw < 2.5 else (0.5, 25.0),
        )
        both = fit.table.merge(case.events, on="event", suffixes=("", "_true"))
        small = both[both["mw_true"] < 2.4]
        assert small["frequencies"].max() <= int((case.frequencies >= 1.0).sum())
        errors = _mw_fc_errors(fit, case)
        assert np.sqrt((errors["calibrated"] ** 2).mean()) < 0.04
        assert np.sqrt(np.nanmean(errors["log_fc"] ** 2)) < 0.06


@pytest.fixture(
    scope="module",
    params=[("local", 0), ("local", 1), ("regional", 0), ("regional", 1)],
    ids=lambda p: f"{p[0]}-{p[1]}",
)
def large(request):  # type: ignore[no-untyped-def]
    """40 events up to Mw 5.8 (local) or 6.8 (regional), so the largest have
    fc under the lowest frequency; each case's events with fc below the band
    are fixed at their true Mw."""
    which, seed = request.param
    if which == "local":
        case = local_spectra(seed, n_events=40, mw=(1.5, 5.8))
        hinges = [40.0, 70.0]
    else:
        case = regional_spectra(seed, n_events=40, mw=(3.0, 6.8))
        hinges = [100.0]
    result = invert_git(case.table, site_reference=case.reference_sites())
    attenuation = fit_attenuation(
        result, velocity_km_s=case.velocity_km_s, hinges_km=hinges
    )
    below = case.events[case.events["fc"] < case.frequencies.min()]
    fixed = dict(zip(below["event"], below["mw"], strict=True))
    fit = fit_sources(
        result,
        spreading=_spreading(case),
        known_mw=case.known_mw,
        fixed_mw=fixed,
        attenuation=attenuation,
    )
    return case, result, attenuation, fixed, fit


class TestFixedMagnitude:
    """``fixed_mw`` holds an event's moment and fits its corner alone. The
    spectra's level is off the true moments by the offset the known events
    measure, so the fixed moment is put on that level; the offset is taken
    from known events whose plateau is in the band. Measured over the four
    cases: fixed events' fc within 0.011 in log10 (0.03 or more with the
    offset ignored, the sum reference)."""

    def test_the_corner_of_a_fixed_event_comes_back(self, large) -> None:  # type: ignore[no-untyped-def]
        case, _, _, fixed, fit = large
        assert len(fixed) >= 3
        both = fit.table.merge(case.events, on="event", suffixes=("", "_true"))
        held = both[both["event"].isin(fixed)]
        assert (held["fc_status"] == "resolved").all()
        assert np.abs(np.log10(held["fc"] / held["fc_true"])).max() < 0.03

    def test_a_fixed_event_keeps_its_magnitude(self, large) -> None:  # type: ignore[no-untyped-def]
        _, _, _, fixed, fit = large
        table = fit.table.set_index("event")
        for event, mw in fixed.items():
            assert table.loc[event, "mw_fixed"]
            assert table.loc[event, "mw_calibrated"] == pytest.approx(mw)
        assert not table.loc[~table.index.isin(fixed), "mw_fixed"].any()

    def test_the_offset_uses_known_events_with_their_plateau_in_band(
        self, large
    ) -> None:  # type: ignore[no-untyped-def]
        case, _, _, fixed, fit = large
        assert 0 < fit.known < len(case.known_mw)
        free = fit.table[~fit.table["event"].isin(fixed)]
        errors = _mw_fc_errors(fit, case).loc[free.index]
        assert np.sqrt((errors["calibrated"] ** 2).mean()) < 0.04

    def test_fixed_mw_needs_known_mw(self, large) -> None:  # type: ignore[no-untyped-def]
        _, result, attenuation, fixed, _ = large
        with pytest.raises(ValueError, match="plateau lies in the band"):
            fit_sources(result, fixed_mw=fixed, attenuation=attenuation)

    def test_a_fixed_event_not_in_the_table_is_refused(self, large) -> None:  # type: ignore[no-untyped-def]
        case, result, attenuation, _, _ = large
        with pytest.raises(KeyError, match="nothing"):
            fit_sources(
                result,
                known_mw=case.known_mw,
                fixed_mw={"nothing": 6.0},
                attenuation=attenuation,
            )


#: A layered medium across the local sources' 2 to 15 km: the moment
#: conversion constant 4 pi rho beta^3 R0 / (R_thetaphi F) changes by 0.46 in
#: log10 from the top layer to the third.
LAYERS = LayeredMedium(
    tops_km=(0.0, 5.0, 10.0, 20.0),
    velocity=(2800.0, 3400.0, 3800.0, 4000.0),
    density=(2500.0, 2700.0, 2850.0, 2900.0),
    name="layers",
)


@pytest.fixture(scope="module")
def layered():  # type: ignore[no-untyped-def]
    """The local network, 40 events up to Mw 5.8, each source's density and
    velocity from LAYERS at its depth; fitted with LAYERS and with the
    MediumConstants defaults."""
    case = local_spectra(0, n_events=40, mw=(1.5, 5.8), medium=LAYERS)
    result = invert_git(case.table, site_reference=case.reference_sites())
    attenuation = fit_attenuation(
        result, velocity_km_s=case.velocity_km_s, hinges_km=[40.0, 70.0]
    )
    common = {
        "spreading": _spreading(case),
        "known_mw": case.known_mw,
        "attenuation": attenuation,
    }
    with_medium = fit_sources(result, medium=LAYERS, **common)
    defaults = fit_sources(result, **common)
    return case, result, common, with_medium, defaults


def _in_band(fit, case: SyntheticSpectra) -> pd.DataFrame:  # type: ignore[no-untyped-def]
    """Mw errors of the events whose true corner is at least twice the lowest
    frequency: their plateau is in the band, so a free fit sets their level.
    Larger events need fixed_mw (TestFixedMagnitude)."""
    errors = _mw_fc_errors(fit, case)
    both = fit.table.merge(case.events, on="event", suffixes=("", "_true"))
    return errors[(both["fc_true"] >= 2 * case.frequencies.min()).to_numpy()]


def _defaults_error(case: SyntheticSpectra, events: pd.Series) -> np.ndarray:
    """What the default density and velocity do to Mw: 2/3 of the log10 ratio
    of the default moment conversion constant to the one at depth."""
    depth = case.events.set_index("event").loc[events, "depth_km"]
    return np.array(
        [
            (2.0 / 3.0)
            * (
                _log10_conversion(None)
                - _log10_conversion(source_constants(LAYERS, float(d))[0])
            )
            for d in depth
        ]
    )


class TestSourceMedium:
    """``medium`` gives each event the density and velocity at its source
    depth (the depths kept by
    invert_git from the table), as invert_plateau does. Mw checks are over
    the events with their plateau in the band."""

    def test_mw_comes_back_with_the_medium(self, layered) -> None:  # type: ignore[no-untyped-def]
        """Mw within 0.05 rms (0.025 measured over 26 events), 0.04 after the
        known-Mw offset (0.021)."""
        case, _, _, fit, _ = layered
        assert fit.table["medium"].str.startswith("layers at ").all()
        errors = _in_band(fit, case)
        assert np.sqrt((errors["mw"] ** 2).mean()) < 0.05
        assert np.sqrt((errors["calibrated"] ** 2).mean()) < 0.04

    def test_the_defaults_are_off_by_the_medium(self, layered) -> None:  # type: ignore[no-untyped-def]
        """With the defaults each Mw moves by exactly 2/3 of the log10 ratio
        of the moment conversion constants, -0.087 to +0.216 here; the
        known-Mw offset takes out only the mean, leaving rms 0.105 against
        0.021 with the medium."""
        case, _, _, fit, defaults = layered
        assert (defaults.table["medium"] == "constant").all()
        both = defaults.table.merge(fit.table, on="event", suffixes=("", "_medium"))
        expected = _defaults_error(case, both["event"])
        np.testing.assert_allclose(both["mw"] - both["mw_medium"], expected, atol=1e-9)
        assert np.ptp(expected) > 0.25
        medium_rms = np.sqrt((_in_band(fit, case)["calibrated"] ** 2).mean())
        one_rms = np.sqrt((_in_band(defaults, case)["calibrated"] ** 2).mean())
        assert one_rms > 3 * medium_rms

    def test_fixed_mw_uses_the_medium(self, layered) -> None:  # type: ignore[no-untyped-def]
        """The fixed moment goes to a level through the event's own density
        and velocity: the fixed events' corners within 0.03 (0.017 measured);
        with the defaults,
        -0.031 to +0.213."""
        case, result, common, _, _ = layered
        below = case.events[case.events["fc"] < case.frequencies.min()]
        fixed = dict(zip(below["event"], below["mw"], strict=True))
        for kw, limit in (({"medium": LAYERS}, 0.03), ({}, None)):
            fit = fit_sources(result, fixed_mw=fixed, **common, **kw)
            both = fit.table.merge(case.events, on="event", suffixes=("", "_true"))
            held = both[both["mw_fixed"]]
            error = np.abs(np.log10(held["fc"] / held["fc_true"]))
            if limit is None:
                assert error.max() > 0.1
            else:
                assert error.max() < limit

    def test_an_event_without_a_depth_keeps_the_constants(self, layered) -> None:  # type: ignore[no-untyped-def]
        _, result, common, fit, defaults = layered
        event = fit.table["event"].iloc[0]
        depths = {e: d for e, d in result.depths.items() if e != event}
        partial = fit_sources(result, medium=LAYERS, depths=depths, **common)
        table = partial.table.set_index("event")
        assert table.loc[event, "medium"] == "constant (no source depth)"
        reference = defaults.table.set_index("event").loc[event, "mw"]
        assert table.loc[event, "mw"] == pytest.approx(reference)

    def test_a_medium_without_depths_is_refused(self, layered) -> None:  # type: ignore[no-untyped-def]
        _, result, common, _, _ = layered
        with pytest.raises(ValueError, match="no event has a source depth"):
            fit_sources(result, medium=LAYERS, depths={}, **common)


class TestFrequencyChecks:
    """A frequency that cannot be solved is reported, with no numbers."""

    def _case(self) -> SyntheticSpectra:
        return local_spectra(0, n_events=20)

    def test_a_split_frequency_is_reported(self) -> None:
        """At one frequency, network LA records only the first ten events and LB
        only the rest: two groups share nothing, so no site level links them.
        That frequency is reported as not connected and has no values."""
        case = self._case()
        table = case.table
        f = case.frequencies[5]
        first = table["event"].isin([f"ev{i:03d}" for i in range(10)])
        split = (table["frequency"] == f) & (
            ((table["network"] == "LA") & ~first) | ((table["network"] == "LB") & first)
        )
        result = invert_git(table[~split], smoothing=0.02)
        status = result.frequencies.set_index("frequency")["status"]
        assert status[f].startswith("not connected: 2 groups")
        assert f not in set(result.sources["frequency"])
        assert (status.drop(f) == "solved").all()

    def test_a_frequency_without_its_reference_station_is_reported(self) -> None:
        case = self._case()
        table = case.table
        f = case.frequencies[2]
        missing = (table["frequency"] == f) & (
            table["network"] + "." + table["station"] == "LA.S01"
        )
        result = invert_git(table[~missing], site_reference="LA.S01", smoothing=0.02)
        status = result.frequencies.set_index("frequency")["status"]
        assert status[f].startswith("no reference station recorded")

    def test_too_few_records_are_reported(self) -> None:
        case = self._case()
        f = case.frequencies[0]
        table = case.table
        keep = (table["frequency"] != f) | (table.index % 50 == 0)
        result = invert_git(table[keep], smoothing=0.02, min_records=30)
        status = result.frequencies.set_index("frequency")["status"]
        assert status[f].startswith("too few records")

    def test_a_frequency_not_in_the_table_is_refused(self) -> None:
        case = self._case()
        with pytest.raises(ValueError, match="no rows at"):
            invert_git(case.table, frequencies=[3.0], smoothing=0.02)

    def test_one_frequency_as_a_problem(self) -> None:
        """git_problem gives one frequency's Problem: blocks source, path and
        site, every level fixed."""
        case = self._case()
        nodes = np.geomspace(case.table["rhyp"].min(), case.table["rhyp"].max(), 10)
        problem, rows, described = git_problem(
            case.table,
            case.frequencies[4],
            smoothing=0.02,
            nodes_km=nodes,
            reference_km=float(nodes[0]),
        )
        assert set(problem.labels) == {"source", "path", "site"}
        assert problem.check().determined
        assert described == "mean of all 25 site terms = 0"
        assert len(rows) == (case.table["frequency"] == case.frequencies[4]).sum()


def test_a_field_along_the_paths_comes_back() -> None:
    """A 2D field: log10 A gains L @ q(f), q on a 2 x 2 grid of cells over the
    regional network with a checkerboard pattern of strength 2e-4 f^0.5 per
    km, weighted to mean zero. With field_lengths from geodesic paths and a
    damping prior, the pattern comes back with correlation above 0.9 at
    three frequencies (0.96, 0.99, 1.00 measured), and the field's weighted
    mean is held at zero."""
    case = regional_spectra(0, n_events=30)
    table = case.table.merge(
        case.events[["event", "longitude", "latitude"]], on="event"
    ).merge(
        case.stations.rename(columns={"longitude": "s_lon", "latitude": "s_lat"})[
            ["network", "station", "s_lon", "s_lat"]
        ],
        on=["network", "station"],
    )
    projection = Projection.centred_on(
        np.r_[case.stations["longitude"], case.events["longitude"]],
        np.r_[case.stations["latitude"], case.events["latitude"]],
    )
    pairs = table.drop_duplicates(["event", "network", "station"]).reset_index(
        drop=True
    )
    paths = geodesic_paths(
        projection,
        pairs["longitude"],
        pairs["latitude"],
        pairs["s_lon"],
        pairs["s_lat"],
        step_km=5,
    )
    grid = RegularGrid.spanning(paths.midpoints, [2, 2])
    by_pair = paths.lengths(grid, 4)
    index = {
        k: i
        for i, k in enumerate(
            zip(pairs["event"], pairs["network"], pairs["station"], strict=True)
        )
    }
    rows = [
        index[k]
        for k in zip(table["event"], table["network"], table["station"], strict=True)
    ]
    lengths = by_pair[rows]
    weight = by_pair.sum(axis=0)
    pattern = np.array([1.0, -1.0, -1.0, 1.0])
    pattern = pattern - (weight @ pattern) / weight.sum()

    def true_field(f: float) -> np.ndarray:
        return -2e-4 * f**0.5 * pattern

    extra = np.einsum(
        "ij,ij->i", lengths, np.stack([true_field(f) for f in table["frequency"]])
    )
    table = table.assign(log10_amplitude=table["log10_amplitude"] + extra)
    chosen = case.frequencies[[3, 7, 10]]
    result = invert_git(
        table,
        frequencies=chosen,
        site_reference=case.reference_sites(),
        smoothing=0.01,
        field_lengths=lengths,
        field_prior=1e-3,
    )
    assert (result.frequencies["status"] == "solved").all()
    for f, cells in result.field.groupby("frequency"):
        values = cells["value"].to_numpy()
        assert np.corrcoef(values, true_field(f))[0, 1] > 0.9
    first = result.field[result.field["frequency"] == chosen[0]]["value"].to_numpy()
    assert abs(weight @ first) < 1e-9 * weight.sum()


def test_a_hard_constraint_holds_on_badly_scaled_rows() -> None:
    """Data rows of order 1e3 (path lengths in km) beside a constraint row of
    order 1: the constrained step is solved in the constraint's null space, so
    the constraint holds to rounding (a KKT system solved through the normal
    matrix left it at 1e-4)."""
    rng = np.random.default_rng(0)
    matrix = rng.uniform(0, 2000, (300, 4))
    q = rng.normal(0, 1e-4, 4)
    weight = matrix.sum(axis=0)
    problem = Problem(
        parameters={"q": [0, 1, 2, 3]},
        terms=[Term("paths", lambda p, d: d["m"] @ p["q"])],
        data={"m": matrix},
        observed=matrix @ q + rng.normal(0, 0.1, 300),
        constraints=[hard("mean", lambda p: (weight @ p["q"])[None] / weight.sum())],
    )
    solution = problem.solve()
    assert abs(weight @ solution.parameters["q"]) / weight.sum() < 1e-15
