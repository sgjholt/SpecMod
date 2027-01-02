"""Spectral Mw from plateaus: synthetic local and regional networks.

The model in every test here is the plateau equation

    log10 Ω_ij = log10 M0_i - log10(4π rho_i beta_i³ R0 / (R_θφ F)) + g(R_ij) + S_j

with g = log10 G(R) at distance nodes and S_j a site term per station, the
site terms summing to zero and a few events of known Mw fixing the level.
The tables come from :mod:`specmod.inversion.synthetic`: events and stations
placed on the WGS84 ellipsoid, R the hypocentral distance from the geodesic
epicentral distance, and plateaus carrying a reported fit error per row (log-
normal about 0.05) plus 0.1 of scatter the fit does not report. Two cases:

- local: two networks within 80 km, Mw 1 to 3.5, R from 3 to 120 km, G(R)
  falling as R^-1.1, flattening to R^-0.3 between 40 and 70 km, then R^-0.9;
- regional: four networks reaching 1,200 km whose station codes repeat
  (S01, S02... in each), Mw 3 to 5.5, R from 10 to 1,600 km, G(R) as R^-1 to
  100 km and R^-0.5 beyond.

The tests check what an Mw study needs back: the Mw of the events not given
as known, with error bars that match their errors; G(R); and the site terms.
The thresholds sit about twice above what two noise seeds gave.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("jax", reason="optional extra: specmod[inversion]")
pytest.importorskip("pyproj", reason="optional extra: specmod[inversion]")

from specmod.inversion import (
    UnderdeterminedError,
    distance_nodes,
    invert_plateau,
    node_diagnostics,
    plateau_problem,
    scan_smoothing,
    smoothing_scale,
)
from specmod.inversion.core import float64
from specmod.inversion.synthetic import Synthetic, local_network, regional_network
from specmod.inversion.terms import dtd, roughness
from specmod.magnitude import event_magnitude

#: The library's defaults: equal weights, and the integral of the squared
#: curvature of g as the smoothing penalty. Tests that need other settings
#: name them.
OPTIONS: dict[str, Any] = {}


def _mw_errors(result, case: Synthetic) -> pd.DataFrame:  # type: ignore[no-untyped-def]
    """Recovered minus true Mw, and z = that over the reported error, for the
    events not given as known."""
    events = result.events.merge(case.events[["event", "mw"]], on="event")
    unknown = events[~events["event"].isin(case.known_mw)]
    error = unknown["mw_x"] - unknown["mw_y"]
    return pd.DataFrame({"error": error, "z": error / unknown["mw_stderr"]})


def _site_errors(result, case: Synthetic) -> pd.Series:  # type: ignore[no-untyped-def]
    truth = case.stations.assign(
        station=case.stations["network"] + "." + case.stations["station"]
    )
    both = result.sites.merge(truth[["station", "correction"]], on="station")
    return both["correction_x"] - both["correction_y"]


def _g_errors(result, case: Synthetic, phase: str | None = None) -> pd.DataFrame:  # type: ignore[no-untyped-def]
    curve = result.spreading
    if phase is not None:
        curve = curve[curve["group"] == phase]
    error = curve["log10_g"] - case.true_log10_g(curve["distance_km"], phase)
    return pd.DataFrame({"error": error, "z": error / curve["stderr"]})


@pytest.fixture(scope="module")
def local():  # type: ignore[no-untyped-def]
    case = local_network(0)
    return case, invert_plateau(case.table, known_mw=case.known_mw, **OPTIONS)


@pytest.fixture(scope="module")
def regional():  # type: ignore[no-untyped-def]
    case = regional_network(0)
    return case, invert_plateau(case.table, known_mw=case.known_mw, **OPTIONS)


class TestLocalNetwork:
    """150 events on 25 stations of two networks, 3 to 120 km, six known Mw."""

    def test_mw_comes_back(self, local) -> None:  # type: ignore[no-untyped-def]
        """The 144 unknown events' Mw within 0.04 rms (seeds 0 and 1 gave 0.018
        and 0.021): the inversion's purpose is Mw, and at these distances most
        events are seen by tens of stations."""
        case, result = local
        assert np.sqrt(np.mean(_mw_errors(result, case)["error"] ** 2)) < 0.04

    def test_mw_error_bars_match_the_errors(self, local) -> None:  # type: ignore[no-untyped-def]
        """The Mw errors over their standard errors spread by 0.6 to 1.5: with
        equal weights the standard errors are scaled by the residuals' scatter,
        and come out neither too small nor too large."""
        case, result = local
        assert 0.6 < _mw_errors(result, case)["z"].std() < 1.5

    def test_g_comes_back_at_every_node(self, local) -> None:  # type: ignore[no-untyped-def]
        """G(R), bend between 40 and 70 km included, within 0.05 rms and 5
        standard errors at every node, end nodes included (0.022 and 0.019 rms,
        3.9 standard errors at most, measured)."""
        case, result = local
        g = _g_errors(result, case)
        assert np.sqrt(np.mean(g["error"] ** 2)) < 0.05
        assert g["z"].abs().max() < 5.0

    def test_site_terms_come_back(self, local) -> None:  # type: ignore[no-untyped-def]
        """The 25 site terms within 0.03 rms (0.012 and 0.011 measured)."""
        case, result = local
        assert np.sqrt(np.mean(_site_errors(result, case) ** 2)) < 0.03

    def test_the_smoothing_range_came_from_the_data(self, local) -> None:  # type: ignore[no-untyped-def]
        """The factors scanned are 0.01 to 100 times smoothing_scale, and the pick
        lies inside them, away from both ends."""
        _, result = local
        curve = result.l_curve
        assert curve.table["relative"].iloc[0] == pytest.approx(0.01)
        assert curve.table["relative"].iloc[-1] == pytest.approx(100.0)
        assert 0.01 < result.smoothing / curve.scale < 100.0


class TestRegionalNetwork:
    """100 events on 60 stations of four networks, 10 to 1,600 km, eight known
    Mw, station codes repeated across networks."""

    def test_mw_comes_back(self, regional) -> None:  # type: ignore[no-untyped-def]
        """The 92 unknown events' Mw within 0.03 rms (0.011 and 0.014 measured)."""
        case, result = regional
        errors = _mw_errors(result, case)
        assert np.sqrt(np.mean(errors["error"] ** 2)) < 0.03
        assert 0.6 < errors["z"].std() < 1.5

    def test_g_comes_back_over_the_whole_range(self, regional) -> None:  # type: ignore[no-untyped-def]
        """G(R) from 10 to 1,600 km within 0.07 rms (0.048 and 0.018 measured)."""
        case, result = regional
        assert np.sqrt(np.mean(_g_errors(result, case)["error"] ** 2)) < 0.07

    def test_each_network_keeps_its_own_sites(self, regional) -> None:  # type: ignore[no-untyped-def]
        """RA.S01 and RC.S01 are two stations: 60 site terms come back, one per
        network and station, within 0.05 rms of the truth (0.013 measured)."""
        case, result = regional
        assert len(result.sites) == 60
        assert {"RA.S01", "RC.S01"} <= set(result.sites["station"])
        assert np.sqrt(np.mean(_site_errors(result, case) ** 2)) < 0.05

    def test_station_codes_alone_would_merge_them(self, regional) -> None:  # type: ignore[no-untyped-def]
        """With the network dropped (network_column=None), the 60 stations fall into
        20 site terms and the misfit grows: why sites are labelled NET.STA."""
        case, result = regional
        merged, _ = plateau_problem(
            case.table,
            known_mw=case.known_mw,
            smoothing=result.smoothing,
            network_column=None,
            **OPTIONS,
        )
        solution = merged.solve()
        assert len(solution.labels["site"]) == 20
        assert solution.misfit > 1.5 * result.solution.misfit

    def test_the_result_gives_mw_through_event_magnitude(self, regional) -> None:  # type: ignore[no-untyped-def]
        """The inverted G(R) and NET.STA corrections, passed to event_magnitude for
        one unknown event, give its Mw back within 0.1: a trace id
        NET.STA..HHZ finds its own network's correction."""
        case, result = regional
        event = next(e for e in case.events["event"] if e not in case.known_mw)
        rows = case.table[case.table["event"] == event]
        estimate = event_magnitude(
            type("Fit", (), {"table": rows, "contributing": ()})(),
            spreading=result.spreading_model(),
            station_corrections=result.station_corrections(),
            min_stations=1,
            outlier_sigma=0,
        )
        truth = float(case.events.set_index("event")["mw"][event])
        assert estimate.value == pytest.approx(truth, abs=0.1)


class TestSmoothing:
    """What sets the smoothing, and what it penalises."""

    def test_the_scale_grows_with_the_square_root_of_the_rows(self) -> None:
        """With smoothing_form="rows", every row twice doubles |J_g|², so
        smoothing_scale = sqrt(|J_g|²/|R|²) grows by sqrt(2) exactly: the same
        raw factor means less smoothing on more data."""
        case = local_network(0, n_events=30)
        options = {"known_mw": case.known_mw, "smoothing_form": "rows"}
        once = smoothing_scale(case.table, **options)
        twice = smoothing_scale(
            pd.concat([case.table, case.table], ignore_index=True), **options
        )
        assert twice / once == pytest.approx(np.sqrt(2.0), rel=1e-9)

    def test_the_scale_follows_the_plateau_errors(self) -> None:
        """With smoothing_form="rows", halving every plateau's sigma doubles the
        weighted rows, so the scale doubles exactly."""
        case = local_network(0, n_events=30)
        options = {
            "known_mw": case.known_mw,
            "sigma_column": "llpsp-stderr",
            "smoothing_form": "rows",
        }
        table = case.table
        half = table.assign(**{"llpsp-stderr": table["llpsp-stderr"] / 2})
        ratio = smoothing_scale(half, **options) / smoothing_scale(table, **options)
        assert ratio == pytest.approx(2.0, rel=1e-9)

    def test_curvature_in_log_distance_leaves_a_power_law_alone(self) -> None:
        """On unevenly spaced nodes, g = -log10 R (G = 1/R) has zero second
        divided difference in log10 R, so smoothing in log distance does not
        push on it; against the node index it does. Why smoothing by index
        changes when the nodes change."""
        nodes = np.array([5.0, 7.0, 10.0, 30.0, 40.0, 100.0])
        g = {"g": -np.log10(nodes)}
        with float64():
            by_log = np.asarray(roughness("g", 2, np.log10(nodes))(g))
            by_index = np.asarray(roughness("g", 2)(g))
        assert np.abs(by_log).max() < 1e-12
        assert np.abs(by_index).max() > 0.1

    def test_dtd_in_log_distance_is_the_index_form_over_the_spacing_squared(
        self,
    ) -> None:
        """On nodes evenly spaced by h in log10 R, DᵀD with divided differences is
        the index form divided by h²."""
        nodes = np.geomspace(5.0, 500.0, 9)
        h = float(np.diff(np.log10(nodes))[0])
        values = {"g": np.sin(np.arange(9.0))}
        with float64():
            divided = np.asarray(dtd("g", np.log10(nodes))(values))
            indexed = np.asarray(dtd("g")(values))
        assert divided == pytest.approx(indexed / h**2, rel=1e-9)

    def test_dtd_flattens_g_at_the_ends(self) -> None:
        """DᵀD's end rows are first differences, so on the local case it pulls g
        towards zero slope where data are few: the end-node error exceeds 0.15
        (0.37 measured), against under 0.1 for the curvature penalty at every
        node. Recorded so a change to either shows up. DᵀD needs the raw row
        form."""
        case = local_network(0)
        options = {"smoothing_operator": "dtd", "smoothing_form": "rows"}
        dtd_result = invert_plateau(case.table, known_mw=case.known_mw, **options)
        g = _g_errors(dtd_result, case)["error"].abs()
        assert max(g.iloc[0], g.iloc[-1]) > 0.15


class TestIntegralSmoothing:
    """smoothing_form="integral": penalty λ² W ∫ (d²g/dx²)² dx, x = log10 R and
    W the data's total weight Σ 1/σ². One λ then means the same smoothness
    whatever the number of observations, their sigma or the node spacing,
    which a raw factor on rows does not."""

    OPTIONS: ClassVar[dict[str, object]] = {
        "sigma_column": "llpsp-stderr",
        "sigma_floor": 0.1,
        "smoothing_operator": "curvature",
    }

    def test_the_rows_integrate_a_quadratic_exactly(self) -> None:
        """For g = c x² on uneven nodes the rows' squares sum to the midpoint rule,
        4c² (x[-1] + x[-2] - x[1] - x[0]) / 2, exactly."""
        from specmod.inversion.plateau import _smoothing  # noqa: PLC0415

        nodes = np.array([3.0, 5.0, 6.0, 20.0, 50.0, 400.0])
        x = np.log10(nodes)
        (row,) = _smoothing(
            "g",
            group=None,
            nodes=nodes,
            factor=1.0,
            operator="curvature",
            coordinate=None,
            form="integral",
        )
        with float64():
            values = np.asarray(row.fn({"g": 0.7 * x**2}))
        expected = 4 * 0.7**2 * (x[-1] + x[-2] - x[1] - x[0]) / 2
        assert float(np.sum(values**2)) == pytest.approx(expected, rel=1e-12)

    def _g(self, table: pd.DataFrame, factor: float, **options: object) -> np.ndarray:
        case = local_network(0)
        result = invert_plateau(
            table,
            known_mw=case.known_mw,
            smoothing=factor,
            **{**self.OPTIONS, **options},  # type: ignore[arg-type]
        )
        return result.spreading["log10_g"].to_numpy()

    def test_more_data_of_the_same_kind_changes_nothing(self) -> None:
        """Every row twice doubles W and the data misfit together: the same λ
        gives the same g to 1e-9. A raw factor on rows does not."""
        table = local_network(0).table
        doubled = pd.concat([table, table], ignore_index=True)
        once = self._g(table, 0.0125, smoothing_form="integral")
        twice = self._g(doubled, 0.0125, smoothing_form="integral")
        assert twice == pytest.approx(once, abs=1e-9)
        raw_form = {"smoothing_form": "rows"}
        raw = np.abs(
            self._g(doubled, 150.0, **raw_form) - self._g(table, 150.0, **raw_form)
        ).max()
        assert raw > 1e-3

    def test_refining_the_nodes_keeps_the_curve(self) -> None:
        """With the nodes doubled (every old node kept, one added between each
        pair), the same λ moves g at the old nodes by under 0.01 (0.002
        measured); the raw factor by index, picked on the old nodes, moves it
        by more than 0.015 (0.029 measured)."""
        case = local_network(0)
        base = distance_nodes(case.table["rhyp"])
        fine = distance_nodes(case.table["rhyp"], 2 * base.size - 1)
        for form, factor, bound in (("integral", 0.0125, 0.01), ("rows", 151.1, None)):
            coarse = self._g(case.table, factor, smoothing_form=form, nodes_km=base)
            refined = self._g(case.table, factor, smoothing_form=form, nodes_km=fine)
            change = np.abs(refined[::2] - coarse).max()
            if bound is None:
                assert change > 0.015
            else:
                assert change < bound

    def test_dtd_and_a_coordinate_need_the_row_form(self) -> None:
        """DᵀD's end rows are not terms of an integral, and the integral is always
        over the interpolation coordinate: under the default form both raise,
        and the error names smoothing_form="rows"; with it, both are accepted."""
        case = local_network(0, n_events=20)
        options = {"known_mw": case.known_mw, "smoothing": 1.0}
        with pytest.raises(ValueError, match="smoothing_form='rows'"):
            plateau_problem(case.table, smoothing_operator="dtd", **options)
        with pytest.raises(ValueError, match="smoothing_form='rows'"):
            plateau_problem(case.table, smoothing_coordinate="log_distance", **options)
        plateau_problem(
            case.table,
            smoothing_operator="dtd",
            smoothing_coordinate="log_distance",
            smoothing_form="rows",
            **options,
        )

    def test_the_l_curve_measures_what_is_penalised(self) -> None:
        """On uneven nodes (a cluster between 20 and 40 km), the L-curve's roughness
        is the integral's own norm, sqrt(∫ g''² dx): it falls steadily as the
        factor grows. The second differences by index, which the integral does
        not penalise, need not."""
        case = local_network(0)
        rhyp = case.table["rhyp"]
        nodes = np.unique(
            np.concatenate(
                [np.geomspace(rhyp.min(), rhyp.max(), 8), np.geomspace(20, 40, 9)]
            )
        )
        curve = scan_smoothing(case.table, known_mw=case.known_mw, nodes_km=nodes)
        rough = curve.table["roughness"].to_numpy()
        assert np.all(np.diff(rough) <= 1e-9 * rough[:-1])


class TestPlateauErrors:
    """A plateau's reported error as its sigma."""

    def _table(self) -> pd.DataFrame:
        return local_network(0, n_events=20).table

    def _sigma(self, table: pd.DataFrame, **options: object) -> np.ndarray:
        case = local_network(0, n_events=20)
        problem, _ = plateau_problem(
            table,
            known_mw=case.known_mw,
            smoothing=1.0,
            **options,  # type: ignore[arg-type]
        )
        return problem.sigma

    def test_the_column_is_the_sigma(self) -> None:
        """With sigma_column, each row's sigma is its reported error, and with a
        floor sqrt(error² + floor²)."""
        table = self._table()
        stderr = table["llpsp-stderr"].to_numpy()
        assert self._sigma(table, sigma_column="llpsp-stderr") == pytest.approx(stderr)
        floored = self._sigma(table, sigma_column="llpsp-stderr", sigma_floor=0.1)
        assert floored == pytest.approx(np.hypot(stderr, 0.1))

    def test_without_a_column_every_plateau_weighs_the_same(self) -> None:
        """sigma_column=None, the default: sigma 1 for every row, and standard
        errors scaled by the residual scatter."""
        assert np.all(self._sigma(self._table()) == 1.0)

    def test_some_missing_errors_are_refused(self) -> None:
        """Two rows without an error raise, naming the count and the choices."""
        table = self._table()
        table.loc[[0, 5], "llpsp-stderr"] = np.nan
        with pytest.raises(ValueError, match=r"2 of \d+ plateaus have no uncertainty"):
            self._sigma(table, sigma_column="llpsp-stderr")

    def test_the_choices_for_missing_errors(self) -> None:
        """'median' fills the two with the median of the others, 'drop' leaves
        their rows out, 'equal' ignores the column."""
        table = self._table()
        table.loc[[0, 5], "llpsp-stderr"] = np.nan
        median = float(table["llpsp-stderr"].median())
        filled = self._sigma(table, sigma_column="llpsp-stderr", missing_sigma="median")
        assert filled[[0, 5]] == pytest.approx([median, median])
        dropped = self._sigma(table, sigma_column="llpsp-stderr", missing_sigma="drop")
        assert dropped.size == len(table) - 2
        equal = self._sigma(table, sigma_column="llpsp-stderr", missing_sigma="equal")
        assert np.all(equal == 1.0)

    def test_a_table_with_no_errors_warns_and_weighs_equally(self) -> None:
        """Every error missing, as from Powell fits: a warning saying so, then
        equal weights."""
        table = self._table().assign(**{"llpsp-stderr": None})
        with pytest.warns(UserWarning, match="Powell"):
            sigma = self._sigma(table, sigma_column="llpsp-stderr")
        assert np.all(sigma == 1.0)


class TestSiteLabels:
    """Which rows share a site term."""

    def test_aliases_merge_stations_on_purpose(self) -> None:
        """station_aliases maps LB.S01 to LA.S01: one site term fewer, holding
        both stations' rows."""
        case = local_network(0, n_events=20)
        options = {"known_mw": case.known_mw, "smoothing": 1.0}
        apart, _ = plateau_problem(case.table, **options)
        merged, rows = plateau_problem(
            case.table, station_aliases={"LB.S01": "LA.S01"}, **options
        )
        assert len(merged.labels["site"]) == len(apart.labels["site"]) - 1
        assert "LB.S01" not in merged.labels["site"]
        original = case.table["network"] + "." + case.table["station"]
        assert (rows["_site"] == "LA.S01").sum() == original.isin(
            ["LA.S01", "LB.S01"]
        ).sum()


@pytest.fixture(scope="module")
def by_phase():  # type: ignore[no-untyped-def]
    case = regional_network(0, phases=True)
    result = invert_plateau(
        case.table, known_mw=case.known_mw, spreading_by="phase", **OPTIONS
    )
    return case, result


class TestSpreadingByGroup:
    """One G(R) per phase: every event has an S and a P row per station; P
    falls as R^-1.2 to 150 km and R^-0.8 beyond, 0.4 lower than S."""

    def test_each_phase_gets_its_own_curve(self, by_phase) -> None:  # type: ignore[no-untyped-def]
        """Both curves within 0.07 rms, P with its 0.4 offset: the source terms are
        shared, so the S rows and the known Mw fix the level of P too."""
        case, result = by_phase
        assert result.groups == ("P", "S")
        for phase in ("P", "S"):
            error = _g_errors(result, case, phase)["error"]
            assert np.sqrt(np.mean(error**2)) < 0.07

    def test_one_curve_for_both_would_not_fit(self, by_phase) -> None:  # type: ignore[no-untyped-def]
        """The same rows with one shared G(R) misfit at least twice as badly."""
        case, result = by_phase
        problem, _ = plateau_problem(
            case.table, known_mw=case.known_mw, smoothing=result.smoothing, **OPTIONS
        )
        assert problem.solve().misfit > 2.0 * result.solution.misfit

    def test_the_model_for_a_phase(self, by_phase) -> None:  # type: ignore[no-untyped-def]
        """spreading_model("P") reads back P's nodes; without a group it raises."""
        _, result = by_phase
        nodes = result.spreading[result.spreading["group"] == "P"]
        model = result.spreading_model("P")
        r = float(nodes["distance_km"].iloc[3])
        assert np.log10(model(np.array([r])))[0] == pytest.approx(
            float(nodes["log10_g"].iloc[3])
        )
        with pytest.raises(ValueError, match="one G\\(R\\) per group"):
            result.spreading_model()

    def test_diagnostics_are_per_group(self, by_phase) -> None:  # type: ignore[no-untyped-def]
        """node_diagnostics reads each group's residuals against its own nodes."""
        _, result = by_phase
        intervals, nodes = node_diagnostics(result)
        assert set(intervals["group"]) == {"P", "S"}
        assert len(nodes) == len(result.spreading)

    def test_a_group_sharing_no_event_is_refused(self) -> None:
        """P rows renamed to events of their own share nothing with the S rows or
        the known Mw: P's level is free, and the solve names spreading:P."""
        case = regional_network(0, n_events=30, phases=True)
        table = case.table.copy()
        p = table["phase"] == "P"
        table.loc[p, "event"] = "p_" + table.loc[p, "event"]
        with pytest.raises(UnderdeterminedError, match="spreading:P"):
            invert_plateau(
                table,
                known_mw=case.known_mw,
                spreading_by="phase",
                smoothing=1.0,
                **OPTIONS,
            )


class TestPerGroupSitesAndConstants:
    """Options for a spreading_by group that is a phase: its own site terms, and
    its own moment conversion constant."""

    def test_site_terms_per_group_each_sum_to_zero(self) -> None:
        """site_by_group=True: one site block per phase, each summing to zero over
        its own stations; the sites table carries the group, and
        station_corrections takes one. The synthetic sites are the same for P
        and S, so both come back within 0.05 rms of them."""
        case = regional_network(0, n_events=60, phases=True)
        result = invert_plateau(
            case.table,
            known_mw=case.known_mw,
            spreading_by="phase",
            site_by_group=True,
            smoothing=0.01,
        )
        assert set(result.sites["group"]) == {"P", "S"}
        for phase in ("P", "S"):
            rows = result.sites[result.sites["group"] == phase]
            assert rows["correction"].sum() == pytest.approx(0.0, abs=1e-10)
            corrections = result.station_corrections(phase)
            assert len(corrections) == len(rows)
        both = result.sites.assign(
            truth=result.sites["station"].map(
                dict(
                    zip(
                        case.stations["network"] + "." + case.stations["station"],
                        case.stations["correction"],
                        strict=True,
                    )
                )
            )
        )
        error = both["correction"] - both["truth"]
        assert np.sqrt(np.mean(error**2)) < 0.05
        with pytest.raises(ValueError, match="site terms per group"):
            result.station_corrections()

    def test_site_terms_per_group_need_groups(self) -> None:
        case = local_network(0, n_events=20)
        with pytest.raises(ValueError, match="site_by_group needs spreading_by"):
            plateau_problem(
                case.table, known_mw=case.known_mw, smoothing=1.0, site_by_group=True
            )

    def test_a_group_takes_its_own_constants(self) -> None:
        """group_constants gives the P rows a moment conversion constant from
        P-wave constants (velocity 6,000 m/s, radiation 0.52) while the S rows
        keep the default; its log10 differs between them by the constants'
        ratio."""
        from specmod.inversion.plateau import _log10_conversion  # noqa: PLC0415
        from specmod.magnitude import MediumConstants  # noqa: PLC0415

        case = regional_network(0, n_events=20, phases=True)
        p_wave = MediumConstants(velocity=6000.0, radiation_pattern=0.52)
        problem, rows = plateau_problem(
            case.table,
            known_mw=case.known_mw,
            smoothing=1.0,
            spreading_by="phase",
            group_constants={"P": p_wave},
        )
        k = problem.data["log10_conversion"]
        p = (rows["phase"] == "P").to_numpy()
        assert k[p] == pytest.approx(np.full(p.sum(), _log10_conversion(p_wave)))
        assert k[~p] == pytest.approx(np.full((~p).sum(), _log10_conversion(None)))
        with pytest.raises(KeyError, match="Lg"):
            plateau_problem(
                case.table,
                known_mw=case.known_mw,
                smoothing=1.0,
                spreading_by="phase",
                group_constants={"Lg": p_wave},
            )
