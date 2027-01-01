"""specmod.inversion: the solver, the identifiability check, the plateau inversion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

jax = pytest.importorskip("jax", reason="optional extra: specmod[inversion]")
jnp = pytest.importorskip("jax.numpy")

from specmod.inversion import (  # noqa: E402
    Problem,
    Term,
    UnderdeterminedError,
    hard,
    invert_plateau,
    plateau_problem,
    scan_smoothing,
    soft,
)
from specmod.inversion.plateau import _log10_k  # noqa: E402
from specmod.inversion.terms import (  # noqa: E402
    codes,
    equal_to,
    indexed,
    interpolated,
    roughness,
    sum_to_zero,
)
from specmod.magnitude import event_magnitude, station_moments  # noqa: E402

REFERENCE = Path(__file__).resolve().parents[1] / "studies" / "magna_2020" / "reference"


def _line(n: int = 50, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 10.0, n)
    return x, 1.5 + 0.3 * x + rng.normal(0.0, 0.1, n)


def _line_problem(x: np.ndarray, y: np.ndarray, **kw: object) -> Problem:
    return Problem(
        parameters={"a": ["a"], "b": ["b"]},
        terms=[
            Term("intercept", lambda p, d: jnp.broadcast_to(p["a"][0], d["x"].shape)),
            Term("slope", lambda p, d: p["b"][0] * d["x"]),
        ],
        data={"x": x},
        observed=y,
        **kw,  # type: ignore[arg-type]
    )


class TestSolver:
    def test_a_line_matches_ordinary_least_squares(self) -> None:
        x, y = _line()
        solution = _line_problem(x, y).solve()
        design = np.column_stack([np.ones_like(x), x])
        coef, residual, *_ = np.linalg.lstsq(design, y, rcond=None)
        s2 = residual[0] / (x.size - 2)
        errors = np.sqrt(np.diag(s2 * np.linalg.inv(design.T @ design)))
        assert solution.parameters["a"][0] == pytest.approx(coef[0], abs=1e-10)
        assert solution.parameters["b"][0] == pytest.approx(coef[1], abs=1e-10)
        assert solution.stderr["a"][0] == pytest.approx(errors[0], rel=1e-8)
        assert solution.stderr["b"][0] == pytest.approx(errors[1], rel=1e-8)
        assert solution.degrees_of_freedom == x.size - 2
        assert solution.iterations <= 2

    def test_a_hard_constraint_holds_exactly(self) -> None:
        x, y = _line()
        solution = _line_problem(
            x, y, constraints=[hard("sum", lambda p: p["a"] + p["b"] - 2.0)]
        ).solve()
        total = solution.parameters["a"][0] + solution.parameters["b"][0]
        assert total == pytest.approx(2.0, abs=1e-12)

    def test_a_tight_soft_constraint_approaches_the_hard_one(self) -> None:
        x, y = _line()
        rule = lambda p: p["a"] + p["b"] - 2.0  # noqa: E731
        exact = _line_problem(x, y, constraints=[hard("sum", rule)]).solve()
        near = _line_problem(x, y, constraints=[soft("sum", rule, 1e-6)]).solve()
        assert near.parameters["a"][0] == pytest.approx(
            exact.parameters["a"][0], abs=1e-6
        )

    def test_a_loose_soft_constraint_barely_moves_the_fit(self) -> None:
        x, y = _line()
        free = _line_problem(x, y).solve()
        loose = _line_problem(
            x, y, constraints=[soft("sum", lambda p: p["a"] + p["b"] - 2.0, 1e3)]
        ).solve()
        assert loose.parameters["b"][0] == pytest.approx(
            free.parameters["b"][0], abs=1e-6
        )

    def test_a_nonlinear_term_converges(self) -> None:
        rng = np.random.default_rng(3)
        x = np.linspace(0.0, 5.0, 80)
        y = 2.0 * np.exp(-0.7 * x) + rng.normal(0.0, 0.01, x.size)
        problem = Problem(
            parameters={"amplitude": ["A"], "rate": ["k"]},
            terms=[
                Term(
                    "decay",
                    lambda p, d: p["amplitude"][0] * jnp.exp(-p["rate"][0] * d["x"]),
                )
            ],
            data={"x": x},
            observed=y,
            initial={"amplitude": 1.0, "rate": 0.3},
        )
        solution = problem.solve()
        assert solution.converged
        assert solution.parameters["amplitude"][0] == pytest.approx(2.0, abs=0.02)
        assert solution.parameters["rate"][0] == pytest.approx(0.7, abs=0.01)

    def test_sigma_weights_the_residuals(self) -> None:
        x, y = _line()
        y = y.copy()
        y[0] += 5.0
        sigma = np.ones_like(x)
        sigma[0] = 1e6
        solution = _line_problem(x, y, sigma=sigma).solve(scale_covariance=False)
        assert solution.parameters["b"][0] == pytest.approx(0.3, abs=0.02)

    def test_the_caller_s_precision_setting_is_restored(self) -> None:
        before = bool(jax.config.jax_enable_x64)
        _line_problem(*_line()).solve()
        assert bool(jax.config.jax_enable_x64) == before

    def test_a_term_of_the_wrong_shape_is_named(self) -> None:
        x, y = _line()
        problem = Problem(
            parameters={"a": ["a"]},
            terms=[Term("scalar", lambda p, d: p["a"])],
            data={"x": x},
            observed=y,
        )
        with pytest.raises(ValueError, match="'scalar' returned shape"):
            problem.solve()

    def test_a_missing_column_is_named(self) -> None:
        x, y = _line()
        problem = Problem(
            parameters={"a": ["a"]},
            terms=[Term("reads z", lambda p, d: p["a"][0] * d["z"])],
            data={"x": x},
            observed=y,
        )
        with pytest.raises(KeyError, match="'reads z'"):
            problem.solve()

    def test_non_numeric_columns_are_left_out(self) -> None:
        x, y = _line()
        frame = pd.DataFrame({"x": x, "name": ["p"] * x.size})
        problem = Problem(
            parameters={"b": ["b"]},
            terms=[Term("slope", lambda p, d: p["b"][0] * d["x"])],
            data=frame,
            observed=y,
        )
        assert sorted(problem.data) == ["x"]


def _grouped(seed: int = 0) -> pd.DataFrame:
    """Two events at each of four stations, plus ids for the helpers."""
    rng = np.random.default_rng(seed)
    events = [f"e{i}" for i in range(6)]
    stations = ["A", "B", "C", "D"]
    rows = [(e, s, float(rng.uniform(2.0, 90.0))) for e in events for s in stations]
    return pd.DataFrame(rows, columns=["event", "station", "rhyp"])


class TestIdentifiability:
    def _problem(self, **options: object) -> Problem:
        table = _grouped()
        table["llpsp"] = -5.0
        problem, _ = plateau_problem(
            table,
            nodes_km=[1.0, 10.0, 100.0],
            smoothing=0,
            **options,  # type: ignore[arg-type]
        )
        return problem

    def test_the_unconstrained_plateau_problem_names_both_trade_offs(self) -> None:
        table = _grouped()
        event, events = codes(table["event"])
        station, stations = codes(table["station"])
        problem = Problem(
            parameters={"source": events, "spreading": [1, 10, 100], "site": stations},
            terms=[
                Term("source", indexed("source", "event")),
                Term("spreading", interpolated("spreading", [1, 10, 100], "rhyp")),
                Term("site", indexed("site", "station")),
            ],
            data={"event": event, "station": station, "rhyp": table["rhyp"]},
            observed=np.zeros(len(table)),
        )
        report = problem.check()
        assert report.free_directions == 2
        assert "+source -spreading" in report.trade_offs
        assert "+spreading -site" in report.trade_offs
        assert set(report.undetermined) == {"source", "spreading", "site"}

    def test_a_known_moment_and_the_site_sum_fix_every_level(self) -> None:
        report = self._problem(known_mw={"e0": 3.0}).check()
        assert report.determined
        assert str(report) == f"all {report.n_parameters} parameters are determined"

    def test_solving_an_underdetermined_problem_says_what_is_free(self) -> None:
        with pytest.raises(UnderdeterminedError, match=r"\+source -spreading"):
            self._problem(known_mw={}).solve()

    def test_stations_sharing_no_event_are_reported(self) -> None:
        first = pd.DataFrame(
            [(e, s, 5.0 + i) for i, e in enumerate(["a1", "a2"]) for s in ["A", "B"]],
            columns=["event", "station", "rhyp"],
        )
        second = pd.DataFrame(
            [(e, s, 50.0 + i) for i, e in enumerate(["b1", "b2"]) for s in ["C", "D"]],
            columns=["event", "station", "rhyp"],
        )
        table = pd.concat([first, second], ignore_index=True)
        table["llpsp"] = -5.0
        problem, _ = plateau_problem(
            table, nodes_km=[1.0, 10.0, 100.0], known_mw={"a1": 3.0}, smoothing=0
        )
        report = problem.check()
        assert not report.determined
        assert {"b1", "b2"} <= set(report.undetermined["source"])
        assert {"C", "D"} <= set(report.undetermined["site"])


class TestHelpers:
    def test_codes_follow_the_given_labels(self) -> None:
        index, labels = codes(["b", "a", "b"], labels=["b", "a"])
        assert index.tolist() == [0, 1, 0]
        assert labels == ("b", "a")
        with pytest.raises(KeyError, match="'c'"):
            codes(["c"], labels=["a"])

    def test_interpolation_is_linear_in_log_distance(self) -> None:
        term = interpolated("g", [1.0, 100.0], "r")
        value = term({"g": jnp.array([0.0, -2.0])}, {"r": jnp.array([10.0])})
        assert float(value[0]) == pytest.approx(-1.0)

    def test_roughness_against_index_and_coordinate(self) -> None:
        params = {"g": jnp.array([0.0, 1.0, 4.0])}
        assert roughness("g", 2)(params).tolist() == pytest.approx([2.0])
        spaced = roughness("g", 1, [0.0, 2.0, 3.0])(params)
        assert spaced.tolist() == pytest.approx([0.5, 3.0])

    def test_constraint_helpers(self) -> None:
        params = {"s": jnp.array([1.0, -1.0, 2.0])}
        assert sum_to_zero("s")(params).tolist() == pytest.approx([2.0])
        assert equal_to("s", [2], [2.0])(params).tolist() == pytest.approx([0.0])


# --------------------------------------------------------------- plateau


def _published() -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    g = pd.read_csv(REFERENCE / "DistanceCorrection.csv")
    s = pd.read_csv(REFERENCE / "StationCorrections.csv", encoding="utf-8-sig")
    corrections = s["Sj"].to_numpy(dtype=np.float64)
    return (
        g["Rn[km]"].to_numpy(dtype=np.float64),
        g["G(Rn)"].to_numpy(dtype=np.float64),
        # COY and UT01 share a published row; one code stands for the site.
        [str(code).split("/")[0] for code in s["Station"]],
        corrections - corrections.mean(),
    )


def _synthetic(
    n_events: int = 250, noise: float = 0.2, seed: int = 1
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Plateaus generated from the published G(R) and S_j, with Gaussian noise."""
    nodes, g, stations, s = _published()
    rng = np.random.default_rng(seed)
    mw = rng.uniform(1.0, 4.0, n_events)
    rows = []
    for i in range(n_events):
        for j in rng.choice(len(stations), int(rng.integers(8, 30)), replace=False):
            r = float(np.exp(rng.uniform(np.log(1.2), np.log(399.0))))
            rows.append((f"ev{i:03d}", stations[j], r, i, j))
    table = pd.DataFrame(rows, columns=["event", "station", "rhyp", "i", "j"])
    table["llpsp"] = (
        1.5 * mw[table["i"]]
        + 9.1
        - _log10_k(None)
        + np.interp(np.log10(table["rhyp"]), np.log10(nodes), g)
        + s[table["j"]]
        + rng.normal(0.0, noise, len(table))
    )
    return table, mw, g, s


@pytest.fixture(scope="module")
def recovered():  # type: ignore[no-untyped-def]
    table, mw, g, s = _synthetic()
    known = {f"ev{i:03d}": float(mw[i]) for i in range(9)}
    nodes = _published()[0]
    result = invert_plateau(table, nodes_km=nodes, known_mw=known)
    return table, mw, g, s, result


class TestPlateauRecovery:
    """Synthetic plateaus from Magna Tables S3 and S4 invert back to them."""

    def test_spreading_is_recovered_within_its_errors(self, recovered) -> None:  # type: ignore[no-untyped-def]
        *_, g, _s, result = recovered
        z = (result.spreading["log10_g"] - g) / result.spreading["stderr"]
        assert np.max(np.abs(z)) < 4.0
        assert np.max(np.abs(result.spreading["log10_g"] - g)) < 0.1

    def test_site_terms_are_recovered_and_sum_to_zero(self, recovered) -> None:  # type: ignore[no-untyped-def]
        *_, s, result = recovered
        z = (result.sites["correction"] - s) / result.sites["stderr"]
        assert float(np.sqrt(np.mean(z**2))) == pytest.approx(1.0, abs=0.25)
        assert result.sites["correction"].sum() == pytest.approx(0.0, abs=1e-10)

    def test_known_moments_hold_and_the_rest_are_recovered(self, recovered) -> None:  # type: ignore[no-untyped-def]
        _, mw, *_, result = recovered
        assert result.events["mw"][:9].to_numpy() == pytest.approx(mw[:9], abs=1e-10)
        z = (result.events["log10_m0"][9:] - (1.5 * mw[9:] + 9.1)) / result.events[
            "stderr"
        ][9:]
        assert float(np.sqrt(np.mean(z**2))) == pytest.approx(1.0, abs=0.25)

    def test_the_misfit_is_the_noise(self, recovered) -> None:  # type: ignore[no-untyped-def]
        *_, result = recovered
        assert result.solution.misfit == pytest.approx(0.2, rel=0.1)

    def test_the_result_feeds_station_moments(self, recovered) -> None:  # type: ignore[no-untyped-def]
        table, mw, *_, result = recovered
        one = table[table["event"] == "ev100"].assign(
            id=lambda t: "XX." + t["station"] + "..HHT"
        )
        event = event_magnitude(
            type("Fit", (), {"table": one, "contributing": ()})(),
            spreading=result.spreading_model(),
            station_corrections=result.station_corrections(),
            min_stations=1,
            outlier_sigma=0,
        )
        assert event.value == pytest.approx(mw[100], abs=0.15)
        moments = station_moments(
            one,
            spreading=result.spreading_model(),
            station_corrections=result.station_corrections(),
        )
        assert moments["mw"].notna().all()

    def test_a_soft_tie_lets_known_moments_move(self) -> None:
        table, mw, *_ = _synthetic(n_events=60, seed=4)
        known = {"ev000": float(mw[0]) + 0.3, "ev001": float(mw[1])}
        result = invert_plateau(
            table, nodes_km=_published()[0], known_mw=known, known_mw_sigma=0.5
        )
        assert result.events["mw"][0] != pytest.approx(mw[0] + 0.3, abs=1e-6)


class TestPlateauOptions:
    def test_station_codes_come_from_ids(self) -> None:
        table, mw, *_ = _synthetic(n_events=40, seed=2)
        expected = tuple(sorted(set(table["station"])))
        table = table.assign(id="UU." + table["station"] + "..HHT").drop(
            columns="station"
        )
        problem, _ = plateau_problem(
            table, nodes_km=_published()[0], known_mw={"ev000": float(mw[0])}
        )
        assert problem.labels["site"] == expected

    def test_distances_beyond_the_nodes_are_refused(self) -> None:
        table, *_ = _synthetic(n_events=20, seed=5)
        with pytest.raises(ValueError, match="outside the nodes"):
            plateau_problem(table, nodes_km=[2.0, 100.0], known_mw={"ev000": 3.0})

    def test_an_unknown_event_is_refused(self) -> None:
        table, *_ = _synthetic(n_events=20, seed=5)
        with pytest.raises(KeyError, match="nope"):
            plateau_problem(table, nodes_km=_published()[0], known_mw={"nope": 3.0})

    def test_the_l_curve_trades_misfit_for_roughness(self) -> None:
        table, mw, *_ = _synthetic(n_events=80, seed=6)
        curve = scan_smoothing(
            table,
            [0.01, 1.0, 100.0],
            nodes_km=_published()[0],
            known_mw={"ev000": float(mw[0])},
        )
        assert curve["misfit"].is_monotonic_increasing
        assert curve["roughness"].is_monotonic_decreasing
