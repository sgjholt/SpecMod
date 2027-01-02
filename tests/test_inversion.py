"""specmod.inversion: the solver, the identifiability check, the plateau inversion.

The solver tests fit a straight line, y = a + b*x + noise, where least squares
has a closed-form answer to compare against.

The plateau tests make synthetic plateaus from known values,

    log10 Ω_ij = log10 M0_i - log10(4π rho beta³ R0 / (R_θφ F)) + g(R_ij) + S_j + ε_ij,

the second term the moment conversion constant with R0 = 1 km (rho and beta
the density and shear velocity at the source, R_θφ the average radiation
pattern, F the free-surface factor), g = log10 G at distance nodes, S_j the
station corrections published for Magna (Tables S3 and S4), and ε Gaussian
noise; then check that the inversion returns those values within its own
standard errors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

jax = pytest.importorskip("jax", reason="optional extra: specmod[inversion]")
jnp = pytest.importorskip("jax.numpy")

from specmod.inversion import (  # noqa: E402
    Problem,
    Term,
    UnderdeterminedError,
    bootstrap_plateau,
    coverage,
    distance_nodes,
    hard,
    invert_plateau,
    node_diagnostics,
    pick_smoothing,
    plateau_problem,
    plot_coverage,
    soft,
    with_nodes,
)
from specmod.inversion.anchors import hutton_boore_1987  # noqa: E402
from specmod.inversion.bootstrap import multiplicities, resample  # noqa: E402
from specmod.inversion.plateau import _log10_conversion  # noqa: E402
from specmod.inversion.terms import (  # noqa: E402
    codes,
    dtd,
    equal_to,
    indexed,
    interpolated,
    roughness,
    sum_to_zero,
    value_at,
)
from specmod.magnitude import (  # noqa: E402
    LayeredMedium,
    event_magnitude,
    source_constants,
    station_moments,
)

REFERENCE = Path(__file__).resolve().parents[1] / "studies" / "magna_2020" / "reference"


#: The Magna inversion's raw smoothing: factor 1.35 on DᵀD rows. The Magna-table
#: tests reproduce it, so they set the operator and form the factor belongs to.
MAGNA_SMOOTHING: dict[str, Any] = {
    "smoothing": 1.35,
    "smoothing_operator": "dtd",
    "smoothing_form": "rows",
}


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
    """Least squares over y = a + b*x: the answer, its errors, constraints, weights,
    nonlinear terms, and the errors raised for bad input.
    """

    def test_a_line_matches_ordinary_least_squares(self) -> None:
        """Parameters and standard errors equal the closed form:
        [a, b] = (XᵀX)⁻¹Xᵀy and cov = s²(XᵀX)⁻¹ with s² = RSS/(n - 2). A linear
        problem converges within two Gauss-Newton steps.
        """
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
        """With a + b = 2 as a hard constraint, the solution meets it to rounding:
        Lagrange multipliers hold it exactly, whatever the data prefer.
        """
        x, y = _line()
        solution = _line_problem(
            x, y, constraints=[hard("sum", lambda p: p["a"] + p["b"] - 2.0)]
        ).solve()
        total = solution.parameters["a"][0] + solution.parameters["b"][0]
        assert total == pytest.approx(2.0, abs=1e-12)

    def test_a_tight_soft_constraint_approaches_the_hard_one(self) -> None:
        """The same equation, a + b - 2 = 0, as a soft constraint with sigma 1e-6 costs
        1e12 per unit violation, so it reproduces the hard constraint's answer to
        1e-6. Soft and hard differ only in strength.
        """
        x, y = _line()
        rule = lambda p: p["a"] + p["b"] - 2.0  # noqa: E731
        exact = _line_problem(x, y, constraints=[hard("sum", rule)]).solve()
        near = _line_problem(x, y, constraints=[soft("sum", rule, 1e-6)]).solve()
        assert near.parameters["a"][0] == pytest.approx(
            exact.parameters["a"][0], abs=1e-6
        )

    def test_a_loose_soft_constraint_barely_moves_the_fit(self) -> None:
        """With sigma 1e3 the soft constraint costs almost nothing, so the slope is the
        unconstrained one.
        """
        x, y = _line()
        free = _line_problem(x, y).solve()
        loose = _line_problem(
            x, y, constraints=[soft("sum", lambda p: p["a"] + p["b"] - 2.0, 1e3)]
        ).solve()
        assert loose.parameters["b"][0] == pytest.approx(
            free.parameters["b"][0], abs=1e-6
        )

    def test_a_nonlinear_term_converges(self) -> None:
        """y = A*exp(-k*x) is nonlinear in k. Gauss-Newton from A = 1, k = 0.3 must
        reach the values the data were made with, A = 2 and k = 0.7.
        """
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
        """A point offset by 5 but given sigma 1e6 carries weight 1e-12, so it must not
        pull the slope from 0.3: residuals are divided by sigma.
        """
        x, y = _line()
        y = y.copy()
        y[0] += 5.0
        sigma = np.ones_like(x)
        sigma[0] = 1e6
        solution = _line_problem(x, y, sigma=sigma).solve(scale_covariance=False)
        assert solution.parameters["b"][0] == pytest.approx(0.3, abs=0.02)

    def test_the_caller_s_precision_setting_is_restored(self) -> None:
        """solve() turns on 64-bit JAX only inside its own call; the caller's setting is
        the same afterwards.
        """
        before = bool(jax.config.jax_enable_x64)
        _line_problem(*_line()).solve()
        assert bool(jax.config.jax_enable_x64) == before

    def test_a_term_of_the_wrong_shape_is_named(self) -> None:
        """A term returning one value instead of one per observation raises, naming the
        term, rather than broadcasting silently.
        """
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
        """A term reading a column the data lack raises KeyError naming the term."""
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
        """Text columns cannot become JAX arrays; they are left out of ``data`` instead
        of raising, so a fit table can be passed whole.
        """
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
    """Six events at each of four stations, distances 2-90 km: every station records
    every event, so the event-station graph is connected.
    """
    rng = np.random.default_rng(seed)
    events = [f"e{i}" for i in range(6)]
    stations = ["A", "B", "C", "D"]
    rows = [(e, s, float(rng.uniform(2.0, 90.0))) for e in events for s in stations]
    return pd.DataFrame(rows, columns=["event", "station", "rhyp"])


class TestIdentifiability:
    """Which parameter combinations the data leave free.

    In the plateau model, log10 Ω = source_i + g(R) + S_j: adding c to every
    source value and subtracting it from every node of g changes no prediction,
    and neither does moving c between g and every S_j. The check must find these
    directions, name them, and make solve() refuse, before any answer is given.
    """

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
        """Written by hand from terms, with no constraints: exactly two free directions,
        named as the uniform shifts "+source -spreading" and "+spreading -site".
        """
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
        """One event of known Mw fixes the source-spreading shift and ΣS_j = 0 fixes the
        spreading-site shift, so nothing is left free.
        """
        report = self._problem(known_mw={"e0": 3.0}).check()
        assert report.determined
        assert str(report) == f"all {report.n_parameters} parameters are determined"

    def test_solving_an_underdetermined_problem_says_what_is_free(self) -> None:
        """Without a known Mw there are infinitely many equally good answers; solve()
        raises, and the message names the free shift.
        """
        with pytest.raises(UnderdeterminedError, match=r"\+source -spreading"):
            self._problem(known_mw={}).solve()

    def test_stations_sharing_no_event_are_reported(self) -> None:
        """Stations C and D record only events b1 and b2, which A and B never record.
        The known Mw of a1 cannot reach that group, so b1, b2, C and D are reported
        as undetermined.
        """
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
    """Terms and constraints from specmod.inversion.terms, against values worked by
    hand.
    """

    def test_codes_follow_the_given_labels(self) -> None:
        """Integer codes follow the order of the labels given, and a value missing from
        them is named.
        """
        index, labels = codes(["b", "a", "b"], labels=["b", "a"])
        assert index.tolist() == [0, 1, 0]
        assert labels == ("b", "a")
        with pytest.raises(KeyError, match="'c'"):
            codes(["c"], labels=["a"])

    def test_interpolation_is_linear_in_log_distance(self) -> None:
        """Nodes at 1 and 100 km with g = 0 and -2: 10 km is halfway in log10 R, so
        g = -1.
        """
        term = interpolated("g", [1.0, 100.0], "r")
        value = term({"g": jnp.array([0.0, -2.0])}, {"r": jnp.array([10.0])})
        assert float(value[0]) == pytest.approx(-1.0)

    def test_roughness_against_index_and_coordinate(self) -> None:
        """Values 0, 1, 4: the second difference is 4 - 2*1 + 0 = 2. At positions 0, 2,
        3 the first divided differences are (1 - 0)/2 and (4 - 1)/1.
        """
        params = {"g": jnp.array([0.0, 1.0, 4.0])}
        assert roughness("g", 2)(params).tolist() == pytest.approx([2.0])
        spaced = roughness("g", 1, [0.0, 2.0, 3.0])(params)
        assert spaced.tolist() == pytest.approx([0.5, 3.0])

    def test_dtd_is_the_lininvbox_operator(self) -> None:
        """dtd(v) equals DᵀD*v, D the nxn first-difference matrix with a zero last row:
        the smoothing lininvbox applies, second differences inside and first
        differences at the ends.
        """
        values = jnp.array([0.0, 1.0, 4.0, 9.0])
        n = values.size
        d = np.zeros((n, n))
        d[np.arange(n - 1), np.arange(n - 1)] = -1.0
        d[np.arange(n - 1), np.arange(1, n)] = 1.0
        expected = (d.T @ d) @ np.asarray(values)
        assert dtd("g")({"g": values}).tolist() == pytest.approx(expected.tolist())

    def test_constraint_helpers(self) -> None:
        """sum_to_zero of (1, -1, 2) is 2; equal_to(s[2] = 2) is met, so it gives 0."""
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
    """Plateaus from the published G(R) and S_j.

    log10 Ω = 1.5*Mw + 9.1 - log10 C + g(R) + S_j + ε, C the moment conversion
    constant, with g and S_j from Magna
    Tables S3 and S4 (S_j shifted to sum to zero), Mw uniform on 1-4, 8-29
    stations per event at distances log-uniform on 1.2-399 km, and ε normal with
    standard deviation ``noise``. Returns the table, Mw, g and S_j.
    """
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
        - _log10_conversion(None)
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
    result = invert_plateau(table, nodes_km=nodes, known_mw=known, **MAGNA_SMOOTHING)
    return table, mw, g, s, result


class TestPlateauRecovery:
    """Synthetic plateaus (250 events, noise 0.2, nine of known Mw) invert back to
    the values that made them.

    A correct inversion returns each value within its standard errors, so
    z = (estimate - truth) / stderr is of order 1, and its misfit equals the
    noise. Errors much smaller than the misfit would be overconfident; much
    larger, wasteful.
    """

    def test_spreading_is_recovered_within_its_errors(self, recovered) -> None:  # type: ignore[no-untyped-def]
        """Every node of g within 4 standard errors, and within 0.1 in log10 G, of the
        published curve, including its rise between 107 and 139 km.
        """
        *_, g, _s, result = recovered
        z = (result.spreading["log10_g"] - g) / result.spreading["stderr"]
        assert np.max(np.abs(z)) < 4.0
        assert np.max(np.abs(result.spreading["log10_g"] - g)) < 0.1

    def test_site_terms_are_recovered_and_sum_to_zero(self, recovered) -> None:  # type: ignore[no-untyped-def]
        """The z values of S_j have a root mean square near 1, and ΣS_j = 0 holds to
        rounding (a hard constraint).
        """
        *_, s, result = recovered
        z = (result.sites["correction"] - s) / result.sites["stderr"]
        assert float(np.sqrt(np.mean(z**2))) == pytest.approx(1.0, abs=0.25)
        assert result.sites["correction"].sum() == pytest.approx(0.0, abs=1e-10)

    def test_known_moments_hold_and_the_rest_are_recovered(self, recovered) -> None:  # type: ignore[no-untyped-def]
        """The nine tied events keep their Mw exactly; the others come back with z root
        mean square near 1. Without a medium every event has the same density and
        velocity.
        """
        _, mw, *_, result = recovered
        assert result.events["mw"][:9].to_numpy() == pytest.approx(mw[:9], abs=1e-10)
        z = (result.events["log10_m0"][9:] - (1.5 * mw[9:] + 9.1)) / result.events[
            "stderr"
        ][9:]
        assert float(np.sqrt(np.mean(z**2))) == pytest.approx(1.0, abs=0.25)
        assert set(result.events["medium"]) == {"constant"}

    def test_the_misfit_is_the_noise(self, recovered) -> None:  # type: ignore[no-untyped-def]
        """The root mean square residual is the 0.2 noise within 10%: the model neither
        underfits nor absorbs the noise.
        """
        *_, result = recovered
        assert result.solution.misfit == pytest.approx(0.2, rel=0.1)
        assert result.smoothing == 1.35
        assert result.l_curve is None

    def test_the_result_feeds_station_moments(self, recovered) -> None:  # type: ignore[no-untyped-def]
        """The inverted G(R) and S_j, passed to event_magnitude, give event ev100's Mw
        back within 0.15: the output plugs into the magnitude code unchanged.
        """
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
        """A known Mw given 0.3 too high and tied within 0.5 units is pulled towards the
        data instead of held.
        """
        table, mw, *_ = _synthetic(n_events=60, seed=4)
        known = {"ev000": float(mw[0]) + 0.3, "ev001": float(mw[1])}
        result = invert_plateau(
            table,
            nodes_km=_published()[0],
            known_mw=known,
            known_mw_sigma=0.5,
            **MAGNA_SMOOTHING,
        )
        assert result.events["mw"][0] != pytest.approx(mw[0] + 0.3, abs=1e-6)

    def test_separate_difference_rows_recover_it_too(self) -> None:
        """The other smoothing form, separate first- and second-difference rows, also
        recovers g within 4 standard errors.
        """
        table, mw, g, _ = _synthetic(n_events=150, seed=7)
        result = invert_plateau(
            table,
            nodes_km=_published()[0],
            known_mw={f"ev{i:03d}": float(mw[i]) for i in range(5)},
            smoothing=1.35,
            smoothing_operator="differences",
            smoothing_form="rows",
        )
        z = (result.spreading["log10_g"] - g) / result.spreading["stderr"]
        assert np.max(np.abs(z)) < 4.0


class TestPlateauOptions:
    """Inputs and options of plateau_problem."""

    def test_station_codes_come_from_ids(self) -> None:
        """Without a station column the site labels come from ``NET.STA.LOC.CHA``
        ids, as in a fit table, and keep the network: ``UU.STA``.
        """
        table, mw, *_ = _synthetic(n_events=40, seed=2)
        expected = tuple(sorted("UU." + s for s in set(table["station"])))
        table = table.assign(id="UU." + table["station"] + "..HHT").drop(
            columns="station"
        )
        problem, _ = plateau_problem(
            table,
            nodes_km=_published()[0],
            known_mw={"ev000": float(mw[0])},
            smoothing=1.0,
        )
        assert problem.labels["site"] == expected

    def test_default_nodes_span_the_data_evenly_in_log_distance(self) -> None:
        """nodes_km=None places n_nodes from the shortest distance to the longest,
        evenly in log10 R.
        """
        table, mw, *_ = _synthetic(n_events=40, seed=2)
        problem, _ = plateau_problem(
            table, known_mw={"ev000": float(mw[0])}, n_nodes=12, smoothing=1.0
        )
        nodes = np.asarray(problem.labels["spreading"])
        assert nodes.size == 12
        assert nodes[0] == pytest.approx(table["rhyp"].min())
        assert nodes[-1] == pytest.approx(table["rhyp"].max())
        assert np.diff(np.log10(nodes)) == pytest.approx(
            np.full(11, np.log10(nodes[1] / nodes[0]))
        )

    def test_distances_beyond_the_nodes_are_refused(self) -> None:
        """A distance outside the nodes would be extrapolated as a constant; it raises
        instead.
        """
        table, *_ = _synthetic(n_events=20, seed=5)
        with pytest.raises(ValueError, match="outside the nodes"):
            plateau_problem(
                table, nodes_km=[2.0, 100.0], known_mw={"ev000": 3.0}, smoothing=1.0
            )

    def test_an_unknown_event_is_refused(self) -> None:
        """A known Mw for an event with no observations raises, naming it."""
        table, *_ = _synthetic(n_events=20, seed=5)
        with pytest.raises(KeyError, match="nope"):
            plateau_problem(
                table, nodes_km=_published()[0], known_mw={"nope": 3.0}, smoothing=1.0
            )

    def test_interpolation_in_distance_reads_back_the_same_way(self) -> None:
        """Inverted with g linear in R, the returned spreading model interpolates
        linearly in R too: at 30 and 33 km it equals np.interp over the nodes.
        """
        table, mw, *_ = _synthetic(n_events=60, seed=8)
        result = invert_plateau(
            table,
            nodes_km=_published()[0],
            known_mw={"ev000": float(mw[0])},
            **MAGNA_SMOOTHING,
            interpolation="distance",
        )
        model = result.spreading_model()
        assert model.interpolation == "distance"
        r = np.array([30.0, 33.0])
        expected = np.interp(
            r, result.spreading["distance_km"], result.spreading["log10_g"]
        )
        assert np.log10(model(r)) == pytest.approx(expected)


class TestSourceMedium:
    """Density and velocity at each event's source depth from a layered medium.

    The moment conversion constant 4*pi*rho*beta³*R0/(R_θφ*F) depends on the
    density rho and velocity beta at the source. The plateaus are made with
    each event's own: shallow events (2 km) in the top layer, deep ones (9 km)
    in the bottom, 0.29 apart in its log10, 0.19 in Mw. Inverted with the same
    medium, the two groups must come back without that offset.
    """

    def test_each_event_takes_its_own_constants(self) -> None:
        """Labels name each event's layer and depth, an event without a depth falls
        back to the constant density and velocity, and the mean Mw error of deep
        and shallow events agrees within 0.05.
        """
        medium = LayeredMedium(
            tops_km=(0.0, 5.0), velocity=(3000.0, 3600.0), density=(2500.0, 2800.0)
        )
        table, mw, _g, _s = _synthetic(n_events=80, seed=9)
        depth = np.where(np.arange(80) % 2 == 0, 2.0, 9.0)
        table["depth_km"] = depth[table["i"]]
        table.loc[table["i"] == 79, "depth_km"] = np.nan
        k = np.array(
            [
                _log10_conversion(source_constants(medium, d, fallback=None)[0])
                if np.isfinite(d)
                else _log10_conversion(None)
                for d in depth[table["i"]]
            ]
        )
        table["llpsp"] = table["llpsp"] + _log10_conversion(None) - k
        result = invert_plateau(
            table,
            nodes_km=_published()[0],
            known_mw={"ev000": float(mw[0]), "ev001": float(mw[1])},
            medium=medium,
            **MAGNA_SMOOTHING,
        )
        assert result.events["medium"][0] == "layered at 2 km"
        assert result.events["medium"][1] == "layered at 9 km"
        assert result.events["medium"][79] == "constant (no source depth)"
        # Deep events' moment conversion constant is 0.29 larger in log10
        # than shallow ones', 0.19 in Mw.
        # Taken per event, the two groups come back without that offset.
        error = (result.events["mw"] - mw).to_numpy()[2:79]
        deep = (depth == 9.0)[2:79]
        assert abs(error[deep].mean() - error[~deep].mean()) < 0.05

    def test_a_medium_needs_depths(self) -> None:
        """A medium without a depth column raises, naming the column."""
        medium = LayeredMedium(tops_km=(0.0,), velocity=(3500.0,), density=(2700.0,))
        table, mw, *_ = _synthetic(n_events=20, seed=3)
        with pytest.raises(ValueError, match="depth_km"):
            plateau_problem(
                table,
                nodes_km=_published()[0],
                known_mw={"ev000": float(mw[0])},
                medium=medium,
                smoothing=1.0,
            )


@pytest.fixture(scope="module")
def automatic():  # type: ignore[no-untyped-def]
    """One automatic inversion (80 events, default factors), shared by the
    smoothing tests.
    """
    table, mw, *_ = _synthetic(n_events=80, seed=6)
    options = {"nodes_km": _published()[0], "known_mw": {"ev000": float(mw[0])}}
    return table, options, invert_plateau(table, **options)


class TestSmoothingChoice:
    """The smoothing weight chosen from the L-curve.

    For each factor the inversion gives a mean square residual and a roughness
    (norm of the second differences of g). The pick is the factor where the
    curve of log roughness against log residual bends most.
    """

    def test_the_l_curve_trades_misfit_for_roughness(self, automatic) -> None:  # type: ignore[no-untyped-def]
        """More smoothing can only raise the residual and lower the roughness, so both
        change monotonically with the factor.
        """
        *_, result = automatic
        curve = result.l_curve.table
        assert curve["mse"].is_monotonic_increasing
        assert curve["roughness"].is_monotonic_decreasing

    def test_auto_uses_the_pick(self, automatic) -> None:  # type: ignore[no-untyped-def]
        """smoothing="auto" inverts with the factor the L-curve picked, one of those
        scanned.
        """
        *_, result = automatic
        assert result.smoothing == result.l_curve.pick
        assert result.smoothing in set(result.l_curve.table["smoothing"])

    def test_a_number_overrides_the_pick(self, automatic) -> None:  # type: ignore[no-untyped-def]
        """A number is used as given."""
        table, options, _ = automatic
        chosen = invert_plateau(table, smoothing=2.0, **options)
        assert chosen.smoothing == 2.0

    def test_the_pick_is_the_corner(self) -> None:
        """A curve built by hand, flat in residual for four factors and then flat in
        roughness, has its corner at the fifth factor.
        """
        factors = np.geomspace(0.01, 100.0, 9)
        mse = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 3.0, 6.0, 12.0])
        roughness = np.array([12.0, 6.0, 3.0, 1.5, 1.0, 1.0, 1.0, 1.0, 1.0])
        table = pd.DataFrame({"smoothing": factors, "mse": mse, "roughness": roughness})
        assert pick_smoothing(table) == pytest.approx(factors[4])

    def test_the_curve_plots_with_its_pick(self, automatic) -> None:  # type: ignore[no-untyped-def]
        """The plot marks the pick and the factor chosen by hand."""
        import matplotlib  # noqa: PLC0415

        matplotlib.use("Agg")
        *_, result = automatic
        ax = result.l_curve.plot(chosen=1.35)
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert labels[0].startswith("pick")
        assert labels[1] == "chosen 1.35"


class TestCoverage:
    """Counts of what the observations reach, on tables small enough to check by
    hand.
    """

    def test_counts_per_interval_station_and_event(self) -> None:
        """Five rows, nodes 1, 10, 100, 1000 km: 2, 3 and 0 observations per interval;
        station X has two events, the nearest at 2 km; event c one station.
        """
        table = pd.DataFrame(
            {
                "event": ["a", "a", "b", "b", "c"],
                "station": ["X", "Y", "X", "Z", "Z"],
                "rhyp": [2.0, 20.0, 3.0, 50.0, 90.0],
            }
        )
        report = coverage(table, [1.0, 10.0, 100.0, 1000.0])
        assert report.by_node["observations"].tolist() == [2, 3, 0]
        assert report.by_node["events"].tolist() == [2, 3, 0]
        assert len(report.empty_intervals) == 1
        x = report.by_station.set_index("station").loc["X"]
        assert (x["observations"], x["events"], x["min_km"]) == (2, 2, 2.0)
        assert report.by_event.set_index("event").loc["c", "stations"] == 1
        assert report.connected

    def test_groups_that_share_no_event_are_separated(self) -> None:
        """Event a at X and Y, event b at Z and W: two groups, so corrections at X, Y
        and at Z, W have no common level.
        """
        table = pd.DataFrame(
            {
                "event": ["a", "a", "b", "b"],
                "station": ["X", "Y", "Z", "W"],
                "rhyp": [2.0, 20.0, 3.0, 50.0],
            }
        )
        report = coverage(table)
        assert not report.connected
        assert sorted(report.groups) == [(("a",), ("X", "Y")), (("b",), ("W", "Z"))]

    def test_distance_nodes(self) -> None:
        """Nodes evenly spaced in log10 R between the data's extremes, or from a given
        lower limit; a single distance cannot span any.
        """
        nodes = distance_nodes([5.0, 50.0, 500.0], 3)
        assert nodes.tolist() == pytest.approx([5.0, 50.0, 500.0])
        assert distance_nodes([5.0, 50.0], 2, low=1.0)[0] == 1.0
        with pytest.raises(ValueError, match="low < high"):
            distance_nodes([5.0], 2)

    def test_the_coverage_plot(self) -> None:
        """The coverage plot has its two panels."""
        import matplotlib  # noqa: PLC0415

        matplotlib.use("Agg")
        table, *_ = _synthetic(n_events=10, seed=1)
        fig = plot_coverage(table, _published()[0])
        assert len(fig.axes) == 2


def test_a_pick_at_the_end_of_the_scan_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pick at the smallest or largest factor scanned may lie outside the range
    where the corner is; scan_smoothing warns.
    """
    from specmod.inversion import plateau  # noqa: PLC0415

    table, mw, *_ = _synthetic(n_events=30, seed=11)
    monkeypatch.setattr(
        plateau, "pick_smoothing", lambda t: float(t["smoothing"].iloc[-1])
    )
    with pytest.warns(UserWarning, match="end of the factors"):
        plateau.scan_smoothing(
            table,
            [0.1, 1.0, 10.0],
            nodes_km=_published()[0],
            known_mw={"ev000": float(mw[0])},
        )


# ----------------------------------------------------- bootstrap, nodes, anchor


class TestBootstrap:
    """Error bars from the spread over resampled data.

    For least squares with Gaussian noise the bootstrap should agree with the
    analytic standard errors, which gives a check that needs no formula of
    its own: resampling whole events must reproduce the errors the normal
    matrix gives.
    """

    def test_it_agrees_with_the_analytic_errors(self) -> None:
        """50 events, 20 draws: the bootstrap standard error of every node of g
        is within a factor 1.7 of the analytic one (20 draws estimate a
        standard deviation to about 16%)."""
        table, mw, *_ = _synthetic(n_events=50, seed=12)
        options = {
            "nodes_km": _published()[0],
            "known_mw": {f"ev{i:03d}": float(mw[i]) for i in range(5)},
            **MAGNA_SMOOTHING,
        }
        analytic = invert_plateau(table, **options).spreading["stderr"].to_numpy()
        drawn = bootstrap_plateau(table, draws=20, seed=0, **options)
        ratio = drawn.table("spreading")["stderr"].to_numpy() / analytic
        assert np.all((ratio > 1 / 1.7) & (ratio < 1.7))
        assert drawn.failed == 0

    def test_events_are_drawn_whole_and_known_ones_always(self) -> None:
        """A draw by event keeps each event's rows together, holds every event
        in ``always``, and has as many events as the table."""
        table, *_ = _synthetic(n_events=30, seed=13)
        sample = resample(table, np.random.default_rng(1), always=["ev000", "ev001"])
        assert {"ev000", "ev001"} <= set(sample["event"])
        assert sample["event"].nunique() <= 30
        per_event = table.groupby("event").size()
        for event, n in sample.groupby("event").size().items():
            assert n % per_event[event] == 0 or event in {"ev000", "ev001"}

    def test_draws_as_weights_match_draws_as_tables(self) -> None:
        """A draw expressed as weights on the original rows: every row of a
        drawn event carries the number of times its event was drawn; the
        rows of an event kept in every draw are redrawn among themselves, so
        their weights sum to the event's size; single-row draws sum to the
        table's size."""
        table, *_ = _synthetic(n_events=30, seed=13)
        counts = multiplicities(table, np.random.default_rng(2), always=["ev000"])
        for event, rows in table.groupby("event").groups.items():
            c = counts[np.asarray([table.index.get_loc(i) for i in rows])]
            if event == "ev000":
                assert c.sum() == len(rows)
            else:
                assert len(set(c.tolist())) == 1
        rows = multiplicities(table, np.random.default_rng(2), groups=None)
        assert rows.sum() == len(table)

    def test_rows_can_be_drawn_singly(self) -> None:
        """With groups=None single observations are drawn, the table's size."""
        table, *_ = _synthetic(n_events=30, seed=13)
        sample = resample(table, np.random.default_rng(1), groups=None)
        assert len(sample) == len(table)


def _bent(seed: int = 3) -> tuple[pd.DataFrame, dict[str, float], Any]:
    """Plateaus whose log10 G is -log10 R plus a 0.4 bump at 60 km, 0.08 wide in
    log10 R: a bend that straight lines between coarse nodes cannot follow."""

    def g_true(r: Any) -> Any:
        return -np.log10(r) + 0.4 * np.exp(
            -(((np.log10(r) - np.log10(60)) / 0.08) ** 2)
        )

    rng = np.random.default_rng(seed)
    mw = rng.uniform(1, 4, 200)
    site = rng.normal(0, 0.2, 30)
    site -= site.mean()
    rows = [
        (
            f"e{i:03d}",
            f"S{j:02d}",
            float(np.exp(rng.uniform(np.log(5), np.log(300)))),
            i,
            j,
        )
        for i in range(200)
        for j in rng.choice(30, 12, replace=False)
    ]
    table = pd.DataFrame(rows, columns=["event", "station", "rhyp", "i", "j"])
    table["llpsp"] = (
        1.5 * mw[table["i"]]
        + 9.1
        - _log10_conversion(None)
        + g_true(table["rhyp"])
        + site[table["j"]]
        + rng.normal(0, 0.15, len(table))
    )
    return table, {f"e{i:03d}": float(mw[i]) for i in range(5)}, g_true


class TestNodeDiagnostics:
    """Where the data support more nodes, or fewer.

    Between two nodes g is a straight line. If the true curve bends there,
    the residuals show a bump across the interval, c in
    residual = a + b*t + c*t*(1 - t). The diagnostics test c against its
    error and suggest a node in the middle where it is significant; they also
    mark nodes that sit on the line through their neighbours, which could go.
    """

    def test_the_bend_is_found_where_it_is(self) -> None:
        """Eight coarse nodes from 5 to 300 km: the intervals either side of
        60 km have |bend_t| above 3 and get a suggested node; intervals far
        from the bump do not."""
        table, known, _ = _bent()
        coarse = np.geomspace(5, 300, 8)
        result = invert_plateau(table, nodes_km=coarse, known_mw=known, smoothing=0)
        intervals, _ = node_diagnostics(result)
        flagged = intervals[intervals["split_km"].notna()]
        assert len(flagged) >= 1
        assert ((flagged["low_km"] < 100) & (flagged["high_km"] > 30)).all()
        assert intervals.loc[0, "split_km"] != intervals.loc[0, "split_km"]  # nan

    def test_adding_the_suggested_nodes_fits_better(self) -> None:
        """With the suggested nodes added, the misfit drops."""
        table, known, _ = _bent()
        coarse = np.geomspace(5, 300, 8)
        before = invert_plateau(table, nodes_km=coarse, known_mw=known, smoothing=0)
        intervals, _ = node_diagnostics(before)
        refined = with_nodes(coarse, add=intervals["split_km"])
        after = invert_plateau(table, nodes_km=refined, known_mw=known, smoothing=0)
        assert refined.size > coarse.size
        assert after.solution.misfit < before.solution.misfit

    def test_nodes_on_a_straight_curve_are_removable(self) -> None:
        """For the published g, sampled with nodes that add nothing between
        already-straight stretches, interior nodes within their error of the
        line through their neighbours are marked removable."""
        table, mw, *_ = _synthetic(n_events=150, seed=14)
        result = invert_plateau(
            table,
            nodes_km=_published()[0],
            known_mw={"ev000": float(mw[0])},
            **MAGNA_SMOOTHING,
        )
        _, nodes = node_diagnostics(result)
        assert not nodes["removable"].iloc[0]
        assert not nodes["removable"].iloc[-1]
        assert nodes["removable"].iloc[1:-1].any()

    def test_with_nodes(self) -> None:
        """Nodes are added and removed by value; the end nodes stay."""
        assert with_nodes([1, 10, 100], add=[30.0, np.nan], remove=[10]).tolist() == [
            1,
            30,
            100,
        ]
        with pytest.raises(ValueError, match="not a node"):
            with_nodes([1, 10, 100], remove=[5])
        with pytest.raises(ValueError, match="first and last"):
            with_nodes([1, 10, 100], remove=[100])


class TestAnchor:
    """A local-magnitude correction fixed at one distance.

    In log10 A = log10 A0(R) + ML - S_j, adding c to every ML and taking it
    from log10 A0 changes nothing; fixing log10 A0 at one distance removes
    that freedom. Hutton and Boore (1987) give -log10 A0 = 3.0 at 100 km, the
    definition of ML.
    """

    def test_hutton_and_boore(self) -> None:
        """3.0 at 100 km, and 1.99 at 17 km from
        1.11 log10(r/100) + 0.00189 (r - 100) + 3.0."""
        assert hutton_boore_1987(100.0) == pytest.approx(3.0)
        assert hutton_boore_1987(17.0) == pytest.approx(1.989, abs=1e-3)

    def test_an_anchor_fixes_the_level(self) -> None:
        """Synthetic amplitudes from a known log10 A0: with no ML fixed, the
        problem is underdetermined; with log10 A0(100 km) fixed to the true
        value it is determined, and the curve and the ML come back."""
        rng = np.random.default_rng(15)
        nodes = np.array([10.0, 30.0, 100.0, 200.0])
        true_a0 = -hutton_boore_1987(nodes)
        ml = rng.uniform(1, 4, 40)
        rows = [(i, float(r)) for i in range(40) for r in rng.uniform(10, 200, 10)]
        event = np.array([i for i, _ in rows])
        r = np.array([d for _, d in rows])
        log_a = np.interp(r, nodes, true_a0) + ml[event] + rng.normal(0, 0.05, r.size)

        def problem(constraints: list) -> Problem:  # type: ignore[type-arg]
            return Problem(
                parameters={"a0": nodes.tolist(), "ml": list(range(40))},
                terms=[
                    Term("distance", interpolated("a0", nodes, "r", log=False)),
                    Term("magnitude", indexed("ml", "event")),
                ],
                data={"r": r, "event": event},
                observed=log_a,
                constraints=constraints,
            )

        assert "+a0 -ml" in problem([]).check().trade_offs
        anchor = hard("ML at 100 km", value_at("a0", nodes, 100.0, -3.0, log=False))
        solution = problem([anchor]).solve()
        assert solution.parameters["a0"][2] == pytest.approx(-3.0, abs=1e-12)
        assert solution.parameters["a0"] == pytest.approx(true_a0, abs=0.05)
        assert solution.parameters["ml"] == pytest.approx(ml, abs=0.1)

    def test_an_anchor_outside_the_nodes_is_refused(self) -> None:
        with pytest.raises(ValueError, match="outside the nodes"):
            value_at("a0", [10.0, 100.0], 300.0, -3.0)
