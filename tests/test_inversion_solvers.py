"""specmod.inversion.solvers: misfits and algorithms chosen separately.

Most tests fit y = 1 + 0.5*x + ε, ε normal with standard deviation 0.1,
sometimes with a few points moved by ±3 ("outliers"). The misfit decides
what a residual u = (y - prediction) / (sigma*scale) costs (u² for least squares,
less than u² for large |u| under Huber and L1); the algorithm decides how the
total is minimised. Each test checks one property a modeller relies on when
choosing between them.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("jax", reason="optional extra: specmod[inversion]")
import jax.numpy as jnp

from specmod.inversion import (
    LBFGS,
    ConjugateGradients,
    CustomMisfit,
    Direct,
    Huber,
    Metropolis,
    Problem,
    Term,
    hard,
    soft,
)
from specmod.inversion.solvers import Algorithm, Objective, Result


def _line(
    outliers: int = 0, seed: int = 0, n: int = 80
) -> tuple[np.ndarray, np.ndarray]:
    """y = 1 + 0.5*x + ε on 0 ≤ x ≤ 10, with ``outliers`` points moved by ±3."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 10.0, n)
    y = 1.0 + 0.5 * x + rng.normal(0.0, 0.1, n)
    if outliers:
        bad = rng.choice(n, outliers, replace=False)
        y[bad] += rng.choice([-1.0, 1.0], outliers) * 3.0
    return x, y


def _problem(x: np.ndarray, y: np.ndarray, **kw: object) -> Problem:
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


def _values(solution) -> np.ndarray:  # type: ignore[no-untyped-def]
    return np.array([solution.parameters["a"][0], solution.parameters["b"][0]])


class TestMisfits:
    """What each misfit does to the answer and to the standard errors."""

    def test_least_squares_is_the_default(self) -> None:
        """solve() with no arguments is least squares by the direct solve."""
        x, y = _line()
        default = _problem(x, y).solve()
        named = _problem(x, y).solve("least_squares", "direct")
        assert _values(default) == pytest.approx(_values(named), abs=1e-12)
        assert default.method == "least_squares, direct"

    def test_huber_resists_outliers(self) -> None:
        """With eight points moved by ±3, Huber's largest parameter error is less than
        half of least squares'. Its scale, estimated from the residuals' median
        absolute deviation, is near the true 0.1, and it gives standard errors.
        """
        x, y = _line(outliers=8)
        ls = _values(_problem(x, y).solve())
        robust = _problem(x, y).solve("huber")
        truth = np.array([1.0, 0.5])
        assert np.abs(_values(robust) - truth).max() < np.abs(ls - truth).max() / 2
        assert robust.scale == pytest.approx(0.1, rel=0.3)
        assert np.isfinite(robust.stderr["b"]).all()

    def test_huber_errors_match_least_squares_on_clean_data(self) -> None:
        """With delta so large that no residual is down-weighted, Huber is least
        squares, and its asymptotic standard error agrees with the least-squares one
        within 10%.
        """
        x, y = _line()
        ls = _problem(x, y).solve()
        robust = _problem(x, y).solve(Huber(delta=10.0))
        assert robust.stderr["b"][0] == pytest.approx(ls.stderr["b"][0], rel=0.1)

    def test_l1_fits_the_median(self) -> None:
        """A constant fitted to 0, 1, 2, 3, 100 under L1 is their median, 2; the
        outlying 100 does not pull it. L1 gives no standard errors.
        """
        y = np.array([0.0, 1.0, 2.0, 3.0, 100.0])
        problem = Problem(
            parameters={"c": ["c"]},
            terms=[Term("constant", lambda p, d: jnp.broadcast_to(p["c"][0], (5,)))],
            data={"i": np.arange(5)},
            observed=y,
        )
        solution = problem.solve("l1")
        assert solution.parameters["c"][0] == pytest.approx(2.0, abs=1e-3)
        assert np.isnan(solution.stderr["c"]).all()

    def test_a_custom_misfit_by_both_algorithms(self) -> None:
        """A loss of one's own, log(1 + u²), minimised by reweighted direct solves and
        by L-BFGS, gives the same answer near the truth; neither claims errors for
        a loss it has no formula for.
        """
        x, y = _line(outliers=8)
        cauchy = CustomMisfit(lambda u: jnp.log1p(u**2), name="cauchy", scale=0.1)
        irls = _problem(x, y).solve(cauchy)
        direct_min = _problem(x, y).solve(cauchy, "lbfgs")
        assert _values(irls) == pytest.approx(_values(direct_min), abs=1e-4)
        assert _values(irls) == pytest.approx([1.0, 0.5], abs=0.05)
        assert np.isnan(irls.stderr["a"]).all()
        assert irls.method == "cauchy, direct"

    def test_unknown_names(self) -> None:
        """An unknown misfit or algorithm name raises, listing the known ones."""
        x, y = _line()
        with pytest.raises(ValueError, match="unknown misfit"):
            _problem(x, y).solve("tukey")
        with pytest.raises(ValueError, match="unknown algorithm"):
            _problem(x, y).solve(algorithm="simplex")


class TestAlgorithms:
    """How each algorithm treats hard constraints, and what it returns."""

    rule = staticmethod(lambda p: p["a"] + p["b"] - 2.0)

    def test_lbfgs_matches_direct_and_holds_linear_constraints(self) -> None:
        """With a + b = 2 held exactly, L-BFGS (in the constraint's null space) and the
        direct solve agree to 1e-6, and the constraint holds to rounding.
        """
        x, y = _line()
        constraints = [hard("sum", self.rule)]
        direct = _problem(x, y, constraints=constraints).solve()
        lbfgs = _problem(x, y, constraints=constraints).solve(algorithm="lbfgs")
        assert _values(lbfgs) == pytest.approx(_values(direct), abs=1e-6)
        assert _values(lbfgs).sum() == pytest.approx(2.0, abs=1e-10)
        assert np.isnan(lbfgs.stderr["a"]).all()

    def test_lbfgs_refuses_a_nonlinear_constraint_it_cannot_hold(self) -> None:
        """a*b = 1 is not linear, so solving in a linear null space cannot hold it;
        L-BFGS raises rather than return an answer that breaks it.
        """
        x, y = _line()
        problem = _problem(
            x, y, constraints=[hard("product", lambda p: p["a"] * p["b"] - 1.0)]
        )
        with pytest.raises(ValueError, match="linear"):
            problem.solve(algorithm=LBFGS())

    def test_cg_refuses_hard_constraints_and_robust_misfits(self) -> None:
        """Conjugate gradients cannot hold exact constraints and solves least squares
        only; both are refused by name, never dropped.
        """
        x, y = _line()
        with pytest.raises(ValueError, match=r"cannot hold exact constraints.*'sum'"):
            _problem(x, y, constraints=[hard("sum", self.rule)]).solve(algorithm="cg")
        with pytest.raises(ValueError, match="least squares only"):
            _problem(x, y).solve("huber", ConjugateGradients())

    def test_cg_with_the_constraint_made_soft(self) -> None:
        """The same constraint made soft with sigma 1e-7 gives the hard answer to 1e-6
        by conjugate gradients, which skips the identifiability check.
        """
        x, y = _line()
        exact = _problem(x, y, constraints=[hard("sum", self.rule)]).solve()
        near = _problem(x, y, constraints=[soft("sum", self.rule, 1e-7)]).solve(
            algorithm="cg"
        )
        assert _values(near) == pytest.approx(_values(exact), abs=1e-6)
        assert near.identifiability is None

    def test_metropolis_samples_the_least_squares_posterior(self) -> None:
        """For a linear model with Gaussian errors of known sigma, the posterior is
        Gaussian with the least-squares mean and covariance. The sample mean is
        within 3 standard errors of it, the sample standard deviation within 15% of
        the least-squares one, and every sample meets a + b = 2.
        """
        x, y = _line(n=60)
        constraints = [hard("sum", self.rule)]
        exact = _problem(x, y, sigma=0.1, constraints=constraints).solve(
            scale_covariance=False
        )
        sampled = _problem(x, y, sigma=0.1, constraints=constraints).solve(
            algorithm=Metropolis(samples=6000, burn=2000, seed=1)
        )
        assert _values(sampled) == pytest.approx(
            _values(exact), abs=3 * exact.stderr["a"][0]
        )
        assert sampled.stderr["b"][0] == pytest.approx(exact.stderr["b"][0], rel=0.15)
        assert sampled.samples is not None
        sums = sampled.samples.sum(axis=1)
        assert sums == pytest.approx(np.full(sums.size, 2.0), abs=1e-9)

    def test_direct_options(self) -> None:
        """One reweighted step leaves Huber short of its answer and unconverged; the
        default iterations reach it.
        """
        x, y = _line(outliers=8)
        one_step = _problem(x, y).solve(
            "huber", Direct(max_iterations=1, reweightings=1)
        )
        converged = _problem(x, y).solve("huber", Direct())
        assert not np.allclose(_values(one_step), _values(converged))
        assert not one_step.converged
        assert converged.converged


class _StartingPoint:
    """An algorithm of one's own: returns where it started."""

    name = "start"
    holds_hard_constraints = False

    def run(self, objective: Objective) -> Result:
        return Result(x=objective.x0, iterations=0, converged=True)


class TestYourOwnAlgorithm:
    """An algorithm of one's own, through the documented interface."""

    def test_it_is_an_algorithm(self) -> None:
        """An object with name, holds_hard_constraints and run() satisfies Algorithm."""
        assert isinstance(_StartingPoint(), Algorithm)

    def test_it_runs_and_reports_no_errors(self) -> None:
        """Its answer is returned as given, labelled with its name, and without
        standard errors it did not provide.
        """
        x, y = _line()
        solution = _problem(x, y, initial={"a": 3.0}).solve(algorithm=_StartingPoint())
        assert solution.parameters["a"][0] == 3.0
        assert solution.method == "least_squares, start"
        assert np.isnan(solution.stderr["a"]).all()

    def test_hard_constraints_are_not_dropped(self) -> None:
        """An algorithm that says it cannot hold hard constraints is refused for a
        problem that has them.
        """
        x, y = _line()
        problem = _problem(
            x, y, constraints=[hard("sum", lambda p: p["a"] + p["b"] - 2.0)]
        )
        with pytest.raises(ValueError, match="cannot hold exact constraints"):
            problem.solve(algorithm=_StartingPoint())
