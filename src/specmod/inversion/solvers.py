"""Misfits and algorithms for :meth:`specmod.inversion.Problem.solve`.

The **misfit** is what each data residual costs: :class:`LeastSquares` (the
default), :class:`Huber`, :class:`L1`, or :class:`CustomMisfit` with a loss
function of your own. The residual is standardised first, ``u = (observed -
predicted) / (sigma * scale)``; soft constraints always cost their square.

The **algorithm** is how the total cost is minimised:

- :class:`Direct` (default): hard constraints exact (Lagrange multipliers);
  standard errors for least squares from the normal matrix, for Huber from
  Huber's asymptotic formula, otherwise none.
- :class:`ConjugateGradients`: no hard constraints; no standard errors.
- :class:`LBFGS`: hard constraints exact if linear; no standard errors.
- :class:`Metropolis`: hard constraints exact if linear; standard errors from
  the samples.

"None" means ``nan``. An algorithm that cannot hold the problem's hard
constraints raises rather than drop them.

Your own algorithm is any object with ``name``, ``holds_hard_constraints``
and ``run(objective) -> Result``; :class:`Objective` is what it receives.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:  # pragma: no cover
    from .core import Problem

__all__ = [
    "L1",
    "LBFGS",
    "Algorithm",
    "ConjugateGradients",
    "CustomMisfit",
    "Direct",
    "Huber",
    "LeastSquares",
    "Metropolis",
    "Misfit",
    "Objective",
    "Result",
    "get_algorithm",
    "get_misfit",
]

NULL_TOLERANCE = 1e-9


# ------------------------------------------------------------------ misfits


@runtime_checkable
class Misfit(Protocol):
    """What a standardised residual ``u`` costs: ``loss(u)``, elementwise,
    equal to ``u²`` near zero. ``scale`` divides the residuals first; ``None``
    estimates it from the least-squares residuals (1.4826 times their median
    absolute deviation)."""

    @property
    def name(self) -> str: ...

    @property
    def scale(self) -> float | None: ...

    def loss(self, u: jax.Array) -> jax.Array: ...


@dataclass(frozen=True)
class LeastSquares:
    """``u²``."""

    name: str = "least_squares"
    scale: float | None = 1.0

    def loss(self, u: jax.Array) -> jax.Array:
        return u**2


@dataclass(frozen=True)
class Huber:
    """``u²`` within ``delta``, ``2 delta |u| - delta²`` beyond: residuals
    larger than ``delta`` scales count linearly rather than quadratically."""

    delta: float = 1.345
    scale: float | None = None
    name: str = "huber"

    def loss(self, u: jax.Array) -> jax.Array:
        a = jnp.abs(u)
        return jnp.where(a <= self.delta, u**2, 2.0 * self.delta * a - self.delta**2)


@dataclass(frozen=True)
class L1:
    """``2 |u|``, smoothed within ``epsilon`` of zero so it has a gradient."""

    epsilon: float = 1e-6
    scale: float | None = None
    name: str = "l1"

    def loss(self, u: jax.Array) -> jax.Array:
        return 2.0 * (jnp.sqrt(u**2 + self.epsilon**2) - self.epsilon)


@dataclass(frozen=True)
class CustomMisfit:
    """A loss of your own: ``fn(u)`` elementwise, differentiable, ``u²`` near
    zero for the weights to be comparable with least squares."""

    fn: Callable[[jax.Array], jax.Array]
    name: str = "custom"
    scale: float | None = 1.0

    def loss(self, u: jax.Array) -> jax.Array:
        return self.fn(u)


MISFITS: dict[str, Callable[[], Misfit]] = {
    "least_squares": LeastSquares,
    "huber": Huber,
    "l1": L1,
}


def get_misfit(misfit: Misfit | str) -> Misfit:
    if isinstance(misfit, str):
        try:
            return MISFITS[misfit]()
        except KeyError:
            raise ValueError(
                f"unknown misfit {misfit!r}; choose from {sorted(MISFITS)} or pass one"
            ) from None
    return misfit


def _weights(misfit: Misfit, u: NDArray[np.float64]) -> NDArray[np.float64]:
    """IRLS weights ``loss'(u) / (2u)``, with the limit ``loss''(0) / 2`` at zero."""
    first = jax.vmap(jax.grad(misfit.loss))
    second = jax.grad(jax.grad(misfit.loss))
    uj = jnp.asarray(u)
    small = jnp.abs(uj) < 1e-12
    at_zero = second(jnp.asarray(0.0)) / 2.0
    safe = jnp.where(small, 1.0, uj)
    w = jnp.where(small, at_zero, first(safe) / (2.0 * safe))
    return np.asarray(w, dtype=np.float64)


# --------------------------------------------------------------- objective


@dataclass
class Objective:
    """What an algorithm receives: the problem's functions at a point.

    ``x0`` is where to start. ``residuals(x)`` are the standardised data
    residuals ``u``; ``soft(x)`` the soft-constraint rows; ``hard(x)`` the
    hard constraints, which should be zero. ``loss(x)`` is
    ``Σ misfit.loss(u) + Σ soft²`` and ``value_and_grad(x)`` its value and
    gradient. ``rows(x)``, ``jacobians(x)`` and ``linearize(x)`` give the
    stacked rows ``[u, soft]`` and their derivatives for Gauss-Newton methods.
    """

    problem: Problem
    misfit: Misfit
    scale: float
    x0: NDArray[np.float64]

    @property
    def n_parameters(self) -> int:
        return self.problem.n_parameters

    @property
    def n_data(self) -> int:
        return int(self.problem.observed.size)

    @property
    def has_hard(self) -> bool:
        return any(c.is_hard for c in self.problem.constraints)

    def _functions(self) -> tuple[Any, Any, Any]:
        p = self.problem
        predict = p._predict_fn()
        sigma = jnp.asarray(p.sigma).ravel() * self.scale
        observed = jnp.asarray(p.observed).ravel()
        soft_fn = p._constraint_fn([c for c in p.constraints if not c.is_hard])
        hard_fn = p._constraint_fn([c for c in p.constraints if c.is_hard])

        def residual(v: jax.Array) -> jax.Array:
            return (observed - jnp.ravel(predict(v))) / sigma

        return residual, soft_fn, hard_fn

    def residuals(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        residual, _, _ = self._functions()
        return np.asarray(residual(jnp.asarray(x)), dtype=np.float64)

    def soft(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        _, soft_fn, _ = self._functions()
        return np.asarray(soft_fn(jnp.asarray(x)), dtype=np.float64)

    def hard(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        _, _, hard_fn = self._functions()
        return np.asarray(hard_fn(jnp.asarray(x)), dtype=np.float64)

    def loss_fn(self) -> Callable[[jax.Array], jax.Array]:
        residual, soft_fn, _ = self._functions()
        misfit = self.misfit

        def loss(v: jax.Array) -> jax.Array:
            return jnp.sum(misfit.loss(residual(v))) + jnp.sum(soft_fn(v) ** 2)

        return loss

    def loss(self, x: NDArray[np.float64]) -> float:
        return float(self.loss_fn()(jnp.asarray(x)))

    def value_and_grad(
        self, x: NDArray[np.float64]
    ) -> tuple[float, NDArray[np.float64]]:
        value, grad = jax.value_and_grad(self.loss_fn())(jnp.asarray(x))
        return float(value), np.asarray(grad, dtype=np.float64)

    def jacobians(
        self, x: NDArray[np.float64]
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """``u``, ``du/dx`` (so the prediction's Jacobian is ``-du/dx``), the
        soft rows' Jacobian, and the hard constraints' Jacobian."""
        residual, soft_fn, hard_fn = self._functions()
        xj = jnp.asarray(x)
        n = self.n_parameters
        return (
            np.asarray(residual(xj), dtype=np.float64),
            np.asarray(jax.jacfwd(residual)(xj), dtype=np.float64),
            np.asarray(jax.jacfwd(soft_fn)(xj), dtype=np.float64).reshape(-1, n),
            np.asarray(jax.jacfwd(hard_fn)(xj), dtype=np.float64).reshape(-1, n),
        )

    def linearize(self, x: NDArray[np.float64]) -> tuple[jax.Array, Any, Any]:
        """The stacked rows ``[-u, soft]`` at ``x``, and functions giving
        ``J v`` and ``Jᵀ w`` for their Jacobian ``J``, without forming it."""
        residual, soft_fn, _ = self._functions()

        def rows(v: jax.Array) -> jax.Array:
            return jnp.concatenate([-residual(v), soft_fn(v)])

        xj = jnp.asarray(x)
        value, forward = jax.linearize(rows, xj)
        _, backward = jax.vjp(rows, xj)
        return value, forward, lambda w: backward(w)[0]


@dataclass(frozen=True)
class Result:
    """What an algorithm returns. ``covariance`` and ``samples`` are ``None``
    when the algorithm gives none."""

    x: NDArray[np.float64]
    iterations: int
    converged: bool
    covariance: NDArray[np.float64] | None = None
    samples: NDArray[np.float64] | None = field(default=None, repr=False)


@runtime_checkable
class Algorithm(Protocol):
    """``run(objective)`` minimises ``objective.loss`` and returns a
    :class:`Result`. ``holds_hard_constraints`` says whether it keeps
    ``objective.hard(x) == 0``; :meth:`Problem.solve` refuses a problem with
    hard constraints otherwise."""

    @property
    def name(self) -> str: ...

    @property
    def holds_hard_constraints(self) -> bool: ...

    def run(self, objective: Objective) -> Result: ...


# -------------------------------------------------------------- algorithms


def _null_space(matrix: NDArray[np.float64], n: int) -> NDArray[np.float64]:
    if matrix.size == 0:
        return np.eye(n)
    _, singular, vt = np.linalg.svd(matrix, full_matrices=True)
    rank = int(np.sum(singular > NULL_TOLERANCE * singular[0]))
    return np.asarray(vt[rank:].T, dtype=np.float64)


def _kkt_step(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    c: NDArray[np.float64],
    t: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``argmin |A d - b|`` subject to ``C d = t``.

    Solved in the null space of ``C``: ``d = d0 + Z y``, with ``C d0 = t`` and
    ``Z`` spanning the null space, then ``y`` by least squares on ``A Z``. The
    hard constraints then hold to rounding whatever the scale of the data
    rows, which a KKT system solved through the normal matrix does not
    guarantee, and the normal matrix is never formed.
    """
    n = a.shape[1]
    if c.shape[0] == 0:
        return np.asarray(np.linalg.lstsq(a, b, rcond=None)[0], dtype=np.float64)
    particular = np.linalg.lstsq(c, t, rcond=None)[0]
    z = _null_space(c, n)
    y = np.linalg.lstsq(a @ z, b - a @ particular, rcond=None)[0]
    return np.asarray(particular + z @ y, dtype=np.float64)


def _constrained_inverse(
    a: NDArray[np.float64], c: NDArray[np.float64]
) -> NDArray[np.float64]:
    """``Z (Zᵀ AᵀA Z)⁻¹ Zᵀ``, ``Z`` spanning the null space of ``C``."""
    z = _null_space(c, a.shape[1])
    reduced = z.T @ (a.T @ a) @ z
    return np.asarray(z @ np.linalg.inv(reduced) @ z.T, dtype=np.float64)


@dataclass(frozen=True)
class Direct:
    """Gauss-Newton steps, each solved exactly with the hard constraints
    through the KKT system; for a misfit other than least squares, each step
    iteratively reweighted (IRLS) to convergence.

    Least squares: the covariance is the inverse of the constrained normal
    matrix. Huber: Huber's (1981) asymptotic covariance. Other misfits: none.
    """

    max_iterations: int = 20
    tolerance: float = 1e-10
    reweightings: int = 50
    name: str = "direct"
    holds_hard_constraints: bool = True

    def run(self, objective: Objective) -> Result:
        x = objective.x0.copy()
        least_squares = isinstance(objective.misfit, LeastSquares)
        converged = False
        iterations = 0
        for iterations in range(1, self.max_iterations + 1):  # noqa: B007
            u, du, soft_j, hard_j = objective.jacobians(x)
            soft_v = objective.soft(x)
            hard_v = objective.hard(x)
            # Rows to solve: data rows sqrt(w) (u - (-du) d), soft rows -soft - J d.
            step = np.zeros_like(x)
            for _ in range(1 if least_squares else self.reweightings):
                trial_u = u + du @ step
                w = (
                    np.ones_like(u)
                    if least_squares
                    else _weights(objective.misfit, trial_u)
                )
                root = np.sqrt(w)
                a = np.vstack([-du * root[:, None], soft_j])
                b = np.concatenate([u * root, -soft_v])
                new = _kkt_step(a, b, hard_j, -hard_v)
                change = np.linalg.norm(new - step)
                step = new
                if change <= self.tolerance * (1.0 + np.linalg.norm(x)):
                    break
            x = x + step
            if np.linalg.norm(step) <= self.tolerance * (1.0 + np.linalg.norm(x)):
                converged = True
                break

        u, du, soft_j, hard_j = objective.jacobians(x)
        a = np.vstack([-du, soft_j])
        covariance: NDArray[np.float64] | None
        if least_squares:
            covariance = _constrained_inverse(a, hard_j)
        elif isinstance(objective.misfit, Huber):
            covariance = _huber_covariance(objective, u, a, hard_j)
        else:
            covariance = None
        return Result(
            x=x, iterations=iterations, converged=converged, covariance=covariance
        )


def _huber_covariance(
    objective: Objective,
    u: NDArray[np.float64],
    a: NDArray[np.float64],
    c: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Huber (1981, §7.6): ``K² Σψ²/(n-p) / m² (AᵀA)⁻¹``, with ``ψ = loss'/2``,
    ``m`` the mean of ``ψ'``, ``K = 1 + (p/n) var(ψ')/m²``, in units of the
    standardised residuals."""
    misfit = objective.misfit
    psi = np.asarray(jax.vmap(jax.grad(misfit.loss))(jnp.asarray(u))) / 2.0
    dpsi = np.asarray(jax.vmap(jax.grad(jax.grad(misfit.loss)))(jnp.asarray(u))) / 2.0
    n = u.size
    p = objective.n_parameters - (int(np.linalg.matrix_rank(c)) if c.size else 0)
    m = float(dpsi.mean())
    if m <= 0 or n <= p:
        return np.full((objective.n_parameters,) * 2, np.nan)
    k = 1.0 + (p / n) * float(dpsi.var()) / m**2
    factor = k**2 * float(psi @ psi) / (n - p) / m**2
    return factor * _constrained_inverse(a, c)


@dataclass(frozen=True)
class ConjugateGradients:
    """Gauss-Newton steps solved by conjugate gradients on the normal
    equations, with products from :func:`jax.linearize` and :func:`jax.vjp`:
    the matrix is never formed. Least squares and soft constraints only; no
    standard errors."""

    max_iterations: int = 20
    tolerance: float = 1e-10
    cg_tolerance: float = 1e-10
    cg_iterations: int | None = None
    name: str = "cg"
    holds_hard_constraints: bool = False

    def run(self, objective: Objective) -> Result:
        from jax.scipy.sparse.linalg import cg  # noqa: PLC0415

        if not isinstance(objective.misfit, LeastSquares):
            raise ValueError(
                "ConjugateGradients solves least squares only; use Direct or LBFGS "
                f"for the {objective.misfit.name!r} misfit"
            )
        x = objective.x0.copy()
        converged = False
        iterations = 0
        for iterations in range(1, self.max_iterations + 1):  # noqa: B007
            value, forward, backward = objective.linearize(x)

            def normal(v: jax.Array, f: Any = forward, b: Any = backward) -> Any:
                return b(f(v))

            step, _ = cg(  # type: ignore[no-untyped-call]
                normal,
                backward(-value),
                tol=self.cg_tolerance,
                maxiter=self.cg_iterations,
            )
            step_np = np.asarray(step, dtype=np.float64)
            x = x + step_np
            if np.linalg.norm(step_np) <= self.tolerance * (1.0 + np.linalg.norm(x)):
                converged = True
                break
        return Result(x=x, iterations=iterations, converged=converged)


def _linear_reparametrisation(
    objective: Objective,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``x = xp + Z y`` with ``xp`` meeting the hard constraints linearised at
    ``x0`` and ``Z`` their null space."""
    x0 = objective.x0
    _, _, _, hard_j = objective.jacobians(x0)
    if hard_j.size == 0:
        return x0.copy(), np.eye(objective.n_parameters)
    h = objective.hard(x0)
    correction = np.linalg.lstsq(hard_j, -h, rcond=None)[0]
    return x0 + correction, _null_space(hard_j, objective.n_parameters)


def _check_linear_constraints(
    objective: Objective, x: NDArray[np.float64], name: str
) -> None:
    if not objective.has_hard:
        return
    violation = float(np.max(np.abs(objective.hard(x))))
    if violation > 1e-8 * (1.0 + float(np.max(np.abs(x)))):
        raise ValueError(
            f"{name} holds hard constraints only when they are linear in the "
            f"parameters; these are violated by {violation:.3g} at the solution. "
            f"Use Direct, or make them soft"
        )


@dataclass(frozen=True)
class LBFGS:
    """Minimises the loss directly with L-BFGS (:func:`scipy.optimize.minimize`),
    gradients by autodiff; suits any differentiable misfit. Hard constraints
    are held exactly by solving in their null space, which is exact for linear
    constraints; nonlinear ones raise. No standard errors."""

    max_iterations: int = 5000
    tolerance: float = 1e-12
    name: str = "lbfgs"
    holds_hard_constraints: bool = True

    def run(self, objective: Objective) -> Result:
        from scipy.optimize import minimize  # noqa: PLC0415

        xp, z = _linear_reparametrisation(objective)
        loss = objective.loss_fn()
        zj, xpj = jnp.asarray(z), jnp.asarray(xp)
        value_and_grad = jax.jit(jax.value_and_grad(lambda y: loss(xpj + zj @ y)))

        def fun(y: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
            value, grad = value_and_grad(jnp.asarray(y))
            return float(value), np.asarray(grad, dtype=np.float64)

        out = minimize(
            fun,
            np.zeros(z.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options={
                "maxiter": self.max_iterations,
                "ftol": self.tolerance,
                "gtol": 1e-10,
            },
        )
        x = xp + z @ np.asarray(out.x, dtype=np.float64)
        _check_linear_constraints(objective, x, "LBFGS")
        return Result(x=x, iterations=int(out.nit), converged=bool(out.success))


@dataclass(frozen=True)
class Metropolis:
    """Samples ``exp(-loss / 2)`` by random-walk Metropolis, proposals shaped
    by the least-squares covariance at the optimum and scaled during
    ``burn`` to an acceptance near 0.25. Returns the posterior mean, the
    samples' covariance and the samples. Hard constraints are held exactly by
    sampling in their null space (exact for linear constraints).

    The loss is a log-likelihood only when ``sigma`` (times the misfit's
    scale) is the data's standard deviation."""

    samples: int = 4000
    burn: int = 2000
    thin: int = 1
    seed: int | None = None
    name: str = "metropolis"
    holds_hard_constraints: bool = True

    def run(self, objective: Objective) -> Result:
        start = Direct().run(objective)
        xp, z = _linear_reparametrisation(objective)
        _, du, soft_j, _ = objective.jacobians(start.x)
        a = np.vstack([-du, soft_j]) @ z
        proposal = np.linalg.cholesky(
            np.linalg.inv(a.T @ a) + 1e-12 * np.eye(z.shape[1])
        )
        loss = jax.jit(objective.loss_fn())
        zj, xpj = jnp.asarray(z), jnp.asarray(xp)

        def log_p(y: NDArray[np.float64]) -> float:
            return -0.5 * float(loss(xpj + zj @ jnp.asarray(y)))

        rng = np.random.default_rng(self.seed)
        y = np.asarray(
            np.linalg.lstsq(z, start.x - xp, rcond=None)[0], dtype=np.float64
        )
        current = log_p(y)
        d = z.shape[1]
        step = 2.38 / math.sqrt(d)
        kept = []
        accepted = 0
        total = self.burn + self.samples * self.thin
        for i in range(total):
            trial = np.asarray(
                y + step * (proposal @ rng.standard_normal(d)), dtype=np.float64
            )
            value = log_p(trial)
            if math.log(rng.random()) < value - current:
                y, current = trial, value
                accepted += 1
            if i < self.burn and (i + 1) % 100 == 0:
                rate = accepted / (i + 1)
                step *= math.exp(rate - 0.25)
            if i >= self.burn and (i - self.burn) % self.thin == 0:
                kept.append(xp + z @ y)
        samples = np.asarray(kept)
        x = samples.mean(axis=0)
        _check_linear_constraints(objective, x, "Metropolis")
        return Result(
            x=x,
            iterations=total,
            converged=True,
            covariance=np.cov(samples, rowvar=False),
            samples=samples,
        )


ALGORITHMS: dict[str, Callable[[], Algorithm]] = {
    "direct": Direct,
    "cg": ConjugateGradients,
    "lbfgs": LBFGS,
    "metropolis": Metropolis,
}


def get_algorithm(algorithm: Algorithm | str) -> Algorithm:
    if isinstance(algorithm, str):
        try:
            return ALGORITHMS[algorithm]()
        except KeyError:
            raise ValueError(
                f"unknown algorithm {algorithm!r}; choose from {sorted(ALGORITHMS)} "
                f"or pass one"
            ) from None
    return algorithm
