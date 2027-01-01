"""Least squares over named parameter blocks, with the matrix from autodiff.

A :class:`Problem` predicts every observation as the sum of its
:class:`Term` functions. Each term takes the parameter blocks and the data
columns and returns one value per observation. The Jacobian comes from
:func:`jax.jacfwd`, so no term builds a matrix.

:class:`Constraint` functions return a vector that should be zero. A **hard**
constraint holds exactly, through Lagrange multipliers. A **soft** constraint
enters as extra residual rows divided by its ``sigma``; smoothing is a soft
constraint.

:meth:`Problem.check` reports what the data and constraints leave
undetermined before anything is solved. :meth:`Problem.solve` runs
least squares by a direct solve by default; the misfit and the algorithm are
chosen separately (:mod:`specmod.inversion.solvers`).

Arithmetic is in float64: every call into JAX runs with 64-bit types enabled
and restores the caller's setting afterwards.
"""

from __future__ import annotations

import contextlib
import itertools
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:  # pragma: no cover
    from .solvers import Algorithm, Misfit

__all__ = [
    "Constraint",
    "Identifiability",
    "Problem",
    "Solution",
    "Term",
    "UnderdeterminedError",
    "hard",
    "soft",
]

Params = Mapping[str, jax.Array]
Data = Mapping[str, jax.Array]
TermFunction = Callable[[Params, Data], jax.Array]
ConstraintFunction = Callable[[Params], jax.Array]

#: A direction is in the null space when the stacked system shrinks it below
#: this fraction of its largest singular value.
NULL_TOLERANCE = 1e-9


@contextlib.contextmanager
def float64() -> Iterator[None]:
    """JAX with 64-bit types enabled, for the duration of the block."""
    enable: Any = getattr(jax, "enable_x64", None)
    if enable is None:  # pragma: no cover - JAX before 0.8
        from jax import experimental  # noqa: PLC0415

        enable = getattr(experimental, "enable_x64")  # noqa: B009
    with enable(True):
        yield


@dataclass(frozen=True)
class Term:
    """One additive part of the prediction.

    ``fn(params, data)`` returns one value per observation, the shape of
    :attr:`Problem.observed`. ``params`` maps each block name to its values;
    ``data`` maps each column name to its values.
    """

    name: str
    fn: TermFunction


@dataclass(frozen=True)
class Constraint:
    """A vector function of the parameters that should be zero.

    ``sigma=None`` makes it hard: it holds exactly. A number makes it soft: the
    vector, divided by ``sigma``, joins the residuals.
    """

    name: str
    fn: ConstraintFunction
    sigma: float | None = None

    def __post_init__(self) -> None:
        if self.sigma is not None and not self.sigma > 0:
            raise ValueError(
                f"constraint {self.name!r}: sigma must be positive, got {self.sigma}"
            )

    @property
    def is_hard(self) -> bool:
        return self.sigma is None


def hard(name: str, fn: ConstraintFunction) -> Constraint:
    """A constraint that holds exactly: ``fn(params) == 0``."""
    return Constraint(name, fn)


def soft(name: str, fn: ConstraintFunction, sigma: float) -> Constraint:
    """A constraint that holds within ``sigma``: rows ``fn(params) / sigma``."""
    return Constraint(name, fn, sigma)


class UnderdeterminedError(ValueError):
    """The data and hard constraints leave some parameter combination free."""


@dataclass(frozen=True)
class Identifiability:
    """What the observations and constraints determine, at the starting point.

    ``free_directions`` counts the independent parameter combinations nothing
    fixes. ``undetermined`` lists, per block, the labels those combinations
    move. ``trade_offs`` names the uniform shifts that change no prediction,
    such as ``"+source -spreading"``: raising every value in ``source`` and
    lowering every value in ``spreading`` by the same amount.
    """

    n_parameters: int
    rank: int
    undetermined: Mapping[str, tuple[Hashable, ...]]
    trade_offs: tuple[str, ...]
    singular_values: NDArray[np.float64] = field(repr=False)

    @property
    def free_directions(self) -> int:
        return self.n_parameters - self.rank

    @property
    def determined(self) -> bool:
        return self.free_directions == 0

    def __str__(self) -> str:
        if self.determined:
            return f"all {self.n_parameters} parameters are determined"
        lines = [
            f"{self.free_directions} of {self.n_parameters} parameter "
            f"directions are undetermined."
        ]
        for name, labels in self.undetermined.items():
            shown = ", ".join(map(str, labels[:8]))
            more = f", and {len(labels) - 8} more" if len(labels) > 8 else ""
            lines.append(f"  {name}: {len(labels)} undetermined ({shown}{more})")
        for shift in self.trade_offs:
            lines.append(f"  uniform shift that changes nothing: {shift}")
        if self.free_directions and not self.trade_offs:
            lines.append("  no uniform shift between whole blocks explains them")
        return "\n".join(lines)


@dataclass(frozen=True)
class Solution:
    """The fitted parameters, their standard errors, and the fit's residuals.

    ``stderr`` is the square root of the covariance diagonal, as the misfit and
    algorithm give it (see :mod:`specmod.inversion.solvers`), and ``nan``
    where they give none.
    """

    parameters: Mapping[str, NDArray[np.float64]]
    stderr: Mapping[str, NDArray[np.float64]]
    labels: Mapping[str, tuple[Hashable, ...]]
    covariance: NDArray[np.float64] = field(repr=False)
    #: Observed minus predicted, in data units, the shape of the observations.
    residuals: NDArray[np.float64] = field(repr=False)
    #: Root mean square of the residuals divided by their ``sigma``.
    misfit: float
    degrees_of_freedom: int
    iterations: int
    converged: bool
    #: The check run before solving, or ``None`` when it was skipped.
    identifiability: Identifiability | None
    #: The misfit and algorithm, as ``"least_squares, direct"``.
    method: str = "least_squares, direct"
    #: The scale the residuals were divided by, besides ``sigma``.
    scale: float = 1.0
    #: One row of parameters per sample, from a sampling algorithm.
    samples: NDArray[np.float64] | None = field(default=None, repr=False)

    def table(self, block: str) -> Any:
        """One block as a DataFrame: ``label``, ``value``, ``stderr``."""
        import pandas as pd  # noqa: PLC0415

        return pd.DataFrame(
            {
                "label": list(self.labels[block]),
                "value": self.parameters[block],
                "stderr": self.stderr[block],
            }
        )


def _numeric_columns(data: Any) -> dict[str, NDArray[Any]]:
    """Each numeric column of a mapping or DataFrame, as a NumPy array."""
    columns = data.columns if hasattr(data, "columns") else data.keys()
    out: dict[str, NDArray[Any]] = {}
    for name in columns:
        values = np.asarray(data[name])
        if values.dtype.kind in "biuf":
            out[str(name)] = values
    return out


class Problem:
    """Observations, the terms that predict them, and constraints on the parameters.

    ``parameters`` maps each block name to the labels of its values, for
    instance event ids, station codes or distance nodes. ``data`` is a mapping
    or DataFrame of numeric columns, one value per observation; a term reads
    them by name. ``observed`` is what the terms' sum predicts. ``sigma``, one
    per observation or a scalar, weights each residual by its inverse.
    ``initial`` gives starting values by block; unspecified blocks start at
    zero.
    """

    def __init__(
        self,
        parameters: Mapping[str, Sequence[Hashable]],
        terms: Sequence[Term],
        data: Any,
        observed: ArrayLike,
        *,
        sigma: ArrayLike | None = None,
        constraints: Sequence[Constraint] = (),
        initial: Mapping[str, ArrayLike] | None = None,
    ) -> None:
        if not parameters:
            raise ValueError("a problem needs at least one parameter block")
        if not terms:
            raise ValueError("a problem needs at least one term")
        self.labels: dict[str, tuple[Hashable, ...]] = {
            name: tuple(labels) for name, labels in parameters.items()
        }
        for name, labels in self.labels.items():
            if not labels:
                raise ValueError(f"parameter block {name!r} has no labels")
        self.terms = tuple(terms)
        self.constraints = tuple(constraints)
        self.data = _numeric_columns(data)
        self.observed = np.asarray(observed, dtype=np.float64)
        if not np.all(np.isfinite(self.observed)):
            raise ValueError("observations must be finite; drop missing rows first")
        weights = 1.0 if sigma is None else np.asarray(sigma, dtype=np.float64)
        self.sigma = np.broadcast_to(weights, self.observed.shape).astype(np.float64)
        if np.any(self.sigma <= 0) or not np.all(np.isfinite(self.sigma)):
            raise ValueError("sigma must be positive and finite")

        self._offsets: dict[str, tuple[int, int]] = {}
        start = 0
        for name, labels in self.labels.items():
            self._offsets[name] = (start, start + len(labels))
            start += len(labels)
        self.n_parameters = start

        self.initial = np.zeros(self.n_parameters)
        for name, values in (initial or {}).items():
            lo, hi = self._block(name)
            self.initial[lo:hi] = np.broadcast_to(
                np.asarray(values, dtype=np.float64), (hi - lo,)
            )

    # ------------------------------------------------------------- layout

    def _block(self, name: str) -> tuple[int, int]:
        try:
            return self._offsets[name]
        except KeyError:
            raise KeyError(
                f"no parameter block {name!r}; blocks are {list(self._offsets)}"
            ) from None

    def unflatten(self, x: jax.Array) -> dict[str, jax.Array]:
        """The parameter vector split into its named blocks."""
        return {name: x[lo:hi] for name, (lo, hi) in self._offsets.items()}

    # ---------------------------------------------------------- functions

    def _jax_data(self) -> dict[str, jax.Array]:
        return {name: jnp.asarray(values) for name, values in self.data.items()}

    def _predict_fn(self) -> Callable[[jax.Array], jax.Array]:
        data = self._jax_data()
        shape = self.observed.shape

        def predict(x: jax.Array) -> jax.Array:
            params = self.unflatten(x)
            total = jnp.zeros(shape)
            for term in self.terms:
                try:
                    value = term.fn(params, data)
                except KeyError as error:
                    raise KeyError(
                        f"term {term.name!r} asked for {error}; data columns are "
                        f"{sorted(data)} and blocks are {sorted(params)}"
                    ) from None
                if jnp.shape(value) != shape:
                    raise ValueError(
                        f"term {term.name!r} returned shape {jnp.shape(value)}; "
                        f"the observations have shape {shape}"
                    )
                total = total + value
            return total

        return predict

    def _constraint_fn(
        self, group: Sequence[Constraint]
    ) -> Callable[[jax.Array], jax.Array]:
        def evaluate(x: jax.Array) -> jax.Array:
            params = self.unflatten(x)
            parts = []
            for constraint in group:
                value = jnp.atleast_1d(jnp.asarray(constraint.fn(params)))
                scale = 1.0 if constraint.sigma is None else constraint.sigma
                parts.append(jnp.ravel(value) / scale)
            return jnp.concatenate(parts) if parts else jnp.zeros(0)

        return evaluate

    def _linearise(
        self, x: NDArray[np.float64]
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Weighted residuals ``r``, their Jacobian ``A``, the data residuals,
        and the hard constraints' values ``h`` and Jacobian ``C``, at ``x``."""
        hard_group = [c for c in self.constraints if c.is_hard]
        soft_group = [c for c in self.constraints if not c.is_hard]
        with float64():
            xj = jnp.asarray(x)
            predict = self._predict_fn()
            sigma = jnp.asarray(self.sigma).ravel()
            observed = jnp.asarray(self.observed).ravel()
            prediction = jnp.ravel(predict(xj))
            data_residual = observed - prediction
            data_jacobian = jax.jacfwd(lambda v: jnp.ravel(predict(v)))(xj)

            soft_fn = self._constraint_fn(soft_group)
            hard_fn = self._constraint_fn(hard_group)
            soft_value = soft_fn(xj)
            soft_jacobian = jax.jacfwd(soft_fn)(xj).reshape(-1, self.n_parameters)
            hard_value = hard_fn(xj)
            hard_jacobian = jax.jacfwd(hard_fn)(xj).reshape(-1, self.n_parameters)

            residual = jnp.concatenate([data_residual / sigma, -soft_value])
            jacobian = jnp.concatenate(
                [data_jacobian / sigma[:, None], soft_jacobian], axis=0
            )
            return (
                np.asarray(residual, dtype=np.float64),
                np.asarray(jacobian, dtype=np.float64),
                np.asarray(data_residual, dtype=np.float64),
                np.asarray(hard_value, dtype=np.float64),
                np.asarray(hard_jacobian, dtype=np.float64),
            )

    # ------------------------------------------------------- identifiability

    def check(self, x: ArrayLike | None = None) -> Identifiability:
        """What the observations, soft and hard constraints leave undetermined.

        Evaluated on the linearisation at ``x`` (the starting values by
        default), which for a problem linear in its parameters is the problem
        itself.
        """
        point = self.initial if x is None else np.asarray(x, dtype=np.float64)
        _, jacobian, _, _, hard_jacobian = self._linearise(point)
        stacked = np.vstack([jacobian, hard_jacobian])
        # The full V is needed for the null space; the full U is not, and for
        # many observations it is the one that does not fit in memory.
        wide = stacked.shape[0] < stacked.shape[1]
        _, singular, vt = np.linalg.svd(stacked, full_matrices=wide)
        largest = singular[0] if singular.size and singular[0] > 0 else 1.0
        rank = int(np.sum(singular > NULL_TOLERANCE * largest))
        null = vt[rank:]

        undetermined: dict[str, tuple[Hashable, ...]] = {}
        if null.shape[0]:
            moved = np.linalg.norm(null, axis=0) > 1e-6
            for name, (lo, hi) in self._offsets.items():
                labels = tuple(
                    label
                    for label, free in zip(self.labels[name], moved[lo:hi], strict=True)
                    if free
                )
                if labels:
                    undetermined[name] = labels

        trade_offs: list[str] = []
        if null.shape[0]:
            trade_offs = self._uniform_shifts(stacked, largest)
        return Identifiability(
            n_parameters=self.n_parameters,
            rank=rank,
            undetermined=undetermined,
            trade_offs=tuple(trade_offs),
            singular_values=singular,
        )

    def _uniform_shifts(
        self, stacked: NDArray[np.float64], largest: float
    ) -> list[str]:
        """Uniform shifts of one block, or of two in opposite or equal senses,
        that the stacked system does not see."""

        def unseen(vector: NDArray[np.float64]) -> bool:
            size = float(np.linalg.norm(vector))
            return (
                float(np.linalg.norm(stacked @ vector))
                <= NULL_TOLERANCE * largest * size
            )

        def ones(name: str) -> NDArray[np.float64]:
            vector = np.zeros(self.n_parameters)
            lo, hi = self._offsets[name]
            vector[lo:hi] = 1.0
            return vector

        found: list[str] = []
        names = list(self._offsets)
        alone = {name for name in names if unseen(ones(name))}
        found.extend(f"+{name}" for name in names if name in alone)
        for first, second in itertools.combinations(names, 2):
            if first in alone or second in alone:
                continue
            for sign, text in ((-1.0, "-"), (1.0, "+")):
                if unseen(ones(first) + sign * ones(second)):
                    found.append(f"+{first} {text}{second}")
        return found

    # ----------------------------------------------------------------- solve

    def solve(
        self,
        misfit: Misfit | str = "least_squares",
        algorithm: Algorithm | str = "direct",
        *,
        check: bool | None = None,
        scale_covariance: bool = True,
    ) -> Solution:
        """Minimise ``misfit`` over the data, plus the soft constraints, with
        ``algorithm``, holding the hard constraints.

        ``misfit``: ``"least_squares"`` (the default), ``"huber"``, ``"l1"``,
        or a :class:`~specmod.inversion.solvers.Misfit`. ``algorithm``:
        ``"direct"`` (the default), ``"cg"``, ``"lbfgs"``, ``"metropolis"``,
        or any :class:`~specmod.inversion.solvers.Algorithm`; the table in
        :mod:`specmod.inversion.solvers` says which hold hard constraints and
        which give standard errors. An algorithm that cannot hold the hard
        constraints raises.

        ``check`` runs :meth:`check` first and raises
        :class:`UnderdeterminedError` naming what is free; by default it runs
        for every algorithm but conjugate gradients, which exists for problems
        too large for it. ``scale_covariance`` multiplies a least-squares
        covariance by the misfit per degree of freedom, for ``sigma`` known
        only in relative terms.
        """
        from .solvers import (  # noqa: PLC0415
            ConjugateGradients,
            Direct,
            LeastSquares,
            Objective,
            get_algorithm,
            get_misfit,
        )

        chosen_misfit = get_misfit(misfit)
        chosen = get_algorithm(algorithm)
        hard_names = [c.name for c in self.constraints if c.is_hard]
        if hard_names and not chosen.holds_hard_constraints:
            raise ValueError(
                f"the {chosen.name!r} algorithm cannot hold exact constraints, and "
                f"this problem has {hard_names}. Make them soft with soft(name, fn, "
                f"sigma), or choose an algorithm that holds them"
            )
        run_check = (
            not isinstance(chosen, ConjugateGradients) if check is None else check
        )
        report = self.check() if run_check else None
        if report is not None and not report.determined:
            raise UnderdeterminedError(str(report))

        with float64():
            scale = chosen_misfit.scale
            if scale is None:
                start = Objective(self, LeastSquares(), 1.0, self.initial.copy())
                u = start.residuals(Direct().run(start).x)
                mad = float(np.median(np.abs(u - np.median(u))))
                scale = 1.4826 * mad if mad > 0 else 1.0
            objective = Objective(
                self, chosen_misfit, float(scale), self.initial.copy()
            )
            result = chosen.run(objective)
            x = np.asarray(result.x, dtype=np.float64)
            predict = self._predict_fn()
            prediction = np.asarray(jnp.ravel(predict(jnp.asarray(x))))
            hard_fn = self._constraint_fn([c for c in self.constraints if c.is_hard])
            hard_jacobian = np.asarray(
                jax.jacfwd(hard_fn)(jnp.asarray(x)), dtype=np.float64
            ).reshape(-1, self.n_parameters)

        data_residual = self.observed.ravel() - prediction
        n_data = self.observed.size
        n_hard = int(np.linalg.matrix_rank(hard_jacobian)) if hard_jacobian.size else 0
        dof = n_data - (self.n_parameters - n_hard)
        weighted = data_residual / self.sigma.ravel()
        chi2 = float(weighted @ weighted)
        if result.covariance is None:
            covariance = np.full((self.n_parameters, self.n_parameters), np.nan)
        else:
            covariance = np.asarray(result.covariance, dtype=np.float64)
            least_squares = isinstance(chosen_misfit, LeastSquares)
            if (
                least_squares
                and result.samples is None
                and scale_covariance
                and dof > 0
            ):
                covariance = covariance * (chi2 / dof)
        errors = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
        errors[np.isnan(np.diag(covariance))] = np.nan

        def split(vector: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
            return {
                name: np.array(vector[lo:hi])
                for name, (lo, hi) in self._offsets.items()
            }

        return Solution(
            parameters=split(x),
            stderr=split(errors),
            labels=self.labels,
            covariance=covariance,
            residuals=data_residual.reshape(self.observed.shape),
            misfit=float(np.sqrt(chi2 / n_data)),
            degrees_of_freedom=dof,
            iterations=result.iterations,
            converged=result.converged,
            identifiability=report,
            method=f"{chosen_misfit.name}, {chosen.name}",
            scale=float(scale),
            samples=result.samples,
        )
