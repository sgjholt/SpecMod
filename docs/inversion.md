# Inverting for spreading and site terms

`specmod.inversion` fits a model written as a sum of terms, each a plain
function of named parameter blocks, to many observations at once. The
library builds the matrix by automatic differentiation, applies constraints
written as functions, and reports which parameter combinations the data leave
undetermined before it solves.

`invert_plateau` uses it to solve for $\log_{10} G(R)$ at distance nodes and
a correction $S_j$ per station from the long-period plateaus of many events
([Spreading and site terms from plateaus](#spreading-and-site-terms-from-plateaus)).
`invert_git` solves for source, path and site spectra at each frequency
([Source, path and site at each frequency](#source-path-and-site-at-each-frequency)).

The module needs JAX:

```bash
pip install "specmod[inversion]"
```

The code blocks on this page run in order, in one Python session;
`tests/test_inversion_guide.py` runs them.

## A model from functions

A `Problem` takes:

| Argument | Contents |
|---|---|
| `parameters` | block name → the labels of its values |
| `terms` | `Term(name, fn)`; `fn(params, data)` returns one value per observation |
| `data` | numeric columns, one value per observation, as a mapping or DataFrame |
| `observed` | the values the terms' sum predicts |
| `sigma` | per-observation uncertainty; residuals are divided by it |
| `constraints` | `hard(name, fn)` or `soft(name, fn, sigma)`; `fn(params)` returns a vector that should be zero |

`params[name]` and `data[column]` are JAX arrays, so a term uses
`jax.numpy`. This block makes synthetic plateaus for 40 events at 12
stations,

$$\log_{10}\Omega = \log_{10} M_0 - \log_{10}\frac{4\pi\rho\beta^3 R_0}{R_{\theta\phi} F} + g(R) + S,$$

and writes that model term by term. The subtracted factor, the moment
conversion constant, comes from $M_0 = 4\pi\rho\beta^3 R\,\Omega_0/(R_{\theta\phi} F)$
at $R = R_0 = 1$ km: $\rho$ and $\beta$ are the density and shear velocity at
the source, $R$ the distance, $\Omega_0$ the plateau there, $R_{\theta\phi}$
the average radiation pattern and $F$ the free-surface factor. It is
`seismic_moment` of a 1 m s plateau at 1 km:

```python
import jax.numpy as jnp
import numpy as np
import pandas as pd

from specmod.inversion import Problem, Term, hard, soft
from specmod.inversion.terms import codes, interpolated, roughness
from specmod.magnitude import seismic_moment

log10_conversion = float(np.log10(seismic_moment([1.0], [1.0]))[0])
rng = np.random.default_rng(0)
nodes = [1.0, 5.5, 8.0, 10.0, 13.0, 16.9, 22.0, 28.7, 37.3, 48.6, 63.3,
         82.3, 107.1, 139.4, 181.5, 236.2, 307.4, 400.0]
true_g = -1.1 * np.log10(nodes)
true_site = rng.normal(0.0, 0.2, 12)
true_site -= true_site.mean()
true_m0 = rng.uniform(11.0, 15.0, 40)

rows = []
for i in range(40):
    for j in rng.choice(12, 8, replace=False):
        r = float(np.exp(rng.uniform(np.log(2.0), np.log(390.0))))
        rows.append({"event": f"e{i:02d}", "station": f"S{j:02d}", "rhyp": r})
table = pd.DataFrame(rows)
event, events = codes(table["event"])
station, stations = codes(table["station"])
table["llpsp"] = (
    true_m0[event]
    - log10_conversion
    + np.interp(np.log10(table["rhyp"]), np.log10(nodes), true_g)
    + true_site[station]
    + rng.normal(0.0, 0.1, len(table))
)

terms = [
    Term("source", lambda p, d: p["source"][d["event"]] - log10_conversion),
    Term("spreading", interpolated("spreading", nodes, "rhyp")),
    Term("site", lambda p, d: p["site"][d["station"]]),
]
problem = Problem(
    parameters={"source": events, "spreading": nodes, "site": stations},
    terms=terms,
    data={"event": event, "station": station, "rhyp": table["rhyp"]},
    observed=table["llpsp"],
)
```

`specmod.inversion.terms` has the common pieces: `codes` turns a label
column into integer indices, `indexed(block, column)` picks one value per
observation, and `interpolated(block, nodes, column)` interpolates node values
linearly in $\log_{10}$ of the column.

## What the data determine

`Problem.check()` reports the parameter combinations that no observation or
constraint fixes, and names uniform shifts between whole blocks that change
no prediction:

```python
report = problem.check()
print(report)
assert report.free_directions == 2
```

Two independent directions are free. The report names three uniform shifts,
any one a combination of the other two: a constant added to every `source`
value and taken from every `spreading` value fits equally well, and so does
one moved between `spreading` and `site`. `solve()` runs the same check and
raises `UnderdeterminedError`, with this text, instead of returning one
arbitrary answer.

## Constraints

A **hard** constraint holds exactly, through Lagrange multipliers. A **soft**
constraint adds `fn(params) / sigma` to the residuals, so it holds within
about `sigma`. Both are functions of the parameters:

```python
constraints = [
    hard("one event fixed", lambda p: p["source"][:1] - true_m0[:1]),
    hard("sites sum to zero", lambda p: jnp.sum(p["site"])[None]),
    soft("smooth spreading", roughness("spreading", 2), sigma=1.0),
]
problem = Problem(
    parameters={"source": events, "spreading": nodes, "site": stations},
    terms=terms,
    data={"event": event, "station": station, "rhyp": table["rhyp"]},
    observed=table["llpsp"],
    constraints=constraints,
)
assert problem.check().determined
solution = problem.solve()
print(solution.table("spreading").head())
print(f"misfit {solution.misfit:.3f}, {solution.iterations} iterations")
```

`solution.parameters` and `solution.stderr` hold each block as an array;
`solution.table(block)` gives `label`, `value` and `stderr`. The standard
errors come from the constrained normal matrix, scaled by the misfit per
degree of freedom; `solve(scale_covariance=False)` leaves them unscaled for
`sigma` known in absolute terms.

`roughness(block, order, coordinate)` returns first or second differences,
between neighbouring values or divided by the spacing of `coordinate`.
`sum_to_zero(block)` and `equal_to(block, indices, values)` cover the other
common constraints. `value_at(block, nodes, at, value, log=)` fixes a block
of node values, interpolated, at one position: in a local-magnitude
inversion, $\log_{10} A = \log_{10} A_0(R) + M_L - S_j$, it anchors
$\log_{10} A_0$ at a distance instead of fixing magnitudes.
`anchors.hutton_boore_1987(r)` gives $-\log_{10} A_0$ of Hutton and Boore
(1987): 3.0 at 100 km, 1.99 at 17 km.

```python
from specmod.inversion.anchors import hutton_boore_1987
from specmod.inversion.terms import value_at

anchor = hard("ML at 17 km", value_at("logA0", [5.0, 17.0, 100.0], 17.0, -hutton_boore_1987(17.0)))
print(hutton_boore_1987([17.0, 100.0]).round(3))
```

## Nonlinear terms

A term can be any differentiable function of its parameters. `solve()` takes
Gauss-Newton steps from `initial` until the step is negligible:

```python
x = np.linspace(0.0, 5.0, 60)
decay = Problem(
    parameters={"amplitude": ["A"], "rate": ["k"]},
    terms=[
        Term("decay", lambda p, d: p["amplitude"][0] * jnp.exp(-p["rate"][0] * d["x"]))
    ],
    data={"x": x},
    observed=2.0 * np.exp(-0.7 * x) + rng.normal(0.0, 0.01, x.size),
    initial={"amplitude": 1.0, "rate": 0.3},
)
fit = decay.solve()
print(fit.parameters["rate"], fit.converged)
```

`check()` on a nonlinear problem tests the linearisation at the starting
values.

## Misfit and algorithm

`solve(misfit, algorithm)` chooses the two separately. The misfit is what each
data residual costs, after standardising it to $u = (\text{observed} -
\text{predicted}) / (\sigma \cdot \text{scale})$; soft constraints always
cost their square.

| `misfit` | Cost of $u$ | `scale` |
|---|---|---|
| `"least_squares"` (default), `LeastSquares()` | $u^2$ | 1 |
| `"huber"`, `Huber(delta=1.345)` | $u^2$ within `delta`, $2\,\delta |u| - \delta^2$ beyond | estimated |
| `"l1"`, `L1()` | $2|u|$ | estimated |
| `CustomMisfit(fn, name=, scale=)` | `fn(u)`, differentiable, about $u^2$ near zero | given |

An estimated scale is 1.4826 times the median absolute deviation of the
least-squares residuals; `solution.scale` reports it. A robust misfit
down-weights data rows and so strengthens every soft constraint relative to
the data; choose a smoothing weight under the misfit it will be used with.

| `algorithm` | How | Hard constraints | Standard errors |
|---|---|---|---|
| `"direct"` (default), `Direct()` | Gauss-Newton with an exact constrained solve per step; iteratively reweighted for misfits other than least squares | exact | least squares: normal matrix; Huber: Huber's asymptotic formula; otherwise none |
| `"cg"`, `ConjugateGradients()` | conjugate gradients, no matrix formed; least squares only | refused | none |
| `"lbfgs"`, `LBFGS()` | L-BFGS on the total cost, gradients by autodiff | exact if linear | none |
| `"metropolis"`, `Metropolis(samples=, burn=, seed=)` | samples $\exp(-\text{cost}/2)$; `solution.samples` holds them | exact if linear | from the samples |

"None" is `nan` in `solution.stderr`. An algorithm that cannot hold the
problem's hard constraints raises and names them; a nonlinear hard
constraint under `LBFGS` or `Metropolis` raises at the solution.
`solution.method` records the pair, such as `"huber, direct"`.
`Metropolis` samples a posterior only when `sigma` times the scale is the
data's standard deviation, and takes `sigma` as given; the direct
least-squares errors are scaled by the misfit per degree of freedom unless
`solve(..., scale_covariance=False)`.

```python
from specmod.inversion import LBFGS, CustomMisfit, Metropolis

line_x = np.linspace(0.0, 10.0, 80)
line_y = 1.0 + 0.5 * line_x + rng.normal(0.0, 0.1, 80)
line_y[::16] += 3.0  # five bad points
line = Problem(
    parameters={"a": ["a"], "b": ["b"]},
    terms=[
        Term("intercept", lambda p, d: jnp.broadcast_to(p["a"][0], d["x"].shape)),
        Term("slope", lambda p, d: p["b"][0] * d["x"]),
    ],
    data={"x": line_x},
    observed=line_y,
    sigma=0.1,
    constraints=[hard("intercept is 1", lambda p: p["a"] - 1.0)],
)
for misfit, algorithm in [
    ("least_squares", "direct"),
    ("huber", "direct"),
    ("huber", LBFGS()),
    (CustomMisfit(lambda u: jnp.log1p(u**2), name="cauchy", scale=1.0), "direct"),
    ("least_squares", Metropolis(samples=3000, burn=1000, seed=0)),
]:
    fit = line.solve(misfit, algorithm)
    print(f"{fit.method:>30}: slope {fit.parameters['b'][0]:.4f} ± {fit.stderr['b'][0]:.4f}")
```

An algorithm of your own is any object with `name`,
`holds_hard_constraints` and `run(objective)`, returning a
`solvers.Result(x, iterations, converged, covariance=None, samples=None)`.
`objective` (`solvers.Objective`) gives the starting point `x0`, the
standardised residuals, soft and hard rows, the total cost with its
gradient, dense Jacobians and matrix-free products:

```python
from scipy.optimize import minimize

from specmod.inversion.solvers import Result


class NelderMead:
    name = "nelder-mead"
    holds_hard_constraints = False

    def run(self, objective):
        out = minimize(objective.loss, objective.x0, method="Nelder-Mead",
                       options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000})
        return Result(x=out.x, iterations=out.nit, converged=out.success)


free_line = Problem(
    parameters={"a": ["a"], "b": ["b"]},
    terms=line.terms,
    data={"x": line_x},
    observed=line_y,
    sigma=0.1,
)
print(free_line.solve("huber", NelderMead()).parameters)
```

## Spreading and site terms from plateaus

`invert_plateau(table, ...)` solves

$$\log_{10}\Omega_{ij} = \log_{10} M_{0,i} - \log_{10}\frac{4\pi\rho_i\beta_i^3 R_0}{R_{\theta\phi} F} + g(R_{ij}) + S_j$$

for event moments, $g = \log_{10} G$ at distance nodes and a site term $S_j$
per station. The subtracted factor is the moment conversion constant of
[How a spectrum is processed, §9](processing.md#9-moment-and-magnitude),
from $M_0 = 4\pi\rho\beta^3 R\,\Omega_0/(R_{\theta\phi} F)$ at $R_0 = 1$ km:
$\rho_i$ and $\beta_i$ are the density and shear velocity at event $i$'s
source, $\Omega_0$ the plateau at distance $R$, $R_{\theta\phi}$ the average
radiation pattern and $F$ the free-surface factor. $\rho$ and $\beta$ are one
pair from `MediumConstants`, or the density and velocity at each event's
source depth from a layered medium
([The medium at the source](processing.md#the-medium-at-the-source)).
The same code serves a local network and a regional one: distances come from
the table, nodes follow the distances, and the smoothing range follows the
data.

`table` holds one row per event and station:

| Column | Contents | Keyword |
|---|---|---|
| `event` | event label | `event_column` |
| `network`, `station` | network and station codes; the site label is `NET.STA` ([Site labels](#site-labels)). Without a `station` column both come from `id` (`NET.STA.LOC.CHA`) | `network_column`, `station_column` |
| `rhyp` | distance, km, within the nodes | `distance_column` |
| `llpsp` | $\log_{10}\Omega$ | `plateau_column` |
| `llpsp-stderr` | the fit's standard error of `llpsp`; read only when named ([Plateau errors](#plateau-errors)) | `sigma_column` |
| `depth_km` | source depth, km; read only with `medium` | `depth_column` |
| a phase or region column | one $g$ per value ([G(R) by phase or region](#gr-by-phase-or-region)) | `spreading_by` |

Keyword arguments:

| Argument | Default | Sets |
|---|---|---|
| `known_mw` | required | event label → Mw, tying $\log_{10} M_0 = 1.5\,M_w + 9.1$ |
| `known_mw_sigma` | `None` | `None` ties exactly; a number ties within that many magnitude units |
| `site_sum_sigma` | `None` | $\sum S_j = 0$ exactly, or within this value |
| `nodes_km` | `None` | distance nodes for $g$; `None` spaces them evenly in $\log_{10} R$ from the shortest distance to the longest ([Nodes](#nodes)); with `spreading_by`, a mapping from group to nodes |
| `n_nodes`, `nodes_per_decade` | `None`, 8 | the number of default nodes, or, without it, nodes per factor of ten in distance |
| `interpolation` | `"log_distance"` | $g$ is linear in $\log_{10} R$ between nodes; `"distance"` makes it linear in $R$ |
| `smoothing` | `"auto"` | the factor $\alpha$ of [The penalty](#the-penalty); `"auto"` picks it from an L-curve ([Choosing the smoothing](#choosing-the-smoothing)), a number sets it, `0` turns smoothing off |
| `smoothing_factors` | `None` | the factors `"auto"` scans; `None` scans 0.01 to 100 times `smoothing_scale` |
| `smoothing_operator` | `"curvature"` | what is penalised: `"curvature"`, second differences of $g$; `"differences"`, first and second differences, as separate rows; `"dtd"`, $D^\mathsf{T}D\,g$ with $D$ the first difference between neighbouring nodes (second differences inside, first differences at the two ends), with `smoothing_form="rows"` only. The penalty for each is in [The penalty](#the-penalty) |
| `smoothing_coordinate` | `None` | with `smoothing_form="rows"` only: differences between neighbouring nodes (`None` or `"index"`), or divided by the node spacing in $\log_{10} R$ (`"log_distance"`) |
| `smoothing_form` | `"integral"` | `"integral"`: the factor is a smoothness that means the same for any number of observations, sigma or node spacing. `"rows"`: the factor multiplies the rows, as `lininvbox` does, for reproducing a model made with a raw factor |
| `sigma_column`, `missing_sigma`, `sigma_floor` | `None`, `"raise"`, 0 | each plateau's sigma ([Plateau errors](#plateau-errors)) |
| `network_column`, `station_aliases` | `"network"`, `None` | the site labels ([Site labels](#site-labels)) |
| `spreading_by` | `None` | a column; one $g$ per value ([G(R) by phase or region](#gr-by-phase-or-region)) |
| `site_by_group` | `False` | with `spreading_by`, site terms per group, each summing to zero over its own stations |
| `group_constants`, `group_medium` | `None` | with `spreading_by`, group → `MediumConstants` or `LayeredMedium` for that group's moment conversion constant; other groups take `constants` and `medium` |
| `constants` | `MediumConstants()` | density, shear velocity, radiation pattern and free-surface factor of the moment conversion constant; with `medium`, the radiation pattern, free surface and reference distance |
| `medium`, `depth_column` | `None`, `"depth_km"` | a `LayeredMedium` giving density and velocity at each event's depth; an event without a depth takes `constants` |
| `terms`, `constraints` | none | added to the built-in ones |
| `misfit`, `algorithm` | `"least_squares"`, `"direct"` | passed to `solve` ([Misfit and algorithm](#misfit-and-algorithm)), for the L-curve scan too |

### Synthetic networks

`specmod.inversion.synthetic` builds tables with a known answer, to try a
set-up before using it on data. `synthetic_plateaus(events, stations,
log10_g, ...)` predicts every event-station plateau, with the hypocentral
distance from the WGS84 geodesic, and adds a reported error per plateau
(log-normal about `stderr_median`, 0.05) and scatter the fit does not report
(`scatter`, 0.1). Two complete cases:

| Case | Stations | Events | Distances | $G(R)$ | Known Mw |
|---|---|---|---|---|---|
| `local_network(seed)` | 25 in networks LA and LB, within 80 km | 150, Mw 1 to 3.5, 2 to 15 km deep | 3 to 120 km | $R^{-1.1}$ to 40 km, $R^{-0.3}$ to 70 km, $R^{-0.9}$ beyond | 6 |
| `regional_network(seed)` | 60 in networks RA to RD, within 1,200 km, codes `S01`, `S02`... in each | 100, Mw 3 to 5.5, 5 to 25 km deep | 10 to 1,600 km | $R^{-1}$ to 100 km, $R^{-0.5}$ beyond | 8 |

Smaller events are recorded only nearer. `regional_network(phases=True)` has
an S and a P row for every pair. Each returns a `Synthetic` with the `table`,
the true `events` and `stations`, `true_log10_g(distance_km)` and the
`known_mw` mapping.

```python
from specmod.inversion import invert_plateau
from specmod.inversion.synthetic import local_network, regional_network

local = local_network(0)
print(local.table[["event", "network", "station", "rhyp", "llpsp", "llpsp-stderr"]].head())
result = invert_plateau(local.table, known_mw=local.known_mw)
print(result.spreading.head())
print(result.sites.head())
print(result.events.head())
```

`result.spreading` has `distance_km`, `log10_g` and `stderr`;
`result.sites` has `station` (the site label), `correction`, `stderr` and
`n`; `result.events` has `event`, `log10_m0`, `mw`, `stderr` (of
$\log_{10} M_0$), `mw_stderr`, `n` and `medium`, where that event's density and
velocity came from. `result.observations` has each row's `residual` and `sigma`.

Against the truth, for the events not given as known:

```python
back = result.events.merge(local.events[["event", "mw"]], on="event", suffixes=("", "_true"))
unknown = back[~back["event"].isin(local.known_mw)]
error = unknown["mw"] - unknown["mw_true"]
g_error = result.spreading["log10_g"] - local.true_log10_g(result.spreading["distance_km"])
print(f"Mw error {np.sqrt(np.mean(error**2)):.3f} rms, error / mw_stderr spread {(error / unknown['mw_stderr']).std():.2f}")
print(f"g error {np.sqrt(np.mean(g_error**2)):.3f} rms")
```

The results plug into [station and event Mw](magnitudes.md):
`result.spreading_model()` is a `Tabulated` spreading model, interpolated as
$g$ was inverted, and `result.station_corrections()` maps each site label to
its correction. A trace `NET.STA.LOC.CHA` takes its `NET.STA` correction, or
one keyed by the station code alone. On the regional case:

```python
from types import SimpleNamespace

from specmod.magnitude import event_magnitude

regional = regional_network(0)
far = invert_plateau(regional.table, known_mw=regional.known_mw)
label = next(e for e in regional.events["event"] if e not in regional.known_mw)
one = regional.table[regional.table["event"] == label]
mw = event_magnitude(
    SimpleNamespace(table=one, contributing=()),
    spreading=far.spreading_model(),
    station_corrections=far.station_corrections(),
)
print(label, round(mw.value, 3), round(float(regional.events.set_index("event")["mw"][label]), 3))
```

### Plateau errors

`sigma_column` names a column of each plateau's standard error, used as its
sigma. A SpecMod fit table has it as `llpsp-stderr`; a fit that estimates no
covariance, such as Powell's, leaves it empty.

| Case | What happens |
|---|---|
| `sigma_column=None` (default), or the column absent | every plateau weighs the same; standard errors are scaled by the residuals' scatter |
| every value missing | a warning, then as above |
| some missing | `ValueError`, unless `missing_sigma` is `"median"` (the median of the others), `"drop"` (those rows left out) or `"equal"` (the column ignored) |

A fit's standard error covers the spectral fit only, not the radiation
pattern or the path, which scatter plateaus the fit cannot see.
`sigma_floor` adds a constant in quadrature, $\sqrt{e^2 + f^2}$:

```python
weighted = invert_plateau(
    local.table, known_mw=local.known_mw, sigma_column="llpsp-stderr", sigma_floor=0.1
)
print(weighted.observations["sigma"].describe().round(3))
```

On the two synthetic cases (0.1 of unreported scatter, curvature smoothing),
Mw error rms and the spread of error over `mw_stderr`:

| Weights | local, seed 0 | local, seed 1 | regional, seed 0 | regional, seed 1 |
|---|---|---|---|---|
| reported errors alone | 0.032, 1.58 | 0.023, 1.36 | 0.017, 1.67 | 0.019, 1.55 |
| reported errors, floor 0.1 | 0.017, 0.86 | 0.021, 0.84 | 0.011, 0.90 | 0.013, 0.99 |
| equal | 0.018, 0.86 | 0.021, 0.89 | 0.011, 0.91 | 0.014, 1.00 |

Weighting by the reported errors alone trusts the precise fits beyond the
scatter they leave out: Mw comes back worse and its error bars too small.
With the floor, or with equal weights (the default), the error bars match
the errors.

### Site labels

Each row's site is `NET.STA`: the `network` and `station` columns, or the
first two parts of `id`. Stations of the same code in two networks, common
at regional scale, keep separate site terms. `network_column=None` uses the
station code alone. `station_aliases` maps a label to another to merge two
on purpose, such as a station renamed or moved a few metres:

```python
from specmod.inversion import plateau_problem

merged, rows = plateau_problem(
    local.table,
    known_mw=local.known_mw,
    smoothing=1.0,
    station_aliases={"LB.S01": "LA.S01"},
)
print(len(result.sites), "sites apart,", len(merged.labels["site"]), "with LB.S01 merged")
```

### What the data cover

`coverage(table, nodes_km)` counts, before inverting:

| Attribute | Rows | Columns |
|---|---|---|
| `by_node` | one per interval between neighbouring nodes | `low_km`, `high_km`, `observations`, `events`, `stations` |
| `by_station` | one per station | `station`, `observations`, `events`, `min_km`, `max_km` |
| `by_event` | one per event | `event`, `observations`, `stations`, `min_km`, `max_km` |
| `groups` | one per set of events and stations linked by shared observations | `(events, stations)` |

`connected` is `False` when the stations fall into groups that share no
event; their corrections then have no common level. `empty_intervals` lists
intervals no observation reaches. `plot_coverage` draws the distances with the
nodes marked, and `distance_nodes(distances)` returns the default nodes.

```python
import matplotlib

matplotlib.use("Agg")

from specmod.inversion import coverage, distance_nodes, plot_coverage

local_nodes = distance_nodes(local.table["rhyp"])
report = coverage(local.table, local_nodes)
print(report.by_node.head())
print(report.connected, len(report.empty_intervals))
print(local_nodes.round(1))
figure = plot_coverage(local.table, local_nodes)
```

### Events per cell

A swarm can supply most of a data set's events from one place.
`limit_per_cell(table, cells, per_cell)` keeps, in each cell, the
`per_cell` events with the most rows in `table` (or the highest value of a
`rank` column), and returns a `CellSelection`: `table` with only those
events' rows, and `events` with each event's `cell`, `rank` and `kept`.

| `cells` | Cells |
|---|---|
| `RegularGrid(edges)` | between consecutive edges on each axis, `(low, high]`; `RegularGrid.from_bounds(bounds, edges)` and `RegularGrid.spanning(points, cells)` build one |
| `VoronoiCells(seeds, projection=)` | the nearest seed, by Euclidean distance in km; `VoronoiCells.even_over(lon, lat, n, depth_km=, seed=)` places `n` seeds for cells of about equal size (Lloyd's algorithm) over longitudes and latitudes, in a projection it keeps; `VoronoiCells.even(bounds, n)` and `VoronoiCells.random(bounds, n)` take bounds already in km |
| any object with `assign(points)` | the labels it returns, `-1` for outside |
| a function of the points | the labels it returns |
| a column name | the labels already in that column |

Each event's coordinates are its first row's `coordinates` columns, by
default `longitude`, `latitude` and `depth_km`. Events in `keep` stay
whatever their cell; events outside the layout are dropped unless
`outside="keep"`.

A `RegularGrid` takes the coordinates as they are, so a grid in degrees of
longitude and latitude and km of depth works directly. Voronoi cells
measure distance, so they work in km: cells from `even_over` carry their
[projection](#projections) and `limit_per_cell` projects longitude and
latitude before assigning. Voronoi cells without one refuse coordinates named
as longitude and latitude, and warn when values look like degrees.

```python
from specmod.inversion import RegularGrid, VoronoiCells, limit_per_cell

located = local.table.merge(local.events[["event", "longitude", "latitude"]], on="event")
first = located.groupby("event").first()
grid = RegularGrid.spanning(first[["longitude", "latitude", "depth_km"]].to_numpy(), [4, 4, 2])
selection = limit_per_cell(located, grid, 5, keep=list(local.known_mw), outside="keep")
print(selection.events["kept"].sum(), "of", len(selection.events), "events kept")

voronoi = VoronoiCells.even_over(first["longitude"], first["latitude"], 9, depth_km=first["depth_km"], seed=0)
thinned = limit_per_cell(located, voronoi, 5)
print(thinned.events.groupby("cell")["kept"].sum().max())
```

### Projections

`Projection` converts longitude and latitude on WGS84 to east and north in km,
and back, with pyproj. `Projection.centred_on(lon, lat)` is the default: an
azimuthal equidistant projection centred on the points, whose distances
stay within a fraction of a km of the geodesic over a few hundred km.
`Projection(crs)` takes any projected CRS pyproj accepts, such as
`"EPSG:32612"` (UTM 12N); a geographic CRS is refused. `points(lon, lat,
depth_km)` stacks east, north and depth for layouts; `inverse(east, north)`
converts results back; `to_wkt()` gives the CRS to store with them.
Source-to-station distances and azimuths stay geodesic
(`geodesic_distance_km`, and `preprocess.with_distance`), since a
projection's grid north is not true north away from its centre.

```python
from specmod.inversion import Projection, geodesic_distance_km

stations = regional.stations
centred = Projection.centred_on(stations["longitude"], stations["latitude"])
east, north = centred.forward(stations["longitude"][:2], stations["latitude"][:2])
projected = float(np.hypot(east[1] - east[0], north[1] - north[0]))
lon, lat = stations["longitude"], stations["latitude"]
geodesic = float(geodesic_distance_km(lon[0], lat[0], lon[1], lat[1]))
print(f"{projected:.3f} km projected, {geodesic:.3f} km geodesic")
print(centred.inverse(east, north))
```

### Choosing the smoothing

With `smoothing="auto"`, `invert_plateau` solves once per factor and keeps
the factor where the L-curve, $\log_{10}$ mean square residual against
$\log_{10}$ roughness, bends most. Roughness is the norm of what the penalty
measures, without the factor: $\sqrt{\int (g'')^2\,dx}$ under the defaults,
$\lvert D^\mathsf{T}D\,g\rvert$ for `"dtd"` rows, and so on ([The
penalty](#the-penalty)).

#### The penalty

The least-squares cost is the weighted data misfit plus a penalty on $g$.
With factor $\alpha$ (`smoothing`) and weights $w_r = 1/\sigma_r^2$:

| `smoothing_form` | `smoothing_operator` | Cost |
|---|---|---|
| `"rows"` | `"dtd"` | $\sum_r w_r\,e_r^2 + \alpha^2\,\lvert D^\mathsf{T}D\,g\rvert^2$ |
| `"rows"` | `"curvature"` | $\sum_r w_r\,e_r^2 + \alpha^2 \sum_i (\Delta^2 g)_i^2$ |
| `"rows"` | `"differences"` | $\sum_r w_r\,e_r^2 + \alpha^2 \left[\sum_i (\Delta g)_i^2 + \sum_i (\Delta^2 g)_i^2\right]$ |
| `"integral"` | `"curvature"` | $\sum_r w_r\,e_r^2 + \alpha^2\,W \int (g'')^2\,dx$ |
| `"integral"` | `"differences"` | $\sum_r w_r\,e_r^2 + \alpha^2\,W \int \left[(g')^2 + (g'')^2\right] dx$ |

$e_r$ is observed minus predicted $\log_{10}\Omega$. With `"rows"`, $D$,
$\Delta$ and $\Delta^2$ are taken between neighbouring nodes, or divided by
their spacing in $\log_{10} R$ with `smoothing_coordinate="log_distance"`.
With `"integral"`, $x$ is the interpolation coordinate ($\log_{10} R$, or $R$
with `interpolation="distance"`), the integral is the midpoint rule over the
nodes, and $W = \sum_r w_r$; `"dtd"` is refused, since its end rows are not
terms of an integral.

The default is `"integral"` with `"curvature"`. A raw factor from a model
made with rows, such as Magna's 1.35 or Yellowstone's 21.886, reproduces it
only with `smoothing_form="rows"` and that model's operator.

`"rows"` with `"dtd"` is `lininvbox`'s form: the rows $\alpha\,D^\mathsf{T}D$
are appended to the data rows, so the penalty weight is $\alpha^2$ (479 for
the Yellowstone model's 21.886). A factor written for the penalty
$\alpha\,\lvert D g\rvert^2$ added to $G^\mathsf{T}G$ is a different number: on
the Yellowstone problem, 21.886 in that form moves the distance correction
by up to 0.115, while this form gives the published values to $5\times10^{-11}$.

With `"rows"`, the same $\alpha$ smooths less on more data and more on denser
nodes: for a given curvature the penalty scales as $\alpha^2 h^3$ against
a misfit that grows with the number of observations $N$, so equal smoothness
needs $\alpha \propto \sqrt{N}\,h^{-1.5}$, $h$ the node spacing. Magna's 1.35,
on 18 nodes of median spacing 0.114 in $\log_{10} R$ and about 10,700
observations, is about 11 on Yellowstone's 39 nodes of median spacing 0.026
and 7,728 observations; neither set of nodes is evenly spaced, so the
conversion is rough. With `"integral"` one value carries: on the two
synthetic cases, with reported errors and a 0.1 floor, the automatic pick was
0.0125 (local) and 0.011 (regional), and with equal weights 0.018 and 0.011;
doubling every row left $g$ unchanged to $10^{-11}$; and doubling the nodes
moved $g$ at the old nodes by at most 0.002, against 0.009 to 0.044 for the
`"rows"` forms at a fixed factor.

#### The factors scanned

The factors scanned follow the data. `smoothing_scale(table, **options)` is
the factor at which the smoothing rows weigh as much on $g$ as the data:
$\sqrt{|J_g|^2 / |R|^2}$, with $J_g$ the weighted data rows' derivatives with
respect to $g$ and $R$ the smoothing rows at factor 1. It grows with the
square root of the number of observations, falls as their sigma grows, and
changes with the nodes and the operator. `smoothing_factors=None` scans 25
factors from 0.01 to 100 times it (`SMOOTHING_SPAN`). The scale places the
scan; it is not a unit of smoothness, since it balances the operator's size
rather than a smooth curve's. For reference, the Yellowstone problem's scale
is 4.77 (its 21.9 is
4.6 times it, and the automatic rules' 87.9 is 18 times), and the Magna-table
synthetic's is 3.14 (Magna's 1.35 is 0.43 times).

#### The pick

`result.l_curve` holds the curve (`table`: `smoothing`, `relative`, `mse`,
`misfit`, `roughness`), the `pick` and the `scale`. Automatic rules of this
kind disagree on real data, so plot the curve and pass a number to override
the pick:

```python
print(result.smoothing, result.l_curve.scale)
print(result.l_curve.table.round(4).head())
axes = result.l_curve.plot(chosen=2 * result.smoothing)
stiffer = invert_plateau(local.table, known_mw=local.known_mw, smoothing=2 * result.smoothing)
```

A pick at either end of the factors scanned raises a warning: widen
`smoothing_factors` or choose by eye. `scan_smoothing(table, factors,
**options)` returns the same `LCurve` without the final solve;
`pick_smoothing(curve_table)` applies the rule to any table with
`smoothing`, `mse` and `roughness`.

#### The operator

What the operator penalises matters more than the factor. $D^\mathsf{T}D$'s
end rows are first differences, which penalise slope, and $g$ falls with a
slope near $-1$, so where data are few the ends are pulled flat.
`"curvature"`, the default, penalises bends only and leaves a power law
alone. Error in $g$, rms over the nodes, with `smoothing_form="rows"`, the
automatic pick and reported errors with a 0.1 floor:

| Operator | local, seed 0 | local, seed 1 | regional, seed 0 | regional, seed 1 |
|---|---|---|---|---|
| `"dtd"` | 0.136 | 0.151 | 0.226 | 0.198 |
| `"differences"` | 0.196 | 0.210 | 0.310 | 0.263 |
| `"curvature"` | 0.027 | 0.022 | 0.044 | 0.028 |

Mw error rms was 0.011 to 0.024 under all three. Under the defaults (the
integral of the squared curvature, equal weights) the same cases give 0.022,
0.019, 0.048 and 0.018, and Mw error rms 0.011 to 0.021.

With `smoothing_form="rows"`, on nodes evenly spaced in $\log_{10} R$,
`smoothing_coordinate="index"` and `"log_distance"` differ by a constant the
scale absorbs, and gave the same results. On uneven nodes, such as after
[refining](#nodes), smoothing against the index penalises a power law, and
`"log_distance"` does not.

### Nodes

By default the nodes are evenly spaced in $\log_{10} R$, 8 per factor of ten
in distance (`nodes_per_decade`), from the shortest distance to the longest,
so a local and a regional network get the same spacing: 14 nodes for the
local case's 3 to 117 km, 19 for the regional case's 11 to 1,584 km.
`n_nodes` sets a count instead, and `nodes_km` the nodes themselves.

`node_diagnostics(result)` returns two tables for the modeller to act on;
nothing is changed automatically.

| Table | Rows | Columns |
|---|---|---|
| intervals | one per interval between nodes | `low_km`, `high_km`, `observations`, `bend`, `bend_t`, `split_km` |
| nodes | one per node | `distance_km`, `off_line`, `off_line_z`, `removable` |

Between two nodes $g$ is a straight line. A curve that bends there leaves a
bump in the residuals across the interval: `bend` is $c$ in
$\text{residual} = a + b\,t + c\,t(1-t)$, $t$ the position across the
interval, and `bend_t` its t-value. `split_km` is the interval's middle where
`|bend_t|` exceeds `threshold` (3) with at least `min_observations` (20).
`off_line` is a node's value minus the line through its neighbours;
`removable` marks interior nodes within one standard error of that line.
`with_nodes(nodes, add=, remove=)` applies the changes chosen. With
`spreading_by`, both tables have a `group` column.

```python
from specmod.inversion import node_diagnostics, with_nodes

intervals, node_table = node_diagnostics(result)
print(intervals[["low_km", "high_km", "observations", "bend_t", "split_km"]].round(2))
print(node_table[["distance_km", "off_line_z", "removable"]].round(2).head())
refined = with_nodes(result.spreading["distance_km"], add=intervals["split_km"])
```

### G(R) by phase or region

`spreading_by` names a column, such as the phase or a region label set for
each path; each value gets its own $g$ block, `"spreading:<value>"`, with
nodes over its own distances (or `nodes_km` as a mapping) and its own
smoothing rows at the same factor. Source and site terms are shared. Each
group's level is fixed through events observed in another group or known
Mw within it; a group tied to nothing is reported by the check before the
solve.

Every group's moment conversion constant comes from `constants` and
`medium`, which describe S waves (shear velocity, radiation pattern 0.55),
unless `group_constants` or `group_medium` gives that group its own. With
`constants` alone, the ratio of a P group's true constant to the S one is the
same for every event, and
goes into that group's level of $g$. With a layered `medium` the ratio
changes with source depth, which one level cannot take up: give the P group
its own `group_medium` (P velocities) and `group_constants` (P radiation
pattern).

Site terms are one per station for all groups by default;
`site_by_group=True` gives each group its own, summing to zero over that
group's stations, with a `group` column in `result.sites` and
`result.station_corrections(group)`.

```python
phased = regional_network(0, phases=True)
by_phase = invert_plateau(phased.table, known_mw=phased.known_mw, spreading_by="phase")
for phase in by_phase.groups:
    curve = by_phase.spreading[by_phase.spreading["group"] == phase]
    error = curve["log10_g"] - phased.true_log10_g(curve["distance_km"], phase)
    print(phase, f"g error {np.sqrt(np.mean(error**2)):.3f} rms")
p_model = by_phase.spreading_model("P")
```

`result.groups` lists the groups, `spreading_model(group)` reads one back,
and `observations` carries each row's `group`.

### Bootstrap error bars

`bootstrap_plateau(table, draws=200, resample="event", **options)` inverts
`draws` copies of the table drawn with replacement, whole events at a time
(`resample="event"`) or single observations (`"row"`), and returns each
parameter's spread over the draws. Events of known Mw are in every draw, with
their own observations drawn again. `smoothing="auto"` is picked once, on all
the data. Each draw is solved as weights on the original observations (the
number of times each was drawn), so every draw reuses JAX's compiled
operations. The spread needs no formula, so it serves any misfit and
algorithm. `bootstrap(solve, table, ...)` does the same for any problem,
given a function that builds and solves it for one draw.

```python
from specmod.inversion import bootstrap_plateau

spread = bootstrap_plateau(
    local.table,
    draws=30,
    seed=0,
    known_mw=local.known_mw,
    smoothing=result.smoothing,
)
compare = spread.table("spreading").assign(analytic=result.spreading["stderr"])
print(compare[["label", "stderr", "analytic"]].round(3).head())
```

## Fields along ray paths

`specmod.inversion.field` solves for a field, such as attenuation, that each
observation sees integrated along its straight source-to-station path:
$\sum_c L_{rc}\,q_c$, with $q_c$ the field in cell $c$ and $L_{rc}$ the
length of path $r$ in that cell.

| Function | Gives |
|---|---|
| `Projection.points(lon, lat, depth_km)` | east, north and depth in km, for layouts and paths ([Projections](#projections)) |
| `path_lengths(layout, starts, ends, n_cells, step=)` | $L_{rc}$, one row per path, for any layout in 2D or 3D (pieces no longer than `step`, each counted in the cell of its midpoint) |
| `geodesic_paths(projection, lon1, lat1, lon2, lat2, start_depth_km=, end_depth_km=, step_km=, through=)` | paths sampled on the WGS84 ellipsoid and projected; `.lengths(layout, n_cells)` gives $L_{rc}$ from true lengths ([Long paths](#long-paths)) |
| `path_integral(block, lengths)` | the term $L q$ |
| `Covariance(length, sill, kind)` | the field's covariance by separation: `"exponential"`, `"gaussian"` or `"matern32"` |
| `covariance_prior(block, centres, covariance)` | soft-constraint rows giving $q^\mathsf{T} C^{-1} q$: the covariance as a prior inside the inversion |
| `krige(points, values, targets, covariance, variances=, mean=)` | the field and its variance at any `targets`, from cell values: ordinary kriging, or simple kriging about `mean` |
| `mean_field(fields, targets, covariance=, layouts=)` | the average over several layouts' solutions, each kriged to `targets` (or taken cell by cell with `layouts`) |
| `field_table(projection, points, values, variance=)` | the field with `lon`, `lat`, `east_km`, `north_km` and the CRS in `attrs["crs"]` |

One `Covariance` serves both the prior and the kriging. Cells come from
[the layouts above](#events-per-cell): a `RegularGrid`, or `VoronoiCells`
whose `centres` are the points kriging starts from.

This block builds a smooth random field on a 3 km grid, integrates it along
600 random paths, and recovers it three ways: on one layout of 25 even
Voronoi cells, kriged; as the mean of eight such layouts; and on the grid
itself with the covariance as a prior. `solve(algorithm="cg")` never forms the
matrix: conjugate gradients with products from `jax.linearize` and
`jax.vjp`, for soft constraints only, without standard errors.

```python
from specmod.inversion.field import (
    Covariance,
    covariance_prior,
    krige,
    mean_field,
    path_integral,
    path_lengths,
)

size = 60.0
fine = RegularGrid.from_bounds([(0, size), (0, size)], [21, 21])
centres = fine.centres
covariance = Covariance(length=20.0, kind="matern32")
field_rng = np.random.default_rng(7)
c = covariance.matrix(centres) + 1e-8 * np.eye(len(centres))
true_field = np.linalg.cholesky(c) @ field_rng.standard_normal(len(centres))
starts = field_rng.uniform(0, size, (600, 2))
ends = field_rng.uniform(0, size, (600, 2))
lengths = path_lengths(fine, starts, ends, len(centres), step=0.5)
noise = 0.1 * (lengths @ true_field).std()
paths = lengths @ true_field + field_rng.normal(0, noise, 600)


def on_cells(seed):
    cells = VoronoiCells.even([(0, size), (0, size)], 25, seed=seed)
    matrix = path_lengths(cells, starts, ends, 25, step=0.5)
    values = Problem(
        parameters={"q": list(range(25))},
        terms=[Term("path", path_integral("q", matrix))],
        data={"y": paths},
        observed=paths,
        sigma=noise,
        constraints=[soft("damping", lambda p: p["q"], 0.5)],
    ).solve(scale_covariance=False)
    return cells.centres, values.parameters["q"]


def relative_error(estimate):
    return np.sqrt(np.mean((estimate - true_field) ** 2)) / true_field.std()


one_layout, _ = krige(*on_cells(0), centres, covariance)
layouts = mean_field([on_cells(s) for s in range(8)], centres, covariance=covariance)
with_prior = Problem(
    parameters={"q": list(range(len(centres)))},
    terms=[Term("path", path_integral("q", lengths))],
    data={"y": paths},
    observed=paths,
    sigma=noise,
    constraints=[soft("prior", covariance_prior("q", centres, covariance), 1.0)],
).solve(algorithm="cg")
for name, estimate in [
    ("one layout, kriged", one_layout),
    ("mean of 8 layouts", layouts),
    ("covariance prior", with_prior.parameters["q"]),
]:
    print(f"{name}: {relative_error(estimate):.2f}")

# The grid in km, placed in the regional stations' projection, back to lon/lat.
from specmod.inversion.field import field_table

print(field_table(centred, centres - size / 2, with_prior.parameters["q"]).head(3))
```

The errors are root mean square differences from the field, divided by its
standard deviation. `studies/ypml_recalibration/field_synthetic.py` runs the
same comparison on 2,500 Yellowstone event-to-station paths.

### Long paths

`path_lengths` draws each path as a straight line in the projection. In an
azimuthal equidistant projection centred on the data, that line strays from
the projected geodesic by up to 0.2 km for paths within 400 km of the
centre, 3 km within 1,000 km and 24 km within 2,000 km, and its length is the
projected one. `geodesic_paths` cuts each path on the WGS84 ellipsoid into
pieces no longer than `step_km`, projects each piece's midpoint, and keeps
its true length; `Paths.lengths(layout, n_cells)` counts them in cells.

With depths, `through` sets the 3D path:

| `through` | Path | Length |
|---|---|---|
| `"chord"` (default) | the straight line through the Earth between the two points, in Earth-centred coordinates; half-way along a surface-to-surface path it lies about $L^2/8R$ deep (20 km at 1,000 km) | the chord's |
| `"surface"` | the geodesic, with depth linear in the distance along it; the choice for Lg and other waves guided in the crust, which follow the Earth's curvature rather than cut below it | geodesic and depth change combined; arcs at depth are taken at their surface length (0.3% long at 20 km) |

```python
from specmod.inversion.field import geodesic_paths

source = regional.events.iloc[0]
sites = regional.stations
flat = geodesic_paths(
    centred, source["longitude"], source["latitude"], sites["longitude"], sites["latitude"], step_km=5
)
deep = geodesic_paths(
    centred,
    source["longitude"],
    source["latitude"],
    sites["longitude"],
    sites["latitude"],
    start_depth_km=source["depth_km"],
    end_depth_km=0.0,
    step_km=5,
)
longest = int(np.argmax(flat.total_km()))
print(f"{flat.total_km()[longest]:.1f} km along the geodesic, {deep.total_km()[longest]:.1f} km along the chord")
print(f"deepest point {deep.midpoints[deep.path == longest, 2].max():.1f} km")
grid = RegularGrid.spanning(flat.midpoints, [20, 20])
in_cells = flat.lengths(grid, int(np.prod(grid.shape)))
print(np.allclose(in_cells.sum(axis=1), flat.total_km()))
```

## Source, path and site at each frequency

`invert_git(table, ...)` solves, at each frequency $f$ on its own,

$$\log_{10} A_{ij}(f) = \log_{10} E_i(f) + \log_{10} P(R_{ij}, f) + \log_{10} Z_j(f)$$

for the source spectrum $E_i$ of each event, the path $P$ at distance nodes
(non-parametric, interpolated and smoothed as $g$ is in the [plateau
inversion](#spreading-and-site-terms-from-plateaus)) and the site response
$Z_j$ of each station: the generalised inversion of Castro *et al.* (1990),
in the form of Morasca *et al.* (2025, *Seismol. Res. Lett.* 96, 3866-3879,
doi:10.1785/0220250042), their eq. 1 with their two constraints.

Two levels are free at each frequency. A constant moved between every
$E_i$ and $P$ changes no prediction; $P(R_\text{ref}, f) = 1$ fixes it, so
$E_i$ is the spectrum at the reference distance, with the spreading and
attenuation up to it. A constant moved between every $E_i$ and $Z_j$ changes
none either; the site reference fixes it:

| `site_reference` | Holds at each frequency | Puts into the source spectra |
|---|---|---|
| `"sum"` (default) | the mean of every site term is 0 | the mean site response, kappa included |
| a site label, `"NET.STA"` | that station's term is 0 | that station's response |
| `{label: known, ...}` | the mean over those stations of term minus known response is 0; `known` a number or a function of frequency | nothing, if the known responses are right |

`result.site_reference` records, for each frequency, what held, and the
`reference_stations` column of `result.frequencies` how many stations it
averaged over. A reference station the table never has is refused. A sum
over different stations at different frequencies is warned of: its level
can step between frequencies where the stations change.

By default $R_\text{ref}$ is the smallest distance node with at least
`reference_records` (20) records between its two neighbouring nodes at every
frequency that can be solved, so $P$ is pinned where the data hold it.
`result.reference_km` is the distance used, and the `reference_records`
column of `result.frequencies` the count at each frequency. On the synthetic
networks below it is 9.5 km (local) and 52 km (regional). A number passed as
`reference_km` is used as given. The source spectra are at $R_\text{ref}$, so
$M_0$ depends on the spreading assumed up to it ([Moment, magnitude and
corner frequency](#moment-magnitude-and-corner-frequency)).

`table` holds one row per record and frequency:

| Column | Contents | Keyword |
|---|---|---|
| `event` | event label | `event_column` |
| `network`, `station` or `id` | the site label `NET.STA` ([Site labels](#site-labels)) | `network_column`, `station_column` |
| `rhyp` | distance, km | `distance_column` |
| `frequency` | Hz; the rows at one frequency are that frequency's problem | `frequency_column` |
| `log10_amplitude` | $\log_{10}$ spectral amplitude | `amplitude_column` |
| a sigma column | optional, as for plateaus ([Plateau errors](#plateau-errors)) | `sigma_column` |
| `depth_km` | optional: source depth, km, kept as `result.depths` for `fit_sources(medium=)` | `depth_column` |

Records that fail a signal-to-noise test at a frequency are simply absent
from it, so each frequency has its own records. Before solving a frequency,
`invert_git` checks that it has `min_records` (10), that its events and
stations form one connected group, and that the constraints fix every level
([What the data determine](#what-the-data-determine)); a frequency that
fails gets a `status` saying why and no values.

Keyword arguments beyond the plateau inversion's:

| Argument | Default | Sets |
|---|---|---|
| `frequencies` | all in the table | the frequencies to solve; each must be in the table |
| `reference_km` | the rule above | where $P = 1$; a number overrides the rule |
| `reference_records` | 20 | records between the neighbouring nodes that the rule needs at every frequency |
| `site_reference` | `"sum"` | the site level, above |
| `smoothing` | `"auto"` | the smoothing factor; `"auto"` picks it from an L-curve at `smoothing_frequency` (by default the frequency with the most records) and holds it at every frequency, which the default integral form makes the same smoothness at each |
| `min_records` | 10 | fewer records than this at a frequency: not solved |
| `field_lengths`, `field_prior` | `None` | a field along the paths, below |

### An example

`synthetic.local_spectra(seed)` and `synthetic.regional_spectra(seed)` give
the networks of [Synthetic networks](#synthetic-networks) as spectra, with
known source spectra (Brune, $f_c = 0.4906\,\beta\,(\Delta\sigma/M_0)^{1/3}$
in SI units, a 3 MPa stress drop scattered by 0.2 in $\log_{10}$), $G(R)$, $Q(f) = Q_0 f^\eta$ and site responses (a level, a
slope per decade and a kappa between 0.01 and 0.04 s), noise 0.1, and
records dropped at a frequency where the signal is within a factor 3 of the
noise. Three rock stations in each (flat, kappa 0.005 s) have known
responses.

| Case | Frequencies | $Q(f)$ | Known responses |
|---|---|---|---|
| `local_spectra` | 14, 0.5 to 25 Hz | $100 f^{0.7}$ | LA.S01 to LA.S03 |
| `regional_spectra` | 12, 0.2 to 10 Hz | $300 f^{0.5}$ | RA.S01 to RA.S03 |

```python
from specmod.inversion.git import fit_attenuation, fit_sources, invert_git
from specmod.inversion.synthetic import local_spectra

spectra = local_spectra(0)
git = invert_git(spectra.table, site_reference=spectra.reference_sites())
print(git.frequencies[["frequency", "records", "events", "stations", "status", "misfit"]].round(3))
print(git.site_reference[spectra.frequencies[0]])
print(git.source_spectrum("ev000").round(3).head())
print(git.site_response("LB.S04").round(3).head())
```

`git.sources` has `event`, `frequency`, `log10_e` and `stderr`; `git.paths`
has `frequency`, `distance_km`, `log10_p`, `stderr` and `covered` (the node
lies within that frequency's distances); `git.sites` has `station`,
`frequency`, `log10_z` and `stderr`.

### Moment, magnitude and corner frequency

`fit_sources(result, ...)` fits
$\log_{10} E_i(f) = \log_{10}\Omega_i + n \log_{10}(2\pi f) - \log_{10}(1 + (f/f_c)^\gamma) + c(f)$
to every event's source spectrum, weighted by its standard errors: `motion`
sets $n$ (0 for displacement) and `gamma` is 2. $M_0$ is
`seismic_moment(Omega, reference_km)` with `constants` and `spreading`
(default $1/R$), since the source spectrum is at the reference distance.
With `medium=` (a `LayeredMedium`), each event's constants are the medium's
at its source depth, from `depths` (by default `result.depths`), the other
fields from `constants`, as [`invert_plateau`](#spreading-and-site-terms-from-plateaus)
takes them; an event without a depth keeps `constants`, and the table's
`medium` column says which each event used. The same density and velocity
turn every moment into a level and back: `m0`, the known-Mw offset and
`fixed_mw`.
`attenuation` (from `fit_attenuation`, below) first removes the anelastic
decay over the reference distance, which otherwise acts as a small kappa.

Each event's corner is found on a grid from a third of its lowest frequency
to three times its highest, the level solved exactly at each corner, so no
step can diverge; the resolved events are then refined together by
`solve(misfit, algorithm)` for their standard errors. `fc_lower` and
`fc_upper` bound the corners whose fit is within `fc_interval` (4, about two
standard errors) in $\chi^2$ of the best:

| `fc_status` | That range | `fc` | `mw` |
|---|---|---|---|
| `"resolved"` | closes inside the grid | fitted, with `fc_stderr` | fitted |
| `"above band"` | stays open upward | `nan`; `fc_lower` is a lower limit | fitted |
| `"below band"` | stays open downward | `nan`; `fc_upper` is an upper limit | `nan`: only $\Omega f_c^2$ is fixed |
| `"unresolved"` | open both ways | `nan` | `nan` |

`fit.table` has `event`, `log10_omega`, `m0`, `mw` with `mw_stderr`,
`mw_fixed`, `medium`, `fc` with `fc_stderr`, `fc_lower`, `fc_upper`, `fc_status`,
`frequencies` (the number fitted) and `misfit`.

`frequency_range` limits the frequencies each event is fitted over: one
`(low, high)` for every event, a mapping from event to its own range, or a
function from Mw to a range, for a band chosen by magnitude as in Morasca
*et al.* (2025). The function gets each event's Mw from `fixed_mw`, then
`known_mw`, then a first fit over every frequency.

$c(f)$ (`correction`) is one value per frequency, shared by every event and
zero at the lowest: what reaches every source spectrum alike, such as the
mean site response under a sum reference, or a path error near the
reference distance. It is on by default after `site_reference="sum"` and off
otherwise; `fit.correction` has `frequency`, `c` and `stderr`. It assumes
every event falls off with the same `gamma`, and the data fix it only
through events of different corners: it is refused with fewer than
`min_events` (3) resolved corners, or corners spanning less than
`min_corner_range` (0.3) in $\log_{10}$.

```python
import numpy as np

attenuation = fit_attenuation(git, velocity_km_s=spectra.velocity_km_s, hinges_km=[40.0, 70.0])
sources = fit_sources(
    git,
    spreading=lambda r: 10 ** spectra.log10_g(np.asarray(r)),
    known_mw=spectra.known_mw,
    attenuation=attenuation,
)
print(sources.table["fc_status"].value_counts())
both = sources.table.merge(spectra.events, on="event", suffixes=("", "_true"))
mw_error = both["mw"] - both["mw_true"]
fc_error = np.log10(both["fc"] / both["fc_true"])
print(f"Mw error {mw_error.mean():+.3f} mean, {np.sqrt(np.mean(mw_error**2)):.3f} rms")
print(f"log10 fc error {fc_error.mean():+.3f} mean, {np.sqrt(np.mean(fc_error**2)):.3f} rms")
print(f"known Mw offset {sources.offset:+.3f} in log10 M0, over {sources.known} events")
```

`known_mw` compares the fitted $\log_{10} M_0$ of the events of known
magnitude with theirs, over those whose plateau lies in the band: a corner,
or its lower limit, at least twice the event's lowest fitted frequency.
`sources.offset` is the mean of known minus fitted, `offset_spread` its
scatter, `sources.known` the number of events used, and `mw_calibrated` is
every Mw shifted by the offset.
The known moment ties only the long-period level: it holds below the known
events' corner frequencies, where their spectra are flat. It cannot correct
the site reference at higher frequencies, and every `fc` stays as fitted.

On the two cases (seed 0), with the rock stations' known responses as the
reference, the reference-distance decay removed and no correction:

| | local | regional |
|---|---|---|
| reference distance | 9.5 km | 52 km |
| path, rms | 0.024 | 0.063 |
| site, rms | 0.015 | 0.031 |
| Mw error, mean and rms | +0.007, 0.011 | -0.014, 0.015 |
| Mw after the known-Mw offset, mean | +0.003 | +0.002 |
| $\log_{10} f_c$ error, mean and rms | -0.007, 0.026 | +0.004, 0.009 |
| error over standard error, Mw and $f_c$ | 0.79, 0.80 | 1.26, 0.93 |

On seeds 0 to 2, the mean corner error of these fits is -0.007 to +0.045
(local) and +0.002 to +0.016 (regional); with `correction=True`, -0.008 to
+0.010 and +0.001 to +0.005.

The spreading up to the reference distance sets the moment. With the
default $1/R$ in place of the true $G(R)$: on the local case $G$ falls as
$R^{-1.1}$ to 40 km, so at 9.5 km Mw comes out 0.058 low before the known-Mw
offset and +0.003 after it (seed 0, rms 0.008); on the regional case $G$ is
$1/R$ to 100 km, so $1/R$ is exact at 52 km, and Mw is -0.014 before the
offset and +0.002 after it. Where the spreading to the reference distance is
not known, use Mw after the offset.

### The site reference and the corner frequency

With `site_reference="sum"`, the mean site response goes into every source
spectrum. Its kappa, and the anelastic decay over the reference distance
when `attenuation` is not given, steepen the spectra at high frequency;
without the correction the corner frequencies come out low, and with it they
come back:

```python
summed = invert_git(spectra.table, site_reference="sum", smoothing=git.smoothing)
for shared in (False, True):
    summed_fit = fit_sources(
        summed,
        spreading=lambda r: 10 ** spectra.log10_g(np.asarray(r)),
        known_mw=spectra.known_mw,
        correction=shared,
    )
    both = summed_fit.table.merge(spectra.events, on="event", suffixes=("", "_true"))
    error = np.log10(both["fc"] / both["fc_true"])
    print(f"correction={shared}: log10 fc error {error.mean():+.3f} mean, {np.sqrt(np.mean(error**2)):.3f} rms")
print(summed_fit.correction.round(3).tail(3))
```

| Case (sum reference) | $\log_{10} f_c$, no correction | with correction | Mw with correction, before and after the known-Mw offset |
|---|---|---|---|
| local, seeds 0, 1, 2 | -0.39, -0.39, -0.37 | +0.003, -0.008, +0.003 | -0.024 to -0.059; -0.004 to +0.004 |
| regional, seeds 0, 1, 2 | -0.19, -0.20, -0.19 | +0.002, +0.001, +0.005 | -0.021 to -0.048; -0.002 to +0.002 |

The local sites average a kappa of 0.024 s, which with the decay over 9.5 km
is what $c(f)$ takes up: it falls to -0.86 at 25 Hz. With the correction, Mw comes out low
before the known-Mw offset, because the correction and the levels share the
long-period end; check Mw after the offset.

The correction assumes one falloff for every event. With source spectra
falling as $f^{-1.7}$ or $f^{-2.5}$ and $\gamma = 2$ fitted (seed 0, sum
reference, correction on):

| True falloff | local $\log_{10} f_c$, mean and rms | regional $\log_{10} f_c$, mean and rms | Mw after the offset, rms |
|---|---|---|---|
| 1.7 | -0.061, 0.099 | -0.013, 0.073 | 0.012 (local), 0.014 (regional) |
| 2.5 | +0.023, 0.095 | +0.026, 0.156 | 0.015 (local), 0.038 (regional) |

```python
steep = local_spectra(0, falloff=2.5)
steep_fit = fit_sources(
    invert_git(steep.table, site_reference="sum", smoothing=git.smoothing),
    spreading=lambda r: 10 ** steep.log10_g(np.asarray(r)),
)
both = steep_fit.table.merge(steep.events, on="event", suffixes=("", "_true"))
error = np.log10(both["fc"] / both["fc_true"])
print(f"true falloff 2.5, gamma 2: {error.mean():+.3f} mean, {np.sqrt(np.mean(error**2)):.3f} rms")
```

### Source depth and the medium

The moment conversion constant, $4\pi\rho\beta^3 R_0/(R_{\theta\phi} F)$,
changes with the density $\rho$ and shear velocity $\beta$ at the source. On
the local network with the density and velocity at each event's source depth
from a layered medium (shear velocity 2.8, 3.4 and 3.8 km/s and density
2,500, 2,700 and 2,850 kg/m³ in layers from 0, 5 and 10 km; 40 events up to
Mw 5.8, seed 0), the default `MediumConstants` (2,700 kg/m³, 3.5 km/s) move
each Mw by $\tfrac23\log_{10}(\rho_0\beta_0^3/\rho\beta^3)$, with $\rho_0$ and
$\beta_0$ the defaults and $\rho$, $\beta$ at the source: -0.087 to +0.216
here. The known-Mw offset takes out only the mean: over the events with their
plateau in the band, Mw after the offset is 0.105 rms with the defaults and
0.021 with the medium. With Mw fixed for the events whose corner is below the
band, their corners come back within 0.017 in $\log_{10}$ with the medium and
-0.031 to +0.213 off with the defaults.

```python
from specmod.magnitude import LayeredMedium

layers = LayeredMedium(
    tops_km=(0.0, 5.0, 10.0, 20.0),
    velocity=(2800.0, 3400.0, 3800.0, 4000.0),
    density=(2500.0, 2700.0, 2850.0, 2900.0),
    name="layers",
)
deep = local_spectra(0, n_events=40, mw=(1.5, 5.8), medium=layers)
deep_git = invert_git(deep.table, site_reference=deep.reference_sites())
deep_attenuation = fit_attenuation(deep_git, velocity_km_s=deep.velocity_km_s, hinges_km=[40.0, 70.0])
for kw in ({"medium": layers}, {}):
    deep_fit = fit_sources(
        deep_git,
        spreading=lambda r: 10 ** deep.log10_g(np.asarray(r)),
        known_mw=deep.known_mw,
        attenuation=deep_attenuation,
        **kw,
    )
    both = deep_fit.table.merge(deep.events, on="event", suffixes=("", "_true"))
    in_band = both[both["fc_true"] >= 2 * deep.frequencies.min()]
    error = in_band["mw_calibrated"] - in_band["mw_true"]
    print(f"{deep_fit.table['medium'].iloc[0]}: Mw after the offset {np.sqrt(np.mean(error**2)):.3f} rms")
```

### Large events: fixed magnitude

Above the magnitude whose corner lies below the band, the spectra show only
the falloff, which fixes $\Omega f_c^2$ and neither value alone.
`fixed_mw={event: Mw, ...}` holds those events' moments and fits their
corners alone. The fitted levels differ from the true moments by the offset
that `known_mw` measures, so the fixed moment is put on that level, with the
offset from the known events whose plateau lies in the band; `fixed_mw`
without such events is refused. `mw_fixed` marks the fixed events, and their
`mw_calibrated` is the Mw given.

```python
from specmod.inversion.synthetic import regional_spectra

large = regional_spectra(0, n_events=40, mw=(3.0, 6.8))
large_git = invert_git(large.table, site_reference=large.reference_sites())
below = large.events[large.events["fc"] < large.frequencies.min()]
held = fit_sources(
    large_git,
    known_mw=large.known_mw,
    fixed_mw=dict(zip(below["event"], below["mw"], strict=True)),
    attenuation=fit_attenuation(large_git, velocity_km_s=large.velocity_km_s, hinges_km=[100.0]),
)
both = held.table.merge(large.events, on="event", suffixes=("", "_true"))
print(both[both["mw_fixed"]][["event", "mw_calibrated", "fc", "fc_true", "fc_status"]].round(3))
print(f"offset {held.offset:+.3f} in log10 M0, from {held.known} of {len(large.known_mw)} known events")
```

With the events whose corner is below the band fixed at their true Mw (40
events up to Mw 5.8 local and 6.8 regional, seeds 0 and 1 of each), their
corners come back within 0.011 in $\log_{10}$ and every one is resolved. The
offset is not small under a sum reference (+0.06 to +0.10 in $\log_{10} M_0$
with 60 and 80 events, seed 0): with it ignored, the fixed events' corners
come out 0.03 (regional) and 0.05 (local) low, half the level error, since
$\Omega f_c^2$ is what the falloff fixes.

### Attenuation

`fit_attenuation(result, velocity_km_s=, hinges_km=)` fits
$\log_{10} P(R, f) = \log_{10} G(R) - \pi f (R - R_\text{ref}) \log_{10} e / (Q(f)\beta)$
to the path terms: $G$ as power laws joined at `hinges_km`, one at the
reference distance, and one $1/Q$ per frequency. A free $G$ at every node
would trade off exactly with a $Q$ proportional to frequency, since both
are linear in distance, so $G$ takes few slopes. `attenuation.quality` has
`frequency`, `inverse_q`, `stderr` and `q`; `attenuation.slopes` each
segment's slope; `attenuation.spreading` $\log_{10} G$ at the nodes. The
path values at one frequency are correlated through the smoothing, which
the weights ignore, so these standard errors are approximate.

```python
print(attenuation.slopes.round(3))
print(attenuation.quality.assign(true=spectra.quality(attenuation.quality["frequency"])).round(1))
```

On the regional case (7 to 1,600 km), $Q$ comes back 9 to 19% high at
1 Hz and above, and up to 1.6 times too high below, where $G$ and $Q$
trade off over these distances. On the local case (5 to 115 km) it comes
back 0.70 to 0.94 of the truth.

### A field along the paths

`field_lengths`, one row per table row and one column per cell (from
[`geodesic_paths`](#long-paths) or `path_lengths`), adds $L\,q(f)$ to each
record, $q$ one value per cell at each frequency in $\log_{10}$ amplitude per
km: a 2D or 3D perturbation of the path. Its mean, weighted by the path
length in each cell, is held at zero, so the node path $P$ keeps the
average. `field_prior` is a damping sigma, or a function of the block name
returning a constraint, such as `lambda b: soft("prior", covariance_prior(b,
centres, covariance), 1.0)` ([Fields along ray paths](#fields-along-ray-paths)).
`result.field` has `frequency`, `cell`, `value` and `stderr`. On the
regional case with a 2 by 2 checkerboard of strength $2\times10^{-4} f^{0.5}$
per km, the pattern came back with correlation 0.96, 0.99 and 1.00 at
0.58, 2.4 and 7 Hz (`tests/test_inversion_git.py`).

## Worked example: Magna's published G(R) and station corrections

Plateaus generated from the Magna paper's $G(R)$ (Table S3,
`DistanceCorrection.csv`) and station corrections (Table S4,
`StationCorrections.csv`), with Gaussian noise of 0.2, invert back to those
tables. This block needs a source checkout, where the tables are committed
under `studies/magna_2020/reference/`:

```python
from pathlib import Path

import specmod
from specmod.magnitude import seismic_moment

reference = Path(specmod.__file__).resolve().parents[2] / "studies/magna_2020/reference"
published_g = pd.read_csv(reference / "DistanceCorrection.csv")
published_s = pd.read_csv(reference / "StationCorrections.csv", encoding="utf-8-sig")
magna_nodes = published_g["Rn[km]"].to_numpy()
codes_s = [code.split("/")[0] for code in published_s["Station"]]
site = published_s["Sj"].to_numpy() - published_s["Sj"].mean()

rng = np.random.default_rng(1)
mw_true = rng.uniform(1.0, 4.0, 250)
rows = []
for i in range(250):
    for j in rng.choice(len(codes_s), int(rng.integers(8, 30)), replace=False):
        r = float(np.exp(rng.uniform(np.log(1.2), np.log(399.0))))
        rows.append({"event": f"ev{i:03d}", "station": codes_s[j], "rhyp": r, "j": j, "i": i})
synthetic = pd.DataFrame(rows)
synthetic["llpsp"] = (
    1.5 * mw_true[synthetic["i"]] + 9.1 - log10_conversion
    + np.interp(np.log10(synthetic["rhyp"]), np.log10(magna_nodes), published_g["G(Rn)"])
    + site[synthetic["j"]]
    + rng.normal(0.0, 0.2, len(synthetic))
)

magna = invert_plateau(
    synthetic,
    nodes_km=magna_nodes,
    known_mw={f"ev{i:03d}": mw_true[i] for i in range(9)},
    smoothing=1.35,
    smoothing_operator="dtd",
    smoothing_form="rows",
)
compare = magna.spreading.assign(published=published_g["G(Rn)"])
compare["z"] = (compare["log10_g"] - compare["published"]) / compare["stderr"]
print(compare.round(3))
print(f"largest |z| {compare['z'].abs().max():.2f}, misfit {magna.solution.misfit:.3f}")
assert compare["z"].abs().max() < 4
```

Every node comes back within its standard errors of the published value,
and the misfit equals the noise.

## Worked example: the Yellowstone ML model

The Yellowstone ML recalibration inverted 7,728 amplitudes for a distance
correction at 39 nodes, an ML per event and a correction per station, with
four ML fixed to moment-tensor Mw, four station corrections fixed and the
corrections summing to zero. Its
amplitudes and published model are committed under
`studies/ypml_recalibration/reference/` (MIT licence; the README there gives
the source and hashes). Written as terms and constraints here, the same
problem gives the published model to the ten decimal places it was stored to.
The events it used are the 10 with the most amplitudes in each cell of a
grid over longitude, latitude and depth, plus the events with moment
tensors; `limit_per_cell` repeats that selection from `events.csv`:

```python
import json

from specmod.inversion.terms import dtd

ypml_dir = Path(specmod.__file__).resolve().parents[2] / "studies/ypml_recalibration/reference"
amplitudes = pd.read_csv(ypml_dir / "amplitudes.csv")
published = json.loads((ypml_dir / "model.json").read_text())
ypml_nodes = np.asarray(published["nodes_km"], dtype=float)
event, events = codes(amplitudes["Evid"].astype(str), labels=list(published["MLi"]))
station, stations = codes(amplitudes["Net"] + "." + amplitudes["Sta"], labels=list(published["Sj"]))
fixed = np.array([events.index(e) for e in published["MLi_constraints"]])
fixed_ml = np.array(list(published["MLi_constraints"].values()))
fixed_sj = {k: v for k, v in published["Sj_constraints"].items() if k != "SUM"}
sj_index = np.array([stations.index(s) for s in fixed_sj])
sj_value = np.array(list(fixed_sj.values()))

ypml = Problem(
    parameters={"logA0n": ypml_nodes.tolist(), "MLi": events, "Sj": stations},
    terms=[
        Term("distance", interpolated("logA0n", ypml_nodes, "r", log=False)),
        Term("magnitude", lambda p, d: p["MLi"][d["event"]]),
        Term("station", lambda p, d: -p["Sj"][d["station"]]),
    ],
    data={"r": amplitudes["Rhyp"], "event": event, "station": station},
    observed=np.log10(amplitudes["halfAmpH"]),
    constraints=[
        hard("Sj sum", lambda p: jnp.sum(p["Sj"])[None]),
        hard("known ML", lambda p: p["MLi"][fixed] - fixed_ml),
        hard("known Sj", lambda p: p["Sj"][sj_index] - sj_value),
        soft("smoothing", dtd("logA0n"), sigma=1.0 / published["alpha"]),
    ],
).solve()
difference = np.abs(ypml.parameters["logA0n"] - np.asarray(published["logA0n"])).max()

located_events = pd.read_csv(ypml_dir / "events.csv")
moment_tensor_events = [
    50212935, 50277270, 50315205, 50357770, 50396715, 50398395,
    50443920, 50443120, 60026297, 60071202, 60203137, 60217692,
]
chosen_events = limit_per_cell(
    located_events,
    RegularGrid.from_bounds([(-113.5, -109.0), (43.7, 45.7), (0.0, 25.0)], [35, 35, 6]),
    10,
    event_column="Evid",
    coordinates=("EqLon", "EqLat", "EqDep"),
    rank="Namps",
    keep=moment_tensor_events,
    outside="keep",
)
assert set(chosen_events.table["Evid"]) == set(amplitudes["Evid"])
print(f"largest difference from the published distance correction: {difference:.1e}")
assert difference < 1e-9
```

## Worked example: bad amplitudes

Five per cent of the synthetic plateaus from
[A model from functions](#a-model-from-functions) are made bad, offset by 1
to 2 in $\log_{10}\Omega$. Without smoothing, so only the misfit differs,
least squares and Huber give about the same $g$ on the clean data, and Huber
is closer to the truth on the bad:

```python
known = {"e00": (true_m0[0] - 9.1) / 1.5, "e01": (true_m0[1] - 9.1) / 1.5}
bad_rows = rng.random(len(table)) < 0.05
offsets = rng.choice([-1.0, 1.0], len(table)) * rng.uniform(1.0, 2.0, len(table))
damaged = table.assign(llpsp=table["llpsp"] + np.where(bad_rows, offsets, 0.0))

errors = {}
for label, data in [("clean", table), ("5% bad", damaged)]:
    for misfit in ["least_squares", "huber"]:
        fit = invert_plateau(data, nodes_km=nodes, known_mw=known, smoothing=0, misfit=misfit)
        errors[label, misfit] = float(np.sqrt(np.mean((fit.spreading["log10_g"] - true_g) ** 2)))
        print(f"{label:>7}, {misfit:>13}: error in g {errors[label, misfit]:.3f}")
assert errors["5% bad", "huber"] < errors["5% bad", "least_squares"]
```

`studies/ypml_recalibration/robust_synthetic.py` runs the same comparison on
the 7,728 Yellowstone observations.

## Precision and size

Every call into JAX runs with 64-bit floats enabled, and the caller's
setting is restored afterwards. The Jacobian is formed densely, one column
per parameter: the Yellowstone problem above has 1,442 parameters and 7,728
observations.
