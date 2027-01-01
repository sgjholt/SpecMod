# Inverting for spreading and site terms

`specmod.inversion` fits a model written as a sum of terms, each a plain
function of named parameter blocks, to many observations at once. The
library builds the matrix by automatic differentiation, applies constraints
written as functions, and reports which parameter combinations the data leave
undetermined before it solves.

`invert_plateau` uses it to solve for $\log_{10} G(R)$ at distance nodes and
a correction $S_j$ per station from the long-period plateaus of many events
([Spreading and site terms from plateaus](#spreading-and-site-terms-from-plateaus)).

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
stations, $\log_{10}\Omega = \log_{10} M_0 - \log_{10} K + g(R) + S$, and
writes that model term by term. $K$ is the moment of a 1 m s plateau at 1 km,
from `seismic_moment`:

```python
import jax.numpy as jnp
import numpy as np
import pandas as pd

from specmod.inversion import Problem, Term, hard, soft
from specmod.inversion.terms import codes, interpolated, roughness
from specmod.magnitude import seismic_moment

log10_k = float(np.log10(seismic_moment([1.0], [1.0]))[0])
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
    - log10_k
    + np.interp(np.log10(table["rhyp"]), np.log10(nodes), true_g)
    + true_site[station]
    + rng.normal(0.0, 0.1, len(table))
)

terms = [
    Term("source", lambda p, d: p["source"][d["event"]] - log10_k),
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

$$\log_{10}\Omega_{ij} = \log_{10} M_{0,i} - \log_{10} K_i + g(R_{ij}) + S_j$$

for event moments, $g = \log_{10} G$ at distance nodes and station
corrections $S_j$. $K_i$ is the moment constant of
[How a spectrum is processed, §9](processing.md#9-moment-and-magnitude):
one value from `MediumConstants`, or each event's own from a layered medium at
its source depth ([The medium at the source](processing.md#the-medium-at-the-source)).

`table` holds one row per event and station:

| Column | Contents | Keyword |
|---|---|---|
| `event` | event label | `event_column` |
| `station` | station code; taken from `id` (`NET.STA.LOC.CHA`) when absent | `station_column` |
| `rhyp` | distance, km, within the nodes | `distance_column` |
| `llpsp` | $\log_{10}\Omega$ | `plateau_column` |
| `depth_km` | source depth, km; read only with `medium` | `depth_column` |

Keyword arguments:

| Argument | Default | Sets |
|---|---|---|
| `known_mw` | required | event label → Mw, tying $\log_{10} M_0 = 1.5\,M_w + 9.1$ |
| `known_mw_sigma` | `None` | `None` ties exactly; a number ties within that many magnitude units |
| `site_sum_sigma` | `None` | $\sum S_j = 0$ exactly, or within this value |
| `nodes_km` | `None` | distance nodes for $g$; `None` places `n_nodes` evenly in $\log_{10} R$ from the shortest distance to the longest |
| `n_nodes` | 18 | number of nodes when `nodes_km` is `None` |
| `interpolation` | `"log_distance"` | $g$ is linear in $\log_{10} R$ between nodes; `"distance"` makes it linear in $R$ |
| `smoothing` | `"auto"` | weight of the smoothing rows on $g$; `"auto"` picks it from an L-curve ([Choosing the smoothing](#choosing-the-smoothing)), a number sets it, `0` turns smoothing off |
| `smoothing_operator` | `"dtd"` | rows `smoothing` × $D^\mathsf{T}D\,g$, $D$ the first difference between neighbouring nodes: second differences inside, first differences at the two ends. `"differences"` adds first- and second-difference rows, each weighted by `smoothing` |
| `smoothing_coordinate` | `"index"` | for `"differences"`: between neighbouring nodes, or divided by the node spacing in $\log_{10} R$ with `"log_distance"` |
| `constants` | `MediumConstants()` | $K$, and the radiation pattern, free surface and reference distance with `medium` |
| `medium`, `depth_column` | `None`, `"depth_km"` | a `LayeredMedium` giving density and velocity at each event's depth; an event without a depth takes `constants` |
| `terms`, `constraints` | none | added to the built-in ones |
| `misfit`, `algorithm` | `"least_squares"`, `"direct"` | passed to `solve` ([Misfit and algorithm](#misfit-and-algorithm)), for the L-curve scan too |

```python
from specmod.inversion import invert_plateau

known = {"e00": (true_m0[0] - 9.1) / 1.5, "e01": (true_m0[1] - 9.1) / 1.5}
result = invert_plateau(table, nodes_km=nodes, known_mw=known, smoothing=1.35)
print(result.spreading.head())
print(result.sites.head())
print(result.events.head())
```

`result.spreading` has `distance_km`, `log10_g` and `stderr`;
`result.sites` has `station`, `correction`, `stderr` and `n`;
`result.events` has `event`, `log10_m0`, `mw`, `stderr`, `n` and `medium`,
where that event's $K$ came from.

The results plug into [station and event Mw](magnitudes.md):
`result.spreading_model()` is a `Tabulated` spreading model, interpolated as
$g$ was inverted, and `result.station_corrections()` a station-correction
mapping.

```python
from types import SimpleNamespace

from specmod.magnitude import event_magnitude

one = table[table["event"] == "e05"].assign(
    id=lambda t: "XX." + t["station"] + "..HHT"
)
mw = event_magnitude(
    SimpleNamespace(table=one, contributing=()),
    spreading=result.spreading_model(),
    station_corrections=result.station_corrections(),
)
print(mw.value, (true_m0[5] - 9.1) / 1.5)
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
nodes marked, and `distance_nodes(distances, n)` returns the default nodes.

```python
import matplotlib

matplotlib.use("Agg")

from specmod.inversion import coverage, distance_nodes, plot_coverage

report = coverage(table, nodes)
print(report.by_node.head())
print(report.connected, len(report.empty_intervals))
print(distance_nodes(table["rhyp"], 10).round(1))
figure = plot_coverage(table, nodes)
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
default the fit table's `olon`, `olat` and `dep`. Events in `keep` stay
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

located = table.assign(
    olon=table["event"].map({e: rng.uniform(-112.6, -111.6) for e in events}),
    olat=table["event"].map({e: rng.uniform(40.3, 41.2) for e in events}),
    dep=table["event"].map({e: rng.uniform(1.0, 15.0) for e in events}),
)
grid = RegularGrid.from_bounds([(-112.6, -111.6), (40.3, 41.2), (0.0, 20.0)], [5, 5, 3])
selection = limit_per_cell(located, grid, 2, keep=["e00"], outside="keep")
print(selection.events["kept"].sum(), "of", len(selection.events), "events kept")

first = located.groupby("event").first()
voronoi = VoronoiCells.even_over(first["olon"], first["olat"], 9, depth_km=first["dep"], seed=0)
thinned = limit_per_cell(located, voronoi, 2)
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

magna = Projection.centred_on(first["olon"], first["olat"])
east, north = magna.forward([-112.08, -111.0], [40.75, 41.5])
projected = float(np.hypot(east[1] - east[0], north[1] - north[0]))
print(f"{projected:.3f} km projected, {geodesic_distance_km(-112.08, 40.75, -111.0, 41.5):.3f} km geodesic")
print(magna.inverse(east, north))
```

### Choosing the smoothing

With `smoothing="auto"`, `invert_plateau` solves once per factor in
`smoothing_factors` (default: 20 values evenly spaced in $\log_{10}$ from
0.01 to 5) and keeps the factor where the L-curve, $\log_{10}$ mean square
residual against $\log_{10}$ roughness, bends most. Roughness is the norm of
the second differences of $g$ between neighbouring nodes. `result.l_curve`
holds the curve (`table`: `smoothing`, `mse`, `misfit`, `roughness`) and the
`pick`. Automatic rules of this kind disagree on real data, so plot the curve
and pass a number to override the pick:

```python
import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # this small example picks the largest factor
    auto = invert_plateau(table, nodes_km=nodes, known_mw=known)
print(auto.smoothing, auto.l_curve.table.round(4).head())
axes = auto.l_curve.plot(chosen=1.35)
chosen = invert_plateau(table, nodes_km=nodes, known_mw=known, smoothing=1.35)
```

A pick at either end of the factors scanned raises a warning: widen
`smoothing_factors` or choose by eye.

`scan_smoothing(table, factors, **options)` returns the same `LCurve`
without the final solve; `pick_smoothing(curve_table)` applies the rule to
any table with `smoothing`, `mse` and `roughness`.

### Nodes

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
`with_nodes(nodes, add=, remove=)` applies the changes chosen.

```python
from specmod.inversion import node_diagnostics, with_nodes

intervals, node_table = node_diagnostics(result)
print(intervals[["low_km", "high_km", "observations", "bend_t", "split_km"]].round(2))
print(node_table[["distance_km", "off_line_z", "removable"]].round(2).head())
refined = with_nodes(nodes, add=intervals["split_km"])
```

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
    table, draws=30, seed=0, nodes_km=nodes, known_mw=known, smoothing=1.35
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

# The grid in km, as if centred on the Magna events' projection, back to lon/lat.
from specmod.inversion.field import field_table

print(field_table(magna, centres - size / 2, with_prior.parameters["q"]).head(3))
```

The errors are root mean square differences from the field, divided by its
standard deviation. `studies/ypml_recalibration/field_synthetic.py` runs the
same comparison on 2,500 Yellowstone event-to-station paths.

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
    1.5 * mw_true[synthetic["i"]] + 9.1 - log10_k
    + np.interp(np.log10(synthetic["rhyp"]), np.log10(magna_nodes), published_g["G(Rn)"])
    + site[synthetic["j"]]
    + rng.normal(0.0, 0.2, len(synthetic))
)

magna = invert_plateau(
    synthetic,
    nodes_km=magna_nodes,
    known_mw={f"ev{i:03d}": mw_true[i] for i in range(9)},
    smoothing=1.35,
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
