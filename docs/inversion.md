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
common constraints.

## Nonlinear terms

A term can be any differentiable function of its parameters. `solve()` takes
Gauss-Newton steps from `initial` until the step is below `tolerance`:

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

## Spreading and site terms from plateaus

`invert_plateau(table, ...)` solves

$$\log_{10}\Omega_{ij} = \log_{10} M_{0,i} - \log_{10} K + g(R_{ij}) + S_j$$

for event moments, $g = \log_{10} G$ at distance nodes (interpolated linearly
in $\log_{10} R$) and station corrections $S_j$. $K$ is the moment constant of
[How a spectrum is processed, §9](processing.md#9-moment-and-magnitude),
from `MediumConstants`.

`table` holds one row per event and station:

| Column | Contents | Keyword |
|---|---|---|
| `event` | event label | `event_column` |
| `station` | station code; taken from `id` (`NET.STA.LOC.CHA`) when absent | `station_column` |
| `rhyp` | distance, km, within the nodes | `distance_column` |
| `llpsp` | $\log_{10}\Omega$ | `plateau_column` |

Keyword arguments:

| Argument | Default | Sets |
|---|---|---|
| `nodes_km` | required | distance nodes for $g$ |
| `known_mw` | required | event label → Mw, tying $\log_{10} M_0 = 1.5\,M_w + 9.1$ |
| `known_mw_sigma` | `None` | `None` ties exactly; a number ties within that many magnitude units |
| `site_sum_sigma` | `None` | $\sum S_j = 0$ exactly, or within this value |
| `smoothing` | 1.35 | weight of the first- and second-difference rows on $g$; `0` turns them off |
| `smoothing_coordinate` | `"index"` | differences between neighbouring nodes; `"log_distance"` divides them by the node spacing in $\log_{10} R$ |
| `constants` | `MediumConstants()` | $K$ |
| `terms`, `constraints` | none | added to the built-in ones |

```python
from specmod.inversion import invert_plateau

known = {"e00": (true_m0[0] - 9.1) / 1.5, "e01": (true_m0[1] - 9.1) / 1.5}
result = invert_plateau(table, nodes_km=nodes, known_mw=known)
print(result.spreading.head())
print(result.sites.head())
print(result.events.head())
```

`result.spreading` has `distance_km`, `log10_g` and `stderr`;
`result.sites` has `station`, `correction`, `stderr` and `n`;
`result.events` has `event`, `log10_m0`, `mw`, `stderr` and `n`.

The results plug into [station and event Mw](magnitudes.md):
`result.spreading_model()` is a `Tabulated` spreading model and
`result.station_corrections()` a station-correction mapping.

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

### Choosing the smoothing

`scan_smoothing(table, factors, **options)` solves once per factor and
returns `smoothing`, `misfit` (root mean square residual) and `roughness`
(root sum square of the second divided differences of $g$ against
$\log_{10} R$), the two axes of an L-curve:

```python
from specmod.inversion import scan_smoothing

curve = scan_smoothing(
    table, [0.01, 0.1, 1.35, 5.0], nodes_km=nodes, known_mw=known
)
print(curve)
```

## Precision

Every call into JAX runs with 64-bit floats enabled, and the caller's
setting is restored afterwards. The Jacobian is formed densely, one column
per parameter.
