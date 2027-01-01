# Spectral inversion: design

The design of `specmod.inversion` and the plan for the parts not yet built.
The usage guide is [Inverting for spreading and site terms](../inversion.md).

| Part | What it solves for | Status |
|---|---|---|
| Framework | any sum of terms, under hard and soft constraints | built |
| Plateau inversion (G8 of [the Magna reproduction](magna-reproduction.md)) | $\log_{10} M_0$ per event, $\log_{10} G$ at distance nodes, $S_j$ per station, from long-period plateaus | built |
| Generalised inversion (GIT) | source, attenuation and site terms at each of many frequencies | planned |
| 2D and 3D path terms | a field on cells along each path, kriged to any grid | built |

## Framework

JAX, in the `inversion` extra. `specmod.inversion` is the only module that
imports it.

| Piece | Form |
|---|---|
| Parameters | named blocks, each a vector with a label per value |
| Term | `fn(params, data) -> prediction`, one value per observation; the prediction is the sum of the terms |
| Constraint | `fn(params) -> vector`; **hard** holds exactly (Lagrange multipliers), **soft** adds `vector / sigma` to the residuals |
| Matrix | `jax.jacfwd` of the prediction and of each constraint; no term builds one |
| Solve | `solve(misfit, algorithm)`, chosen separately (`specmod.inversion.solvers`). Misfits: least squares (default), Huber, L1, or the modeller's loss function. Algorithms: direct (default; Gauss-Newton with an exact KKT solve per step, iteratively reweighted for robust misfits), conjugate gradients, L-BFGS, Metropolis sampling, or the modeller's own through `Algorithm`/`Objective` |
| Hard constraints per algorithm | direct: exact; L-BFGS and Metropolis: exact when linear (solved in their null space), a nonlinear one raises; conjugate gradients: refused. Never dropped |
| Standard errors per misfit | least squares: the constrained normal matrix; Huber: Huber's asymptotic covariance; Metropolis: the samples; anything else: `nan` |
| Least-squares uncertainty | $Z (Z^\mathsf{T} A^\mathsf{T} A Z)^{-1} Z^\mathsf{T}$, $Z$ spanning the hard constraints' null space, scaled by $\chi^2/\nu$ unless asked not to |
| Identifiability | SVD of the stacked data, soft and hard rows at the starting values. Reports the number of free directions, the labels they move, and named uniform shifts between whole blocks. `solve()` raises on any free direction |
| Precision | float64 inside every call, through JAX's `enable_x64` context; the caller's setting is restored |

The dense Jacobian is one column per parameter. Solve times in the
development container: about 3.5 s at Magna's size (9,965 synthetic
observations, 657 parameters, measured once), and about 5.5 s for the
Yellowstone problem (7,728 observations, 1,442 parameters; 276 s over 50
solves). `smoothing="auto"` solves once per factor, 21 times by default.

## Plateau inversion

$$\log_{10}\Omega_{ij} = \log_{10} M_{0,i} - \log_{10} K_i + g(R_{ij}) + S_j$$

| Choice | Built as | Settled by |
|---|---|---|
| Solve | one linear least-squares solve under Lagrange constraints; no reweighting or outlier rejection | James: plain least squares. `lininvbox` does the same: one `scipy.linalg.lstsq` on the normal equations with the constraint rows |
| Nodes | `n_nodes` (18) evenly spaced in $\log_{10} R$ over the data's distances, or the user's | James |
| $g$ between nodes | linear in $\log_{10} R$ (`Tabulated` reads it back the same way); `interpolation="distance"` makes it linear in $R$ | open question 2 |
| Smoothing | rows $\alpha\,D^\mathsf{T}D\,g$, $D$ the first difference between neighbouring nodes: second differences inside, first differences at the ends. `smoothing_operator="differences"` adds first- and second-difference rows separately | between nodes: James. The $D^\mathsf{T}D$ form is `lininvbox`'s; open question 3 |
| Smoothing weight | `"auto"`: the largest curvature of the log-log L-curve over 20 factors from 0.01 to 5, with the curve kept for plotting; a number overrides it | James: Magna's 1.35 was picked by eye |
| $K$ | per event from a `LayeredMedium` at the source depth; `MediumConstants` otherwise, and for an event without a depth | James |
| Constraints | events of known Mw tied through $\log_{10} M_0 = 1.5 M_w + 9.1$; $\sum S_j = 0$. Either exact or within a stated uncertainty | the Magna notes |

Checked two ways:

- **Synthetic Magna tables.** Plateaus generated from `DistanceCorrection.csv`
  and `StationCorrections.csv` with Gaussian noise of 0.2 invert back within
  the standard errors: largest $|z|$ 1.96 over the 18 nodes, misfit 0.191
  (the guide's worked example, and `tests/test_inversion.py`). The Ω database
  is missing (Magna open question 1), so the published tables cannot yet be
  rebuilt from the paper's own data.
- **The Yellowstone ML model** (`sgjholt/YPMLRecalibration`, MIT). Its
  7,728 amplitudes, with $\alpha = 21.886$, $\sum S_j = 0$ and four ML fixed
  to moment-tensor Mw, give the published distance correction, 1,383 ML and
  20 station corrections to within $5.2\times10^{-11}$, the rounding of the
  stored values (`tests/test_inversion_ypml.py`). That model interpolates
  linearly in $R$ and smooths with $D^\mathsf{T}D$.

L-curve rules on the Yellowstone data, over its 50 factors from 0.1 to 500:
largest curvature on log-log axes picks 104.6; `lininvbox`'s own
`regularisation_optimiser` rule (smallest $|\Delta^2 \log_{10}$ roughness$|$)
picks 7.7; the published model used 21.9, chosen by eye.

### Open questions

Each changes the numbers.

1. **The Magna data selection.** "Stations with Ω from at least five
   events; events with at least three stations spanning a fifth of
   4.5–400 km, one of them UU.ASU4, UU.ASU5 or UU.NOQ." Applied once or
   repeated until the counts stopped changing, and is the span in km or in
   $\log_{10}$ km? Not built; `coverage` gives the counts the rules need.
2. **Interpolation in Magna's inversion.** `lininvbox` interpolates linearly
   in $R$. If the Magna inversion used it, `interpolation="distance"`
   reproduces it.
3. **Whether Magna's 1.35 is a $D^\mathsf{T}D$ weight.** It carries over only
   if the Magna inversion smoothed as `lininvbox` does; that it used
   `lininvbox` is an assumption.

**Events per cell.** `limit_per_cell` keeps the events with the most
observations in each cell of a layout: a `RegularGrid` (the default in the
guide), evenly spaced `VoronoiCells`, or any layout, function or label
column the modeller supplies. On the Yellowstone events, a 34 × 34 × 5 grid
and 10 per cell repeat the published selection exactly: 1,383 events.

### Least squares against Huber

`studies/ypml_recalibration/robust_synthetic.py`: synthetic $\log_{10} A$
from the published Yellowstone model at its 7,728 observations, Gaussian
noise 0.2, then 5% of the amplitudes offset by 0.5 to 1.5 in either
direction; inverted as the model was ($\alpha = 21.886$, four ML fixed,
$\sum S_j = 0$). Root mean square error of the distance correction over the
39 nodes, four noise draws:

| Seed | clean, least squares | clean, Huber | 5% bad, least squares | 5% bad, Huber |
|---|---|---|---|---|
| 0 | 0.038 | 0.024 | 0.065 | 0.039 |
| 1 | 0.064 | 0.073 | 0.051 | 0.057 |
| 2 | 0.032 | 0.025 | 0.138 | 0.018 |
| 3 | 0.044 | 0.022 | 0.036 | 0.024 |
| mean | 0.045 | 0.036 | 0.073 | 0.035 |

Huber halves the mean error with bad amplitudes, though not in every draw.
Its lower error on clean data comes from the smoothing: down-weighted data
rows give the fixed $\alpha$ more influence, and the true curve is smooth.
With the smoothing off (the guide's bad-amplitudes example, six draws), the
two misfits agree on clean data (0.031–0.053 against 0.032–0.056) and Huber
wins every draw with 5% bad data (0.035–0.078 against 0.127–0.177). A
robust misfit needs its own smoothing pick.

## Generalised inversion (planned)

Observations are spectral amplitudes $\log_{10} A_{ij}(f_k)$ at discrete
frequencies:

$$\log_{10} A_{ij}(f) = \log_{10} E_i(f) + \log_{10} P(R_{ij}, f) + \log_{10} Z_j(f)$$

- One problem per frequency, the same terms and constraints at each, batched
  with `jax.vmap` or solved as one block-diagonal system.
- Path: non-parametric, nodes in distance as in the plateau inversion, with
  $P = 1$ at a reference distance; or parametric, $G(R)\,e^{-\pi f R/(Q(f)\beta)}$.
- Site: a reference station or the average of a reference set fixed to 1
  (or to a known amplification), hard or soft.
- Source: free per event and frequency, or constrained to an $\omega^2$ model
  with the known moments, soft.
- Method from Morasca *et al.* (2025), doi:10.1785/0220250042, from the
  published equations. Their GITpy is GPL v3 or later and SpecMod is MIT, so
  none of its code is read into or ported to SpecMod.

## 2D and 3D path terms

| Piece | Built as |
|---|---|
| Cells | any layout from `specmod.inversion.cells`: `RegularGrid`, `VoronoiCells` (even or random), or the modeller's own, in 2D or 3D |
| Path term | `path_lengths` gives each straight path's length in each cell (pieces no longer than `step`, each in the cell of its midpoint); `path_integral` is $L q$ |
| Continuous field | `krige`: ordinary or simple kriging of cell values to any points, with each value's variance added to the diagonal; resampling to another grid is kriging to its centres |
| Several layouts | `mean_field`: the mean of layouts' solutions, each kriged to common points |
| Prior | `covariance_prior`: rows $W q$ with $W^\mathsf{T}W = C^{-1}$, as a soft constraint |
| Covariance | one `Covariance` (exponential, Gaussian or Matérn 3/2; sill and length) for both the prior and the kriging |
| Large problems | `solve(algorithm="cg")`: conjugate gradients on the normal equations, products from `jax.linearize` and `jax.vjp`, no matrix formed; soft constraints only, no standard errors |

Tests: checkerboards on a regular grid (2 × 2 and 4 × 4 squares, 1,500
random paths) come back with correlation above 0.9 and the right sign in
more than 90% of cells; a Voronoi checkerboard without noise comes back
exactly; on a smooth random field the covariance prior beats the mean of
several layouts, which beats one layout (`tests/test_inversion_field.py`).

On 2,500 Yellowstone event-to-station paths
(`studies/ypml_recalibration/field_synthetic.py`, defaults): a Matérn 3/2
field with correlation length 80 km on a 4 km grid, noise of 10% of the
data's standard deviation, 100 even Voronoi cells with prior standard
deviation 0.5 per cell. Error relative to the field's standard deviation,
over the 1,329 grid cells a path crosses:

| Method | Error |
|---|---|
| one layout, cell values | 1.01 |
| one layout, kriged | 0.58 |
| mean of 15 layouts, kriged | 0.29 |
| covariance prior, true length | 0.13 |
| covariance prior, half the length | 0.14 |
| covariance prior, twice the length | 0.17 |

The levels depend on the noise, correlation length, cell count and damping;
one layout's cell values are the most sensitive to them (0.88 to 1.80 over
eight settings tried). In all eight, one layout's cell values, one layout
kriged and the mean of layouts came in that order, worst first; the prior,
run at two of them, was best in both.

Not built: curved rays.

Snoke's integral method is out of scope for now.
