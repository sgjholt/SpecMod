# Spectral inversion: design

The design of `specmod.inversion` and the plan for the parts not yet built.
The usage guide is [Inverting for spreading and site terms](../inversion.md).

| Part | What it solves for | Status |
|---|---|---|
| Framework | any sum of terms, under hard and soft constraints | built |
| Plateau inversion (G8 of [the Magna reproduction](magna-reproduction.md)) | $\log_{10} M_0$ per event, $\log_{10} G$ at distance nodes, $S_j$ per station, from long-period plateaus | built |
| Generalised inversion (GIT) | source, attenuation and site terms at each of many frequencies | built |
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
| Coordinates | `Projection`, with pyproj: azimuthal equidistant on WGS84 centred on the data by default, or any projected CRS; east, north and depth in km for Voronoi cells, kriging and paths; `inverse` and `to_wkt` for results. Source-station distance and azimuth stay geodesic. Largest error against WGS84 geodesics for random pairs within 400 km of Magna: under 0.3 km centred equidistant, over 10 km for flat km-per-degree scaling (`tests/test_inversion_geo.py`) |
| Precision | float64 inside every call, through JAX's `enable_x64` context; the caller's setting is restored |

The dense Jacobian is one column per parameter. Solve times in the
development container: about 3.5 s at Magna's size (9,965 synthetic
observations, 657 parameters, measured once), and about 5.5 s for the
Yellowstone problem (7,728 observations, 1,442 parameters; 276 s over 50
solves). `smoothing="auto"` solves once per factor and once more, 26 times by default.

## Plateau inversion

$$\log_{10}\Omega_{ij} = \log_{10} M_{0,i} - \log_{10}\frac{4\pi\rho_i\beta_i^3 R_0}{R_{\theta\phi} F} + g(R_{ij}) + S_j$$

with $R_0 = 1$ km, from $M_0 = 4\pi\rho\beta^3 R\,\Omega_0/(R_{\theta\phi} F)$:
$\rho_i$ and $\beta_i$ the density and shear velocity at event $i$'s source,
$R$ the distance, $\Omega_0$ the plateau, $R_{\theta\phi}$ the average
radiation pattern and $F$ the free-surface factor. The subtracted factor is
the moment conversion constant.

| Choice | Built as | Settled by |
|---|---|---|
| Solve | one linear least-squares solve under Lagrange constraints; no reweighting or outlier rejection | James: plain least squares. `lininvbox` does the same: one `scipy.linalg.lstsq` on the normal equations with the constraint rows |
| Nodes | evenly spaced in $\log_{10} R$ over the data's distances, 8 per factor of ten in distance (`nodes_per_decade`), so local and regional sets get the same spacing; or `n_nodes`, or the user's | log spacing: James. The per-decade count replaces a fixed 18 (Magna's), from the review of PR #74 |
| $g$ between nodes | linear in $\log_{10} R$ (`Tabulated` reads it back the same way); `interpolation="distance"` makes it linear in $R$ | James: the Magna inversion used an earlier version of the Yellowstone code, so linear in $R$ is likely there, not confirmed |
| Smoothing | `"curvature"` (default): second differences of $g$. `"differences"`: first- and second-difference rows. `"dtd"`: $D^\mathsf{T}D\,g$, $D$ the first difference between neighbouring nodes, second differences inside and first differences at the ends, with the row form only. With the row form, any of them against the node index or divided by the spacing in $\log_{10} R$ (`smoothing_coordinate`) | James: curvature by default. The $D^\mathsf{T}D$ form is `lininvbox`'s, and likely Magna's 1.35, not confirmed; its end rows flatten $g$ where data are few (measured below) |
| Node refinement | `node_diagnostics` tests the residuals for a bend between each pair of nodes and suggests a node where the data support one; it marks nodes on the line through their neighbours as removable. `with_nodes` adds and removes them. Nothing is changed without the modeller | James: nodes are log-spaced for geometric spreading; more may be needed where G(R) is complex, fewer where it changes little |
| Error bars | analytic, or `bootstrap_plateau`: whole events drawn with replacement (the default) or single observations; events of known Mw kept in every draw with their own rows redrawn | suggested, built |
| ML anchor | `terms.value_at` fixes an interpolated curve at one distance; `anchors.hutton_boore_1987` gives $-\log_{10} A_0$ (3.0 at 100 km, 1.99 at 17 km) | suggested, built |
| Smoothing weight | `"auto"`: the largest curvature of the log-log L-curve over 25 factors from 0.01 to 100 times `smoothing_scale`, $\sqrt{|J_g|^2/|R|^2}$, so the range follows the number of observations, their sigma, the nodes and the operator; the curve is kept for plotting; a number overrides it | James: Magna's 1.35 was picked by eye. The range from the data replaces Magna's 0.01 to 5, which left out Yellowstone's 21.9: review of PR #74 |
| Smoothing form | `"integral"` (default): penalty $\lambda^2 W \int (g'')^2 dx$, $W = \sum 1/\sigma^2$, midpoint rule over the nodes, for `"curvature"` and `"differences"`. `"rows"`: the factor multiplies the rows, penalty $\alpha^2\lvert Rg\rvert^2$, `lininvbox`'s convention (479 for Yellowstone's 21.886), for raw factors. The L-curve's roughness is the penalty's own norm at factor 1 | the Yellowstone form reproduces the published model to 5e-11; the form $\alpha\lvert Dg\rvert^2$ with the same 21.886 moves the distance correction by up to 0.115. James: the integral form by default, the raw factor kept. Magna's 1.35 scales to about 11 on Yellowstone's nodes and data ($\sqrt{N}\,h^{-1.5}$, median spacings 0.114 and 0.026); how the Magna code applied its 1.35 is not known |
| Plateau sigma | `sigma_column` (none by default): each plateau's reported error as its sigma, with `sigma_floor` added in quadrature. All missing (Powell): a warning and equal weights. Some missing: refused, or `missing_sigma` = `"median"`, `"drop"` or `"equal"` | James: equal weights by default, no floor. The reported error alone makes Mw worse (measured below) |
| Site labels | `NET.STA`, from `network` and `station` or from `id`; `station_aliases` merges labels on purpose; `station_moments` looks up `NET.STA` first, then the station code | review of PR #74: codes alone merged two regional stations |
| $g$ by group | `spreading_by`: one $g$ block per value (phase, region), own nodes and smoothing rows, source terms shared; a group tied to nothing is reported. `site_by_group`: site terms per group, each summing to zero over its own stations. `group_constants`, `group_medium`: a group's own moment conversion constant; otherwise every group's is the S-wave one, which a layered medium makes depth-dependent relative to P | review of PR #74, as an option. James: separate site terms per group as an option, off by default |
| Moment conversion constant | density and velocity at each event's source depth from a `LayeredMedium`; `MediumConstants` otherwise, and for an event without a depth | James |
| Constraints | events of known Mw tied through $\log_{10} M_0 = 1.5 M_w + 9.1$; $\sum S_j = 0$. Either exact or within a stated uncertainty | the Magna notes |

Checked two ways:

- **Synthetic Magna tables.** Plateaus generated from `DistanceCorrection.csv`
  and `StationCorrections.csv` with Gaussian noise of 0.2 invert back within
  the standard errors: largest $|z|$ 1.96 over the 18 nodes, misfit 0.191
  (the guide's worked example, and `tests/test_inversion.py`). The Ω database
  is missing (Magna open question 1), so the published tables cannot yet be
  rebuilt from the paper's own data.
- **The Yellowstone ML model** (`sgjholt/YPMLRecalibration`, MIT), the
  published `YPML-model-MLi-4-Sj-5`. Its 7,728 amplitudes, with
  $\alpha = 21.886$, four ML fixed to moment-tensor Mw, four station
  corrections fixed and $\sum S_j = 0$, give the published distance
  correction to $5.0\times10^{-11}$, the 20 station corrections to
  $4.8\times10^{-11}$ and the 1,383 ML to $5.7\times10^{-11}$, the rounding
  of the stored values (`tests/test_inversion_ypml.py`). That model
  interpolates linearly in $R$ and smooths with $D^\mathsf{T}D$.

L-curve rules on the Yellowstone data, over its 50 factors from 0.1 to 500.
With the published model's constraints, largest curvature on log-log axes
and `lininvbox`'s own `regularisation_optimiser` rule (smallest
$|\Delta^2 \log_{10}$ roughness$|$) both pick 87.9; with the preliminary
model's (no station corrections fixed), they pick 104.6 and 7.7. The
published model used 21.9, chosen by eye.

### Local and regional scale

The main tests are two synthetic networks from
`specmod.inversion.synthetic` (`tests/test_inversion_synthetic.py`): a local
one (25 stations within 80 km, 150 events of Mw 1 to 3.5, 3 to 120 km) and a
regional one (60 stations in four networks reaching 1,200 km with repeated
station codes, 100 events of Mw 3 to 5.5, 10 to 1,600 km). Plateaus carry a
reported error per row (log-normal about 0.05) and 0.1 of scatter the fits do
not report. Yellowstone stays as one regression check.

Error in $g$, rms over the nodes, automatic pick, reported errors with a 0.1
floor:

| Operator | local, seed 0 | local, seed 1 | regional, seed 0 | regional, seed 1 |
|---|---|---|---|---|
| `"dtd"` | 0.136 | 0.151 | 0.226 | 0.198 |
| `"differences"` | 0.196 | 0.210 | 0.310 | 0.263 |
| `"curvature"` | 0.027 | 0.022 | 0.044 | 0.028 |

The $D^\mathsf{T}D$ and first-difference rows penalise slope, and $g$ falls
with slope near $-1$, so the end nodes, where data are few, are pulled flat
(0.37 off at the nearest node of the local case). Mw error rms is 0.011 to
0.024 under all three. Index and log-distance coordinates gave identical
results on the default, evenly log-spaced nodes.

Mw error rms and the spread of error over its standard error, curvature
smoothing:

| Weights | local, seed 0 | local, seed 1 | regional, seed 0 | regional, seed 1 |
|---|---|---|---|---|
| reported errors alone | 0.032, 1.58 | 0.023, 1.36 | 0.017, 1.67 | 0.019, 1.55 |
| reported errors, floor 0.1 | 0.017, 0.86 | 0.021, 0.84 | 0.011, 0.90 | 0.013, 0.99 |
| equal | 0.018, 0.86 | 0.021, 0.89 | 0.011, 0.91 | 0.014, 1.00 |

On the regional case, labelling sites by station code alone merges 60
stations into 20: Mw error rms 0.028 against 0.017 and misfit 1.8 times, reported errors without a floor.

`smoothing_scale` on the two studies: Yellowstone 4.77 (its 21.9 is 4.6 times
it, the automatic rules' 87.9 18 times); the Magna-table synthetic 3.14
(Magna's 1.35 is 0.43 times). Both lie inside the default range.

Defaults, as James settled them: `"curvature"` with `"integral"`, equal
weights with no floor, site terms shared across groups unless
`site_by_group`. Under them, the same cases give $g$ error rms 0.022, 0.019
(local, seeds 0 and 1) and 0.048, 0.018 (regional), and Mw error rms 0.011
to 0.021.

`smoothing_form="integral"` on the same cases: the automatic λ was 0.0125
(local) and 0.011 (regional); every row doubled left $g$ unchanged to
$10^{-11}$, where the row form moved it by 0.008 to 0.009; the nodes doubled
moved $g$ at the old nodes by at most 0.002, against 0.029 and 0.044 for
rows by index and 0.009 and 0.036 for rows in log distance.

### The Magna inversion, as answered

- **Code**: an earlier version of the Yellowstone code. A reproduction of
  G8 uses `interpolation="distance"`, `smoothing_operator="dtd"` and
  `smoothing=1.35`; the first two are likely, not confirmed.
- **Selection**: exploratory checks and the event selection came first, once,
  then the inversion; distances in km. `coverage` and `limit_per_cell` give
  the counts and the per-cell limit. Events are not dropped to improve the fit
  without a reason the modeller can state.
- **Nodes**: log-spaced, for geometric spreading; the spacing is refined where
  the data show G(R) bending (`node_diagnostics`).

**Events per cell.** `limit_per_cell` keeps the events with the most
observations in each cell of a layout: a `RegularGrid` (the default in the
guide), evenly spaced `VoronoiCells`, or any layout, function or label
column the modeller supplies. On the Yellowstone events, a 34 × 34 × 5 grid
and 10 per cell repeat the published selection exactly: 1,383 events.

### Least squares against Huber

`studies/ypml_recalibration/robust_synthetic.py`: synthetic $\log_{10} A$
from the published Yellowstone model at its 7,728 observations, Gaussian
noise 0.2, then 5% of the amplitudes offset by 0.5 to 1.5 in either
direction; inverted as the model was ($\alpha = 21.886$, four ML and four
station corrections fixed, $\sum S_j = 0$). Root mean square error of the distance correction over the
39 nodes, four noise draws:

| Seed | clean, least squares | clean, Huber | 5% bad, least squares | 5% bad, Huber |
|---|---|---|---|---|
| 0 | 0.041 | 0.023 | 0.063 | 0.035 |
| 1 | 0.060 | 0.067 | 0.047 | 0.051 |
| 2 | 0.037 | 0.025 | 0.131 | 0.015 |
| 3 | 0.037 | 0.020 | 0.045 | 0.022 |
| mean | 0.044 | 0.034 | 0.072 | 0.031 |

Huber halves the mean error with bad amplitudes, though not in every draw.
Its lower error on clean data comes from the smoothing: down-weighted data
rows give the fixed $\alpha$ more influence, and the true curve is smooth.
With the smoothing off (the guide's bad-amplitudes example, six draws), the
two misfits agree on clean data (0.031–0.053 against 0.032–0.056) and Huber
wins every draw with 5% bad data (0.035–0.078 against 0.127–0.177). A
robust misfit needs its own smoothing pick.

## Generalised inversion

$$\log_{10} A_{ij}(f) = \log_{10} E_i(f) + \log_{10} P(R_{ij}, f) + \log_{10} Z_j(f)$$

Method from Castro *et al.* (1990) and Morasca *et al.* (2025, *Seismol.
Res. Lett.* 96, 3866-3879, doi:10.1785/0220250042), from the published form:
their eq. 1, both constraints, eq. 2 without kappa and eqs. 13 and 14 with
$k_r = 0$ checked against the code. Their eq. 4 as printed gives $f_c$ 100
times too high with $M_0$ in N m and 3 MPa; SpecMod uses
$f_c = 0.4906\,\beta\,(\Delta\sigma/M_0)^{1/3}$ in SI units. Their GITpy is GPL v3 or
later and SpecMod is MIT, so none of its code is read into or ported to
SpecMod.

| Choice | Built as | Settled by |
|---|---|---|
| Problems | one per frequency, each with the records that frequency has; nodes shared by every frequency | the request: records differ by frequency after the signal-to-noise check |
| Path | non-parametric: values at distance nodes, interpolated as in the plateau inversion, smoothed with the plateau defaults (curvature, integral form), one factor picked by L-curve at the frequency with most records and held at every frequency | reuse of the plateau inversion |
| Source against path | hard: $P(R_\text{ref}, f) = 1$; by default $R_\text{ref}$ is the smallest node with at least 20 records between its neighbouring nodes at every solved frequency, reported with the count per frequency; a number overrides it | the request, after Morasca *et al.* (2025), who pin it at 10 km, the smallest distance with good data |
| Source against site | hard: the mean of every site term is 0 (default), one station's term is 0, or the mean over named stations of term minus known response is 0; the choice is reported per frequency | suggested on request, built |
| Checks | per frequency: enough records, one connected group of events and stations, every level fixed; a frequency that fails is reported with no values | suggested on request, built |
| Source model | `fit_sources`: $\log_{10}\Omega + n \log_{10}(2\pi f) - \log_{10}(1 + (f/f_c)^\gamma) + c(f)$ per event, weighted by the inversion's standard errors; $M_0$ from $\Omega$ at the reference distance. Corners on a grid first (the level exact at each), then the resolved events refined together for their errors. A corner whose $\Delta\chi^2 = 4$ range stays open at the grid's end is reported as above or below the band, with a limit and no value | the request: Mw and fc. The grid replaced undamped Gauss-Newton steps, which failed on small events with corners above the band (review of #76) |
| Shared correction | $c(f)$, one value per frequency for every event, zero at the lowest; on by default after a sum reference, off otherwise; refused with fewer than 3 resolved corners or corners spanning under 0.3 in $\log_{10}$ | suggested on review of #76, built. With known references and the reference distance at the first well-sampled node, the shared corner error is -0.007 to +0.045 (local) and +0.002 to +0.016 (regional) without it, -0.008 to +0.010 and +0.001 to +0.005 with it; whether to turn it on there by default is open |
| Known Mw | the mean of known minus fitted $\log_{10} M_0$ over the known events whose plateau lies in the band (corner, or its lower limit, at least twice the lowest fitted frequency), reported and applied as `mw_calibrated`; it ties only the long-period level. Morasca *et al.* (2025) apply known Mw the same way, as one average offset after the inversion | suggested on request, built. With the correction, Mw before the offset sits 0.021 to 0.059 low on the synthetics, and within 0.004 after it |
| Fixed Mw | `fixed_mw`: the event's level held at its moment shifted by the known-Mw offset, its corner the only free value; refused without known events whose plateau is in the band | the request, after Morasca *et al.* (2025), who fix Mw above 5.5 where $f_c$ is below the band. The offset matters: ignored under a sum reference, the fixed events' corners come out 0.03 to 0.05 low |
| Fit band | `frequency_range`: one range, a range per event, or a function of Mw | the request, after Morasca *et al.* (2025) |
| Moment conversion constant | `fit_sources(medium=)`: density and velocity at each event's source depth (kept by `invert_git` from the table), `MediumConstants` without a medium or a depth, the choice reported per event; used for `m0`, the known-Mw offset and `fixed_mw` | James, on the plateau version: "If we have a velocity/density model then source depth variation makes sense. If not, then constant." |
| Reference checks | a reference station the table never has is refused; a sum over different stations at different frequencies is warned of, with the count per frequency | review of #76 |
| Attenuation | `fit_attenuation`: $G(R)$ as power laws joined at given hinges, one $1/Q$ per frequency; a free $G$ per node trades off exactly with $Q \propto f$ | suggested on request (parametric paths), built as a second step |
| 2D/3D | `field_lengths`: a field on cells added along each path, its path-weighted mean held at zero, with a damping or covariance prior | the request |
| Solve | least squares, direct, by default; misfit and algorithm passed through | the request |

Measured on the synthetic networks (seed 0), rock stations' known responses
as the reference, reference distance 9.5 km (local) and 52 km (regional),
reference-distance decay removed, no correction: path rms 0.024 and 0.063;
site rms 0.015 and 0.031; Mw error +0.007 and -0.014 on average, 0.011 and
0.015 rms, +0.003 and +0.002 after the known-Mw offset; $\log_{10} f_c$
error -0.007 and +0.004 on average, 0.026 and 0.009 rms; errors over
standard errors spread by 0.79 to 1.26. $Q$ comes back 9 to 19% high at
1 Hz and above on the regional case and 0.70 to 0.94 of the truth on the
local one. With $1/R$ for the spreading to the reference distance, Mw is
0.058 low on the local case ($G \propto R^{-1.1}$ there) and +0.003 after
the offset.

With the sites summing to zero (seeds 0 to 2), the corners come out 0.37 to
0.39 low in $\log_{10}$ (local) and 0.19 to 0.20 low (regional) without the
correction, and within 0.008 with it. With a true falloff of 1.7 or 2.5 and
$\gamma = 2$ fitted, the mean corner error stays within 0.061 and the rms
reaches 0.156.

Events with $f_c$ below the band (40 events up to Mw 5.8 local and 6.8
regional, seeds 0 and 1): with their Mw fixed, their corners come back
within 0.011 in $\log_{10}$.

With density and velocity from a layered medium at each event's source
depth (local network, 40 events, seed 0), the default `MediumConstants`
leave Mw after the offset 0.105 rms over the events with their plateau in
the band, against 0.021 with the medium.

Constrained steps are solved in the hard constraints' null space. Solved
through the normal matrix, a constraint beside data rows of order $10^3$
(path lengths in km) was left at $10^{-4}$; in the null space it holds to
rounding. The plateau inversion's published numbers and the Yellowstone
reproduction are unchanged by it.

Next: the comparison with GITpy, then Snoke's method.

## 2D and 3D path terms

| Piece | Built as |
|---|---|
| Cells | any layout from `specmod.inversion.cells`: `RegularGrid`, `VoronoiCells` (even or random), or the modeller's own, in 2D or 3D |
| Coordinates | east, north and depth in km from a `Projection` (azimuthal equidistant centred on the data by default); a straight path in it stands for the source-station geodesic, within 0.01 km in length over the Yellowstone paths; `field_table` converts a field back to longitude and latitude with the CRS |
| Long paths | `geodesic_paths`: pieces along the WGS84 geodesic, projected, with true lengths; in 3D the straight chord through the Earth (default) or the geodesic with depth linear along it (`through="surface"`). A straight line in the centred projection strays from the projected geodesic by up to 0.17 km within 400 km of the centre, 2.9 km within 1,000 km and 23.6 km within 2,000 km (400 random pairs about two centres). The Yellowstone study keeps straight lines: its paths are within 400 km. Added on review of PR #74. James: chord by default; `"surface"` for Lg |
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
deviation 0.5 per cell. Stations, events, cells and grid are in km in an
azimuthal equidistant projection centred on the data. Error relative to the
field's standard deviation, over the 1,342 grid cells a path crosses, for
three seeds (the seed sets the field, the noise and the layouts):

| Method | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| one layout, cell values | 0.78 | 0.32 | 0.59 | 0.56 |
| one layout, kriged | 0.63 | 0.24 | 0.39 | 0.42 |
| mean of 15 layouts, kriged | 0.40 | 0.25 | 0.33 | 0.33 |
| covariance prior, true length | 0.29 | 0.10 | 0.14 | 0.17 |
| covariance prior, half the length | 0.29 | 0.14 | 0.16 | 0.19 |
| covariance prior, twice the length | 0.30 | 0.10 | 0.15 | 0.18 |

The levels change from seed to seed (one layout's cell values from 0.32 to
0.78) and with the noise, correlation length, cell count and damping. The
prior is best in every seed; a length off by a factor of two costs up to
0.04. The mean of layouts beats one kriged layout in seeds 0 and 2 and is
slightly worse in seed 1 (0.25 against 0.24).

Not built: curved rays.

Snoke's integral method comes after the GITpy comparison.
