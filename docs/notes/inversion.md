# Spectral inversion: design

The design of `specmod.inversion` and the plan for the parts not yet built.
The usage guide is [Inverting for spreading and site terms](../inversion.md).

| Part | What it solves for | Status |
|---|---|---|
| Framework | any sum of terms, under hard and soft constraints | built |
| Plateau inversion (G8 of [the Magna reproduction](magna-reproduction.md)) | $\log_{10} M_0$ per event, $\log_{10} G$ at distance nodes, $S_j$ per station, from long-period plateaus | built |
| Generalised inversion (GIT) | source, attenuation and site terms at each of many frequencies | planned |
| 2D and 3D path terms | attenuation on a grid of cells along each path | planned |

## Framework

JAX, in the `inversion` extra. `specmod.inversion` is the only module that
imports it.

| Piece | Form |
|---|---|
| Parameters | named blocks, each a vector with a label per value |
| Term | `fn(params, data) -> prediction`, one value per observation; the prediction is the sum of the terms |
| Constraint | `fn(params) -> vector`; **hard** holds exactly (Lagrange multipliers), **soft** adds `vector / sigma` to the residuals |
| Matrix | `jax.jacfwd` of the prediction and of each constraint; no term builds one |
| Solve | Gauss-Newton; each step solves the KKT system of the constrained linear least-squares problem. A linear model converges in one step |
| Uncertainty | $Z (Z^\mathsf{T} A^\mathsf{T} A Z)^{-1} Z^\mathsf{T}$, $Z$ spanning the hard constraints' null space, scaled by $\chi^2/\nu$ unless asked not to |
| Identifiability | SVD of the stacked data, soft and hard rows at the starting values. Reports the number of free directions, the labels they move, and named uniform shifts between whole blocks. `solve()` raises on any free direction |
| Precision | float64 inside every call, through JAX's `enable_x64` context; the caller's setting is restored |

The dense Jacobian is one column per parameter. At about Magna's size (9,965
synthetic observations, 657 parameters) a solve took about 3.5 s in the
development container, measured once.

## Plateau inversion

$$\log_{10}\Omega_{ij} = \log_{10} M_{0,i} - \log_{10} K + g(R_{ij}) + S_j$$

- $g$ at nodes, linear in $\log_{10} R$ between them: the form
  `spreading.Tabulated` reads back, so the result feeds `station_moments`
  directly.
- $K$ from `MediumConstants`, the constant `seismic_moment` uses.
- Constraints as in the Magna notes: events of known Mw tied through
  $\log_{10} M_0 = 1.5 M_w + 9.1$, and $\sum S_j = 0$. Either can be soft.
- Smoothing: first and second differences of $g$, one weight for both
  (default 1.35).

Checked on synthetic plateaus generated from `DistanceCorrection.csv` and
`StationCorrections.csv` with Gaussian noise: $g$, $S_j$ and the free
moments come back within their standard errors, and the misfit equals the
noise (`tests/test_inversion.py::TestPlateauRecovery`). The Ω database is
missing (Magna open question 1), so the published tables cannot yet be
rebuilt from the paper's own data.

### Open questions

Each changes the numbers, and the Magna notes do not settle it.

1. **What the smoothing differences are taken against.** Against node index
   (the default) a weight of 1.35 keeps the published rise between 107 and
   139 km: synthetic data built from Table S3 come back with every node
   within 1.6 standard errors. Against $\log_{10} R$ the same weight
   flattens it: nodes at 63–181 km and 400 km come back 5.8–14.8 standard errors
   off. Was the smoothing over node index?
2. **"Iterative least squares."** Iterated how: reweighting, outlier
   rejection, or Gauss-Newton on a nonlinear term? The built solver iterates
   only for nonlinear terms.
3. **The data selection.** "Stations with Ω from at least five events;
   events with at least three stations spanning a fifth of 4.5–400 km, one
   of them UU.ASU4, UU.ASU5 or UU.NOQ." Is the span a fifth of the distance
   range in km or in $\log_{10}$ km, and were the rules applied once or
   until the counts stopped changing? Not built.
4. **The L-curve pick.** 1.35 is one of the 20 factors in
   `SMOOTHINGPARS.out`. Was it chosen by eye or by maximum curvature?
   `scan_smoothing` gives the curve; no automatic choice is built.
5. **$K$ per event.** With a source-depth medium (#67) $K$ differs between
   events. The inversion takes one `MediumConstants`; a per-event $K$ is a
   data column away. Which did the paper use?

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

## 2D and 3D path terms (planned)

- Path attenuation as a field on a grid of cells; each path term integrates it
  along the source-station ray (straight rays first).
- Parameters grow with the grid, so the matrix is not formed:
  `jax.linearize` gives $A v$ and `jax.linear_transpose` $A^\mathsf{T} v$, and
  conjugate gradients solve the normal equations, with hard constraints by
  projection.
- Smoothing and damping as soft constraints on the grid.
- Checkerboard recovery tests: a known alternating pattern, synthetic data
  through the same rays, and the recovered pattern compared cell by cell.

Snoke's integral method is out of scope for now.
