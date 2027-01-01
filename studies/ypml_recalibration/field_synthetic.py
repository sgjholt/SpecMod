"""A 2D path-term synthetic on Yellowstone ray paths: four ways to recover a field.

A random field (Matérn 3/2 covariance) on a 4 km grid, in an azimuthal
equidistant projection centred on the data, is integrated along 2,500
straight event-to-station paths drawn from the Yellowstone amplitudes,
with Gaussian noise added. The field is then recovered four ways:

1. on one layout of even Voronoi cells, each cell one value;
2. the same, kriged to the grid;
3. the mean of 15 such layouts, each kriged;
4. on the grid itself, with the covariance as a prior inside the inversion,
   at the true correlation length and at half and twice it.

Each error is the root mean square difference from the field, over the grid
cells at least one path crosses, divided by the field's standard deviation.

    python studies/ypml_recalibration/field_synthetic.py [--cells 100]
        [--length 80] [--noise 0.1] [--damping 0.5] [--paths 2500] [--seed 0]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from specmod.inversion import (
    ConjugateGradients,
    Problem,
    Projection,
    RegularGrid,
    Term,
    VoronoiCells,
    soft,
)
from specmod.inversion.field import (
    Covariance,
    covariance_prior,
    krige,
    path_integral,
    path_lengths,
)

REFERENCE = Path(__file__).resolve().parent / "reference"


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cells", type=int, default=100, help="Voronoi cells")
    parser.add_argument("--length", type=float, default=80.0, help="km")
    parser.add_argument("--noise", type=float, default=0.1, help="of the data's std")
    parser.add_argument(
        "--damping", type=float, default=0.5, help="prior std of a cell"
    )
    parser.add_argument("--paths", type=int, default=2500)
    parser.add_argument("--layouts", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0, help="field, paths and noise")
    return parser.parse_args()


def main() -> None:
    args = _arguments()

    amplitudes = pd.read_csv(REFERENCE / "amplitudes.csv")
    events = pd.read_csv(REFERENCE / "events.csv")
    stations = pd.read_csv(REFERENCE / "stations.csv")
    rows = amplitudes.merge(events, on="Evid").merge(stations, on=["Net", "Sta"])
    rng = np.random.default_rng(args.seed)
    rows = rows.iloc[rng.choice(len(rows), args.paths, replace=False)]

    projection = Projection.centred_on(
        np.r_[rows["EqLon"], rows["SLon"]], np.r_[rows["EqLat"], rows["SLat"]]
    )
    starts = projection.points(rows["EqLon"], rows["EqLat"])
    ends = projection.points(rows["SLon"], rows["SLat"])
    points = np.vstack([starts, ends])
    low, high = points.min(axis=0) - 1.0, points.max(axis=0) + 1.0
    bounds = list(zip(low, high, strict=True))
    fine = RegularGrid.from_bounds(
        bounds, [int((h - lo) / 4.0) + 1 for lo, h in bounds]
    )
    centres = fine.centres
    n_fine = centres.shape[0]

    covariance = Covariance(length=args.length, kind="matern32")
    c = covariance.matrix(centres)
    c[np.diag_indices_from(c)] += 1e-8
    truth = np.linalg.cholesky(c) @ rng.standard_normal(n_fine)
    lengths = path_lengths(fine, starts, ends, n_fine)
    clean = lengths @ truth
    sigma = args.noise * clean.std()
    data = clean + rng.normal(0.0, sigma, clean.size)
    crossed = lengths.sum(axis=0) > 0
    scale = truth[crossed].std()

    def error(estimate: np.ndarray) -> float:
        diff = estimate[crossed] - truth[crossed]
        return float(np.sqrt(np.mean(diff**2)) / scale)

    def on_cells(seed: int) -> tuple[VoronoiCells, np.ndarray, np.ndarray]:
        cells = VoronoiCells.even(bounds, args.cells, seed=seed)
        matrix = path_lengths(cells, starts, ends, args.cells)
        solution = Problem(
            parameters={"q": list(range(args.cells))},
            terms=[Term("path", path_integral("q", matrix))],
            data={"y": data},
            observed=data,
            sigma=sigma,
            constraints=[soft("damping", lambda p: p["q"], args.damping)],
        ).solve(scale_covariance=False)
        return cells, solution.parameters["q"], solution.stderr["q"] ** 2

    cells, values, variances = on_cells(1)
    print(f"{n_fine} grid cells, {int(crossed.sum())} crossed; {args.paths} paths")
    print(f"one layout, cell values: {error(values[cells.assign(centres)]):.3f}")
    kriged, _ = krige(cells.centres, values, centres, covariance, variances=variances)
    print(f"one layout, kriged:      {error(kriged):.3f}")
    several = [on_cells(100 + s) for s in range(args.layouts)]
    mean = np.mean(
        [
            krige(cl.centres, v, centres, covariance, variances=var)[0]
            for cl, v, var in several
        ],
        axis=0,
    )
    print(f"mean of {args.layouts} layouts:     {error(mean):.3f}")
    for factor in (1.0, 0.5, 2.0):
        prior = Covariance(length=args.length * factor, kind="matern32")
        solution = Problem(
            parameters={"q": list(range(n_fine))},
            terms=[Term("path", path_integral("q", lengths))],
            data={"y": data},
            observed=data,
            sigma=sigma,
            constraints=[soft("prior", covariance_prior("q", centres, prior), 1.0)],
        ).solve(algorithm=ConjugateGradients(cg_iterations=2000, max_iterations=2))
        result = error(solution.parameters["q"])
        print(f"covariance prior, length x{factor:g}: {result:.3f}")


if __name__ == "__main__":
    main()
