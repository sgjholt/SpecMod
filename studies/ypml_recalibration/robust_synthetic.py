"""Least squares against Huber on the Yellowstone layout, with and without bad
amplitudes.

Synthetic ``log10 A`` is computed from the published model (distance
correction, ML and station corrections) at the 7,728 Yellowstone observations,
plus Gaussian noise. Then a fraction of the amplitudes are made bad: each is
offset by 0.5 to 1.5 in ``log10 A``, either sign. Each data set is inverted as
the published model was (four ML and four station corrections fixed, station
corrections summing to zero, ``alpha DᵀD`` smoothing), once by least squares
and once with the Huber misfit. The error is the root mean square difference
from the true distance correction over the 39 nodes.

    python studies/ypml_recalibration/robust_synthetic.py [--noise 0.2]
        [--bad 0.05] [--events 0]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd

from specmod.inversion import Problem, Term, hard, soft
from specmod.inversion.terms import codes, dtd, interpolated

REFERENCE = Path(__file__).resolve().parent / "reference"


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--noise", type=float, default=0.2, help="log10 units")
    parser.add_argument("--bad", type=float, default=0.05, help="fraction of rows")
    parser.add_argument("--events", type=int, default=0, help="subset; 0 keeps all")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def problem(table: pd.DataFrame, observed: np.ndarray, model: dict) -> Problem:
    nodes = np.asarray(model["nodes_km"], dtype=np.float64)
    events = [e for e in model["MLi"] if e in set(table["Evid"].astype(str))]
    event, events = codes(table["Evid"].astype(str), labels=events)
    station, stations = codes(
        table["Net"] + "." + table["Sta"], labels=list(model["Sj"])
    )
    known = {e: v for e, v in model["MLi_constraints"].items() if e in events}
    fixed = np.array([events.index(e) for e in known])
    values = np.array(list(known.values()), dtype=np.float64)
    known_sj = {k: v for k, v in model["Sj_constraints"].items() if k != "SUM"}
    fixed_sj = np.array([stations.index(s) for s in known_sj])
    values_sj = np.array(list(known_sj.values()), dtype=np.float64)
    return Problem(
        parameters={"logA0n": nodes.tolist(), "MLi": events, "Sj": stations},
        terms=[
            Term("distance", interpolated("logA0n", nodes, "r", log=False)),
            Term("magnitude", lambda p, d: p["MLi"][d["event"]]),
            Term("station", lambda p, d: -p["Sj"][d["station"]]),
        ],
        data={"r": table["Rhyp"], "event": event, "station": station},
        observed=observed,
        constraints=[
            hard("Sj sum", lambda p: jnp.sum(p["Sj"])[None]),
            hard("known ML", lambda p: p["MLi"][fixed] - values),
            hard("known Sj", lambda p: p["Sj"][fixed_sj] - values_sj),
            soft("smoothing", dtd("logA0n"), 1.0 / model["alpha"]),
        ],
    )


def main() -> None:
    args = _arguments()
    model = json.loads((REFERENCE / "model.json").read_text())
    table = pd.read_csv(REFERENCE / "amplitudes.csv")
    rng = np.random.default_rng(args.seed)
    if args.events:
        keep = set(model["MLi_constraints"]) | set(
            rng.choice(table["Evid"].astype(str).unique(), args.events, replace=False)
        )
        table = table[table["Evid"].astype(str).isin(keep)].reset_index(drop=True)

    nodes = np.asarray(model["nodes_km"], dtype=np.float64)
    true_g = np.asarray(model["logA0n"], dtype=np.float64)
    ml = table["Evid"].astype(str).map(model["MLi"]).to_numpy(dtype=np.float64)
    sj = (table["Net"] + "." + table["Sta"]).map(model["Sj"]).to_numpy(dtype=np.float64)
    clean = np.interp(table["Rhyp"], nodes, true_g) + ml - sj
    noisy = clean + rng.normal(0.0, args.noise, len(table))
    bad = rng.random(len(table)) < args.bad
    offset = rng.choice([-1.0, 1.0], len(table)) * rng.uniform(0.5, 1.5, len(table))
    corrupted = np.where(bad, noisy + offset, noisy)

    print(f"{len(table)} observations, noise {args.noise}, {int(bad.sum())} bad")
    for label, observed in (("clean", noisy), (f"{args.bad:.0%} bad", corrupted)):
        for misfit in ("least_squares", "huber"):
            solution = problem(table, observed, model).solve(misfit)
            error = np.sqrt(np.mean((solution.parameters["logA0n"] - true_g) ** 2))
            print(f"{label:>8}, {misfit:>13}: distance-correction error {error:.3f}")


if __name__ == "__main__":
    main()
