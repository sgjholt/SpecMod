"""The Yellowstone ML model, inverted again from its amplitudes.

``studies/ypml_recalibration/reference`` holds the amplitudes and the
published model (see its README). Written as ``specmod.inversion`` terms and
constraints, the same least-squares problem gives the published distance,
event and station terms to within the ten decimal places they were stored to.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("jax", reason="optional extra: specmod[inversion]")
import jax.numpy as jnp

from specmod.inversion import Problem, Term, hard, soft
from specmod.inversion.terms import codes, dtd, interpolated

REFERENCE = (
    Path(__file__).resolve().parents[1] / "studies" / "ypml_recalibration" / "reference"
)
HASHES = {
    "amplitudes.csv": (
        "3532b23e5fcd8d576e579a19f177a3fafa546d90d62b551ce10e5bd9972df30c"
    ),
    "model.json": "64444de8cfbbf323350b5ba89e4607e9bee8c572ebfcc522d8766bcd5c0833d9",
    "YPML-model-MLi-4-Sj-1-DIST-CORR.csv": (
        "32645b8ced88f60acb7abf8a3942cfd401b7b52dd17ad0f44c0e9092c2d31689"
    ),
    "YPML-model-MLi-4-Sj-1-STA-CORR.csv": (
        "40ecd1bc89603f70c0a7c986a0532eb24b78c8c7004ebffafe172758181a2a98"
    ),
}


@pytest.mark.parametrize("name", sorted(HASHES))
def test_the_reference_files_are_unchanged(name: str) -> None:
    digest = hashlib.sha256((REFERENCE / name).read_bytes()).hexdigest()
    assert digest == HASHES[name]


@pytest.fixture(scope="module")
def inverted():  # type: ignore[no-untyped-def]
    table = pd.read_csv(REFERENCE / "amplitudes.csv")
    model = json.loads((REFERENCE / "model.json").read_text())
    nodes = np.asarray(model["nodes_km"], dtype=np.float64)
    event, events = codes(table["Evid"].astype(str), labels=list(model["MLi"]))
    station, stations = codes(
        table["Net"] + "." + table["Sta"], labels=list(model["Sj"])
    )
    known = model["MLi_constraints"]
    fixed = np.array([events.index(label) for label in known])
    values = np.array(list(known.values()), dtype=np.float64)

    problem = Problem(
        parameters={"logA0n": nodes.tolist(), "MLi": events, "Sj": stations},
        terms=[
            Term("distance", interpolated("logA0n", nodes, "r", log=False)),
            Term("magnitude", lambda p, d: p["MLi"][d["event"]]),
            Term("station", lambda p, d: -p["Sj"][d["station"]]),
        ],
        data={"r": table["Rhyp"], "event": event, "station": station},
        observed=np.log10(table["halfAmpH"].to_numpy(dtype=np.float64)),
        constraints=[
            hard("Sj sum", lambda p: jnp.sum(p["Sj"])[None]),
            hard("known ML", lambda p: p["MLi"][fixed] - values),
            soft("smoothing", dtd("logA0n"), 1.0 / model["alpha"]),
        ],
    )
    return model, problem.solve()


def test_every_distance_node_matches(inverted) -> None:  # type: ignore[no-untyped-def]
    model, solution = inverted
    published = pd.read_csv(REFERENCE / "YPML-model-MLi-4-Sj-1-DIST-CORR.csv")
    assert solution.parameters["logA0n"] == pytest.approx(
        published.iloc[:, 1].to_numpy(), abs=1e-9
    )
    assert solution.parameters["logA0n"] == pytest.approx(model["logA0n"], abs=1e-9)


def test_every_station_correction_matches(inverted) -> None:  # type: ignore[no-untyped-def]
    _, solution = inverted
    published = pd.read_csv(REFERENCE / "YPML-model-MLi-4-Sj-1-STA-CORR.csv")
    assert solution.parameters["Sj"] == pytest.approx(
        published["Sj"].to_numpy(), abs=1e-9
    )


def test_every_event_magnitude_matches(inverted) -> None:  # type: ignore[no-untyped-def]
    model, solution = inverted
    assert solution.parameters["MLi"] == pytest.approx(
        list(model["MLi"].values()), abs=1e-9
    )
