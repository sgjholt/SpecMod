"""The Yellowstone ML model, inverted again from its amplitudes.

The published model (``studies/ypml_recalibration/reference``, see its
README) is

    log10 A_ij = logA0n(R_ij) + ML_i - S_j,

logA0n linear in hypocentral distance between 39 nodes, smoothed by rows
alpha*DᵀD*logA0n (alpha = 21.886), with four ML fixed to moment-tensor Mw and
ΣS_j = 0. Written as specmod.inversion terms and constraints, the same
problem must give the published values to the ten decimal places they were
stored to: a regression test on real data with a known answer.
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
from specmod.inversion.cells import RegularGrid, limit_per_cell
from specmod.inversion.terms import codes, dtd, interpolated

REFERENCE = (
    Path(__file__).resolve().parents[1] / "studies" / "ypml_recalibration" / "reference"
)
HASHES = {
    "stations.csv": (
        "04ab44b4e018f13b739923479b1cae332da27fd8faa242c0d5107a56d694be52"
    ),
    "events.csv": ("2e588b9c3a025065d6cc3c05c17ecb764da4a8b5fe6be7e6c789bd52bab7a21c"),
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
    """The reference files hash as recorded, so a change to them cannot hide a
    change in the result.
    """
    digest = hashlib.sha256((REFERENCE / name).read_bytes()).hexdigest()
    assert digest == HASHES[name]


@pytest.fixture(scope="module")
def inverted():  # type: ignore[no-untyped-def]
    """The published problem, solved once for the tests below."""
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
    """All 39 values of logA0n match DIST-CORR.csv and model.json within 1e-9; the
    stored values are rounded at 1e-10.
    """
    model, solution = inverted
    published = pd.read_csv(REFERENCE / "YPML-model-MLi-4-Sj-1-DIST-CORR.csv")
    assert solution.parameters["logA0n"] == pytest.approx(
        published.iloc[:, 1].to_numpy(), abs=1e-9
    )
    assert solution.parameters["logA0n"] == pytest.approx(model["logA0n"], abs=1e-9)


def test_every_station_correction_matches(inverted) -> None:  # type: ignore[no-untyped-def]
    """All 20 S_j match STA-CORR.csv within 1e-9."""
    _, solution = inverted
    published = pd.read_csv(REFERENCE / "YPML-model-MLi-4-Sj-1-STA-CORR.csv")
    assert solution.parameters["Sj"] == pytest.approx(
        published["Sj"].to_numpy(), abs=1e-9
    )


def test_every_event_magnitude_matches(inverted) -> None:  # type: ignore[no-untyped-def]
    """All 1,383 ML match model.json within 1e-9."""
    model, solution = inverted
    assert solution.parameters["MLi"] == pytest.approx(
        list(model["MLi"].values()), abs=1e-9
    )


#: The events with moment tensors in the source's ``catalogs/events/MTCAT.csv``,
#: added to the selection whatever their cell.
MOMENT_TENSOR_EVENTS = (
    50212935, 50277270, 50315205, 50357770, 50396715, 50398395,
    50443920, 50443120, 60026297, 60071202, 60203137, 60217692,
)  # fmt: skip


def test_the_event_selection_is_repeated_exactly() -> None:
    """The events the model used are the 10 with the most amplitudes in each cell
    of a 34 x 34 x 5 grid (longitude, latitude, depth), plus the moment-tensor
    events. limit_per_cell on events.csv must select exactly the 1,383 events in
    amplitudes.csv.
    """
    events = pd.read_csv(REFERENCE / "events.csv")
    grid = RegularGrid.from_bounds(
        [(-113.5, -109.0), (43.7, 45.7), (0.0, 25.0)], [35, 35, 6]
    )
    selection = limit_per_cell(
        events,
        grid,
        10,
        event_column="Evid",
        coordinates=("EqLon", "EqLat", "EqDep"),
        rank="Namps",
        keep=MOMENT_TENSOR_EVENTS,
        outside="keep",
    )
    inverted = set(pd.read_csv(REFERENCE / "amplitudes.csv")["Evid"])
    assert set(selection.table["Evid"]) == inverted
    assert len(inverted) == 1383
