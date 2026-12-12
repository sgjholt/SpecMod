"""The Magna batch runner, ``studies/magna_2020/process.py``, on the shipped event.

A 635-event run has to survive being stopped, a study file being changed, and
an event that cannot be processed. Each test lays out fetched events the way
``specmod fetch-catalogue`` writes them, using the PNR event in the
repository, and checks what the runner does with them.

The PNR records are 7 s long, too short for the paper's 20 s windows and its
noise window ending before Pg, so a test study file shortens both. The Magna
study file itself is used only where the outcome does not depend on the
windows fitting.
"""

from __future__ import annotations

import importlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

obspy = pytest.importorskip("obspy")
pytest.importorskip("h5py")
pytest.importorskip("pyarrow")

import pandas as pd  # noqa: E402

from specmod.datasets import PNR_2019, path_name  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "studies" / "magna_2020" / "process.py"


def _load() -> Any:
    # By name from a directory on sys.path, not from a file location: spawned
    # workers unpickle `process_event` by module name, and they inherit the
    # parent's sys.path but not modules it loaded by path.
    if str(SCRIPT.parent) not in sys.path:
        sys.path.insert(0, str(SCRIPT.parent))
    return importlib.import_module("process")


process = _load()


@pytest.fixture
def study(tmp_path: Path) -> Path:
    """The shipped defaults, with windows short enough for 7 s records."""
    path = tmp_path / "study.toml"
    path.write_text(
        '[windows]\ns_length = 2.0\nnoise_shift = 0.0\n[transform]\nestimator = "fft"\n'
    )
    return path


def _lay_out(events: Path, name: str | None = None) -> Path:
    """One fetched event, as fetch-catalogue lays it out."""
    source = PNR_2019.directory(ROOT)
    name = name or path_name(PNR_2019.origin)
    target = events / name
    shutil.copytree(source.waveforms.parent, target / name)
    manifest = {
        "resolved": {
            "origin": PNR_2019.origin,
            "latitude": PNR_2019.latitude,
            "longitude": PNR_2019.longitude,
            "depth_km": PNR_2019.depth_km,
        }
    }
    (target / "manifest.json").write_text(json.dumps(manifest))
    return target


@pytest.fixture
def events(tmp_path: Path) -> Path:
    root = tmp_path / "events"
    _lay_out(root)
    return root


def _status(out: Path, name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((out / "status" / f"{name}.json").read_text())
    return data


NAME = path_name(PNR_2019.origin)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


class TestOneEvent:
    def test_it_writes_spectra_fits_and_a_status(
        self, study: Path, events: Path, tmp_path: Path
    ) -> None:
        out = tmp_path / "results"
        (result,) = process.run(study, events, out)
        assert result["status"] == "done", result.get("error")
        assert (out / "spectra" / f"{NAME}.h5").is_file()
        fits = pd.read_parquet(out / "fits" / f"{NAME}.parquet")
        assert set(fits["stage"]) == {1, 2}
        assert set(fits["event"]) == {NAME}
        assert all(i.endswith("T") for i in fits["id"])  # the transverse only
        status = _status(out, NAME)
        assert status["traces_without_metadata"] == 3  # PNR's HH1/HH2/HH3
        assert status["fitted"] == status["pairs_passing"] > 0
        assert status["stations_not_rotated"] == []
        assert not list(out.rglob("*.partial*"))

    def test_a_window_too_short_is_dropped_and_counted(
        self, study: Path, events: Path, tmp_path: Path
    ) -> None:
        out = tmp_path / "results"
        process.run(study, events, out)
        status = _status(out, NAME)
        assert status["windows_too_short"] + status["channels"] == 14

    def test_the_run_record_says_what_happened(
        self, study: Path, events: Path, tmp_path: Path
    ) -> None:
        out = tmp_path / "results"
        process.run(study, events, out)
        run = json.loads((out / "run.json").read_text())
        assert (run["processed"], run["done"], run["failed"]) == (1, 1, 0)


class TestResuming:
    def test_a_second_run_does_nothing(
        self, study: Path, events: Path, tmp_path: Path
    ) -> None:
        out = tmp_path / "results"
        process.run(study, events, out)
        assert process.run(study, events, out) == []

    def test_a_changed_study_file_redoes_the_event(
        self, study: Path, events: Path, tmp_path: Path
    ) -> None:
        out = tmp_path / "results"
        process.run(study, events, out)
        study.write_text(study.read_text().replace("s_length = 2.0", "s_length = 1.5"))
        before = _status(out, NAME)["config_hash"]
        (again,) = process.run(study, events, out)
        assert again["status"] == "done"
        assert again["config_hash"] != before

    def test_a_missing_output_redoes_the_event(
        self, study: Path, events: Path, tmp_path: Path
    ) -> None:
        out = tmp_path / "results"
        process.run(study, events, out)
        (out / "fits" / f"{NAME}.parquet").unlink()
        (again,) = process.run(study, events, out)
        assert again["status"] == "done"
        assert (out / "fits" / f"{NAME}.parquet").is_file()

    def test_only_chooses_events(self, study: Path, tmp_path: Path) -> None:
        root = tmp_path / "events"
        _lay_out(root, "a")
        _lay_out(root, "b")
        results = process.run(study, root, tmp_path / "results", only={"b"})
        assert [r["event"] for r in results] == ["b"]


class TestFailures:
    def test_a_failure_is_recorded_and_the_run_goes_on(
        self, study: Path, tmp_path: Path
    ) -> None:
        root = tmp_path / "events"
        _lay_out(root, "good")
        broken = _lay_out(root, "broken")
        shutil.rmtree(broken / "broken" / "waveforms")
        (broken / "broken" / "waveforms").mkdir()
        out = tmp_path / "results"
        results = {r["event"]: r for r in process.run(study, root, out)}
        assert results["good"]["status"] == "done"
        assert results["broken"]["status"] == "failed"
        assert results["broken"]["error"]
        assert "Traceback" in _status(out, "broken")["traceback"]

    def test_a_failed_event_waits_for_retry_failed(
        self, study: Path, tmp_path: Path
    ) -> None:
        root = tmp_path / "events"
        broken = _lay_out(root, "broken")
        waveforms = broken / "broken" / "waveforms"
        kept = tmp_path / "kept"
        shutil.move(waveforms, kept)
        waveforms.mkdir()
        out = tmp_path / "results"
        process.run(study, root, out)
        assert process.run(study, root, out) == []  # not retried by default
        shutil.rmtree(waveforms)
        shutil.move(kept, waveforms)
        (retried,) = process.run(study, root, out, retry_failed=True)
        assert retried["status"] == "done"

    def test_the_command_exits_1_when_an_event_failed(
        self, study: Path, tmp_path: Path
    ) -> None:
        root = tmp_path / "events"
        broken = _lay_out(root, "broken")
        shutil.rmtree(broken / "broken" / "waveforms")
        (broken / "broken" / "waveforms").mkdir()
        code = process.main(
            ["--study", str(study), "--events", str(root), "--out", str(tmp_path / "r")]
        )
        assert code == 1


def test_workers_run_in_spawned_processes(study: Path, tmp_path: Path) -> None:
    root = tmp_path / "events"
    _lay_out(root, "a")
    _lay_out(root, "b")
    results = process.run(study, root, tmp_path / "results", workers=2)
    assert sorted(r["event"] for r in results) == ["a", "b"]
    assert all(r["status"] == "done" for r in results)


def test_the_magna_study_runs_with_its_own_windows(
    events: Path, tmp_path: Path
) -> None:
    """The paper's settings on 7 s records: most windows fall outside them."""
    out = tmp_path / "results"
    (result,) = process.run(ROOT / "studies" / "magna_2020_paper.toml", events, out)
    assert result["status"] == "done", result.get("error")
    assert result["windows_too_short"] > 0
