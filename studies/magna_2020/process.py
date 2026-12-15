"""Process fetched events into spectra and fits, resumably, one event at a time.

    uv run python studies/magna_2020/process.py \
        --study studies/magna_2020_paper.toml \
        --events D:\\magna\\events --out D:\\magna\\results --workers 6

``--events`` is what ``specmod fetch-catalogue`` wrote: one directory per event,
holding its ``manifest.json`` and the event directory itself. For each event,
under the study file pinned with ``specmod.config.using``:

1. read the waveforms and inventory, and drop any channel the inventory
   cannot place;
2. merge each channel, and drop any that still has a gap;
3. set distances, demean, taper and correct the response to ground velocity;
4. rotate to radial and transverse and keep ``[windows] component``;
5. time Pg and Sg from the group velocities, over ``[windows]
   arrival_distance``;
6. cut the signal and noise windows;
7. transform, compare and apply ``[snr]``'s three-band gate;
8. run the two-stage fit.

Each event writes ``spectra/<event>.h5``, ``fits/<event>.parquet`` (both
stages, with a ``stage`` column) and ``status/<event>.json``. Each file is
written under a temporary name and renamed, so a stopped run leaves nothing
half-written. An event is skipped when its status says ``done`` under the
same study-file hash and SpecMod version; a changed study file redoes
everything. A failure is recorded, not raised, and ``--retry-failed`` runs
the failed events again.

Every step that ObsPy owns is named where it happens. The response
correction has no pre-filter, because the paper names none (open question 9
in docs/notes/magna-reproduction.md).
"""

from __future__ import annotations

import os

# Before NumPy loads, in this process and in every worker it spawns: N workers
# should use N cores, not N times the BLAS pool.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import obspy  # noqa: E402
import pandas as pd  # noqa: E402

import specmod  # noqa: E402
import specmod.preprocess as pre  # noqa: E402
from specmod import config  # noqa: E402
from specmod.io import save  # noqa: E402
from specmod.pipeline import spectrum_set_from_streams  # noqa: E402
from specmod.staged import fit_event  # noqa: E402
from specmod.tables import write_table  # noqa: E402

STATUS_DONE = "done"
STATUS_FAILED = "failed"

#: Fewest samples a signal or noise window may have and still be transformed.
#: A window that runs off the record comes back shorter than asked for, and one
#: that misses it entirely comes back empty; neither has a spectrum.
MIN_SAMPLES = 32


def find_events(events: Path) -> list[Path]:
    """Each fetched event's manifest directory, in origin-time order."""
    return sorted(
        path.parent
        for path in events.glob("*/manifest.json")
        if (path.parent / path.parent.name).is_dir()
    )


def _status_path(out: Path, name: str) -> Path:
    return out / "status" / f"{name}.json"


def _read_status(out: Path, name: str) -> dict[str, Any] | None:
    path = _status_path(out, name)
    if not path.is_file():
        return None
    status: dict[str, Any] = json.loads(path.read_text())
    return status


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(data, indent=1, default=str) + "\n")
    temporary.replace(path)


def should_run(out: Path, name: str, study_hash: str, *, retry_failed: bool) -> bool:
    """Whether an event needs processing under this study file and version."""
    status = _read_status(out, name)
    if status is None:
        return True
    same = (
        status.get("config_hash") == study_hash
        and status.get("specmod_version") == specmod.__version__
    )
    if not same:
        return True
    if status.get("status") == STATUS_DONE:
        outputs = [out / "spectra" / f"{name}.h5"]
        if status.get("fitted"):
            outputs.append(out / "fits" / f"{name}.parquet")
        return not all(path.is_file() for path in outputs)
    return retry_failed


def process_event(manifest_dir: Path, study: Path, out: Path) -> dict[str, Any]:
    """Run one event end to end and write its outputs. Returns its status."""
    name = manifest_dir.name
    started = datetime.now(UTC).isoformat()
    with config.using(study) as resolved:
        study_hash = config.config_hash(resolved.config)
        record: dict[str, Any] = {
            "event": name,
            "config_hash": study_hash,
            "specmod_version": specmod.__version__,
            "obspy_version": obspy.__version__,
            "started": started,
        }
        try:
            record.update(_run(manifest_dir, out, name))
            record["status"] = STATUS_DONE
        except Exception as error:  # recorded, and the run goes on
            record["status"] = STATUS_FAILED
            record["error"] = f"{type(error).__name__}: {error}"
            record["traceback"] = traceback.format_exc()
    record["finished"] = datetime.now(UTC).isoformat()
    _write_json(_status_path(out, name), record)
    return record


def _run(manifest_dir: Path, out: Path, name: str) -> dict[str, Any]:
    manifest = json.loads((manifest_dir / "manifest.json").read_text())
    event = manifest["resolved"]
    origin = obspy.UTCDateTime(event["origin"])
    counts: dict[str, Any] = {}

    located, inventory = _load_and_correct(manifest_dir / name, event, origin, counts)
    signal, noise = _cut(located, inventory, origin, counts)

    # 7. Spectra and the gate.
    if not len(signal):
        counts["pairs"] = counts["pairs_passing"] = counts["fitted"] = 0
        return counts
    spectra = spectrum_set_from_streams(signal=signal, noise=noise, event=name)
    counts["pairs"] = len(spectra)
    counts["pairs_passing"] = len(spectra.passing())
    temporary = out / "spectra" / f"{name}.partial.h5"
    save(temporary, spectra)
    temporary.replace(out / "spectra" / f"{name}.h5")

    # 8. The two-stage fit, both stages kept.
    if not counts["pairs_passing"]:
        counts["fitted"] = 0
        return counts
    staged = fit_event(spectra)
    stages = [staged.stage1.table.assign(stage=1)]
    if staged.stage2 is not None:
        stages.append(staged.stage2.table.assign(stage=2))
    fits = pd.concat(stages, ignore_index=True).assign(event=name)
    temporary = out / "fits" / f"{name}.partial.parquet"
    write_table(temporary, fits, meta={"event": name, "origin": event["origin"]})
    temporary.replace(out / "fits" / f"{name}.parquet")
    counts["fitted"] = len(staged.stage1.table)
    counts["event_parameter"] = staged.parameter
    counts["event_value"] = staged.value
    counts["contributing"] = len(staged.contributing)
    return counts


def _load_and_correct(
    directory: Path, event: dict[str, Any], origin: Any, counts: dict[str, Any]
) -> tuple[Any, Any]:
    """Steps 1-3: read, keep what the inventory places, merge, correct."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        inventory = obspy.read_inventory(str(directory / "stations" / "inventory.xml"))
        stream = obspy.read(str(directory / "waveforms" / "*"))
    counts["traces_read"] = len(stream)

    # 1. Only what the inventory can place and correct.
    placed = obspy.Stream()
    for tr in stream:
        try:
            inventory.get_channel_metadata(tr.id, datetime=tr.stats.starttime)
        except Exception:  # ObsPy raises a bare Exception when nothing matches
            continue
        placed.append(tr)
    counts["traces_without_metadata"] = len(stream) - len(placed)

    # 2. A gap inside the record would be read as signal. Merge what touches,
    # and drop what still has a hole (open question 7 in
    # docs/notes/magna-reproduction.md asks what 0.1.1 did).
    placed.merge(method=1)
    whole = obspy.Stream([tr for tr in placed if not hasattr(tr.data, "mask")])
    counts["traces_with_gaps"] = len(placed) - len(whole)

    # 3. Distances, then ObsPy's response correction to ground velocity.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        located = pre.with_distance(
            whole,
            event["latitude"],
            event["longitude"],
            event["depth_km"],
            origin,
            inventory=inventory,
            dtype="mseed",
        )
    located.detrend("demean")
    located.taper(0.05)
    located.remove_response(inventory, output="VEL")
    return located, inventory


def _cut(
    located: Any, inventory: Any, origin: Any, counts: dict[str, Any]
) -> tuple[Any, Any]:
    """Steps 4-6: rotate, time the arrivals, and cut signal and noise."""
    with warnings.catch_warnings(record=True) as left_out:
        warnings.simplefilter("always", UserWarning)
        rotated = pre.to_radial_transverse(located, inventory)
    counts["stations_not_rotated"] = [str(w.message) for w in left_out]
    picked = pre.with_theoretical_picks(rotated, origin)
    signal = pre.s_window(picked)
    noise = pre.get_noise_p(picked, signal)
    pairs = [
        (s, n)
        for s, n in zip(signal, noise, strict=True)
        if s.stats.npts >= MIN_SAMPLES and n.stats.npts >= MIN_SAMPLES
    ]
    counts["windows_too_short"] = len(signal) - len(pairs)
    counts["channels"] = len(pairs)
    return obspy.Stream([s for s, _ in pairs]), obspy.Stream([n for _, n in pairs])


def run(
    study: Path,
    events: Path,
    out: Path,
    *,
    workers: int = 1,
    only: set[str] | None = None,
    retry_failed: bool = False,
) -> list[dict[str, Any]]:
    """Process every event that needs it, and return each one's status."""
    with config.using(study) as resolved:
        study_hash = config.config_hash(resolved.config)
    todo = [
        path
        for path in find_events(events)
        if (only is None or path.name in only)
        and should_run(out, path.name, study_hash, retry_failed=retry_failed)
    ]
    out.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    if workers <= 1:
        results = [process_event(path, study, out) for path in todo]
    else:
        # `spawn` everywhere, as Windows always is, so a run behaves the same on
        # both and nothing is inherited that the worker did not import itself.
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn")
        ) as pool:
            futures = [pool.submit(process_event, path, study, out) for path in todo]
            results = [future.result() for future in as_completed(futures)]
    _write_json(
        out / "run.json",
        {
            "study": str(study),
            "config_hash": study_hash,
            "specmod_version": specmod.__version__,
            "finished": datetime.now(UTC).isoformat(),
            "processed": len(results),
            "done": sum(r["status"] == STATUS_DONE for r in results),
            "failed": sum(r["status"] == STATUS_FAILED for r in results),
        },
    )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--only", nargs="*", default=None, help="Event directory names."
    )
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args(argv)
    results = run(
        args.study,
        args.events,
        args.out,
        workers=args.workers,
        only=set(args.only) if args.only is not None else None,
        retry_failed=args.retry_failed,
    )
    failed = [r for r in results if r["status"] == STATUS_FAILED]
    for record in failed:
        print(f"{record['event']}: {record['error']}")
    print(f"{len(results) - len(failed)} done, {len(failed)} failed -> {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
