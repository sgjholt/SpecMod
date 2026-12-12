"""Fetching a whole catalogue: ``acquire.read_catalogue`` and ``fetch_catalogue``.

The Magna run needs each event's hypocentre from the UUSS catalogue the paper
used, not from whatever a data centre serves today, and a 635-event fetch that
an interruption must not restart from the beginning. The fake client from
``test_acquire`` stands in for FDSN, so nothing here touches the network.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

obspy = pytest.importorskip("obspy")

from specmod.acquire import (  # noqa: E402
    CatalogueColumns,
    fetch_catalogue,
    read_catalogue,
    verify,
)
from specmod.cli import main  # noqa: E402
from specmod.datasets import path_name  # noqa: E402
from tests.test_acquire import FakeClient  # noqa: E402

pytestmark = pytest.mark.filterwarnings(
    "ignore:.*carry more than one instrument:UserWarning"
)

ROOT = Path(__file__).resolve().parents[1]
HEADER = (
    "origin_time[UTC],median_mw_direct,dep[km],origin_lon[deg],origin_lat[deg],"
    "catmag,magtype"
)
ROWS = (
    "2020-03-18T13:09:31.530000Z,5.62,11.9,-112.0783333,40.751,5.59,ML",
    "2020-03-18T13:10:59.440000Z,3.78,9.24,-112.1076667,40.7221,,",
    "2020-03-19T11:07:41.000000Z,2.10,10.1,-112.09,40.73,1.9,Md",
)

TEMPLATE = """\
name = "magna_test"
data_centre = "IRIS"

[stations]
network = "GR"
channel = "*"

[window]
before_origin_s = 5.0
after_origin_s = 60.0
"""


def _catalogue(tmp_path: Path, rows: tuple[str, ...] = ROWS, crlf: bool = True) -> Path:
    path = tmp_path / "catalogue.csv"
    newline = "\r\n" if crlf else "\n"
    path.write_bytes(("﻿" + newline.join((HEADER, *rows))).encode("utf-8"))
    return path


def _template(tmp_path: Path, text: str = TEMPLATE) -> Path:
    path = tmp_path / "template.toml"
    path.write_text(text)
    return path


class TestReadCatalogue:
    def test_each_row_is_an_explicit_event(self, tmp_path: Path) -> None:
        events = read_catalogue(_catalogue(tmp_path))
        assert len(events) == 3
        first = events[0]
        assert first.origin == "2020-03-18T13:09:31.530000Z"
        assert (first.latitude, first.longitude, first.depth_km) == (
            40.751,
            -112.0783333,
            11.9,
        )
        assert first.catalogue_magnitude == 5.59
        assert first.catalogue_magnitude_type == "ML"
        assert first.eventid is None  # never resolved against a data centre

    def test_a_blank_magnitude_is_none(self, tmp_path: Path) -> None:
        second = read_catalogue(_catalogue(tmp_path))[1]
        assert second.catalogue_magnitude is None
        assert second.catalogue_magnitude_type is None

    def test_a_byte_order_mark_and_windows_line_endings_are_read(
        self, tmp_path: Path
    ) -> None:
        with_crlf = read_catalogue(_catalogue(tmp_path, crlf=True))
        without = read_catalogue(_catalogue(tmp_path, crlf=False))
        assert with_crlf == without

    def test_other_column_names_can_be_given(self, tmp_path: Path) -> None:
        path = tmp_path / "other.csv"
        path.write_text("time,lat,lon,depth\n2020-03-18T13:09:31Z,40.7,-112.1,10\n")
        columns = CatalogueColumns(
            origin="time",
            latitude="lat",
            longitude="lon",
            depth_km="depth",
            magnitude=None,
            magnitude_type=None,
        )
        (event,) = read_catalogue(path, columns)
        assert event.depth_km == 10.0

    def test_a_missing_column_names_what_the_file_has(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.csv"
        path.write_text("time,lat\n2020-03-18T13:09:31Z,40.7\n")
        with pytest.raises(ValueError, match=r"no column .*origin_time\[UTC\]"):
            read_catalogue(path)

    def test_a_repeated_origin_is_refused(self, tmp_path: Path) -> None:
        path = _catalogue(tmp_path, (ROWS[0], ROWS[0]))
        with pytest.raises(ValueError, match=r":3: origin .* appears twice"):
            read_catalogue(path)

    def test_the_magna_reference_catalogue_reads_if_present(self) -> None:
        reference = (
            ROOT / "studies" / "magna_2020" / "reference" / "CombinedCatalogFinal.csv"
        )
        if not reference.is_file():
            pytest.skip("the Magna reference files are not on this branch")
        events = read_catalogue(reference)
        assert len(events) == 635
        assert events[0].depth_km == 11.9


class TestFetchCatalogue:
    def test_every_event_gets_its_own_directory_and_manifest(
        self, tmp_path: Path
    ) -> None:
        out = tmp_path / "events"
        results = fetch_catalogue(
            _template(tmp_path), _catalogue(tmp_path), out, client=FakeClient()
        )
        assert [r.status for r in results] == ["fetched"] * 3
        for spec_row in ROWS:
            origin = spec_row.split(",")[0]
            target = out / path_name(origin)
            manifest = json.loads((target / "manifest.json").read_text())
            assert manifest["resolved"]["origin"] == origin
            assert verify(target) == []

    def test_the_hypocentre_is_the_catalogue_s(self, tmp_path: Path) -> None:
        out = tmp_path / "events"
        client = FakeClient()
        fetch_catalogue(_template(tmp_path), _catalogue(tmp_path), out, client=client)
        assert "get_events" not in client.calls  # no data centre was asked
        first = out / path_name(ROWS[0].split(",")[0])
        resolved = json.loads((first / "manifest.json").read_text())["resolved"]
        assert (resolved["latitude"], resolved["longitude"], resolved["depth_km"]) == (
            40.751,
            -112.0783333,
            11.9,
        )

    def test_each_manifest_records_the_whole_recipe(self, tmp_path: Path) -> None:
        out = tmp_path / "events"
        fetch_catalogue(
            _template(tmp_path), _catalogue(tmp_path), out, client=FakeClient()
        )
        first = out / path_name(ROWS[0].split(",")[0])
        recipe = json.loads((first / "manifest.json").read_text())["config"]
        assert recipe.startswith(TEMPLATE)
        assert "[event] from the catalogue catalogue.csv" in recipe
        assert 'origin = "2020-03-18T13:09:31.530000Z"' in recipe

    def test_a_second_run_skips_what_is_already_there(self, tmp_path: Path) -> None:
        out = tmp_path / "events"
        args = (_template(tmp_path), _catalogue(tmp_path), out)
        fetch_catalogue(*args, client=FakeClient())
        client = FakeClient()
        results = fetch_catalogue(*args, client=client)
        assert [r.status for r in results] == ["skipped"] * 3
        assert client.calls == {}

    def test_a_changed_event_is_fetched_again(self, tmp_path: Path) -> None:
        out = tmp_path / "events"
        args = (_template(tmp_path), _catalogue(tmp_path), out)
        fetch_catalogue(*args, client=FakeClient())
        first = out / path_name(ROWS[0].split(",")[0])
        waveform = next((first / first.name / "waveforms").iterdir())
        waveform.write_bytes(b"truncated")
        results = fetch_catalogue(*args, client=FakeClient())
        assert [r.status for r in results] == ["fetched", "skipped", "skipped"]
        assert verify(first) == []

    def test_a_failure_is_recorded_and_the_run_goes_on(self, tmp_path: Path) -> None:
        class FlakyClient(FakeClient):
            def get_waveforms_bulk(self, bulk):  # type: ignore[no-untyped-def]
                if not hasattr(self, "_failed"):
                    self._failed = True
                    raise ConnectionError("service unavailable")
                return super().get_waveforms_bulk(bulk)

        out = tmp_path / "events"
        args = (_template(tmp_path), _catalogue(tmp_path), out)
        results = fetch_catalogue(*args, client=FlakyClient())
        assert [r.status for r in results] == ["failed", "fetched", "fetched"]
        assert results[0].detail == "ConnectionError: service unavailable"
        # The failed one is simply fetched next time.
        retried = fetch_catalogue(*args, client=FakeClient())
        assert [r.status for r in retried] == ["fetched", "skipped", "skipped"]

    def test_the_report_is_kept_beside_the_events(self, tmp_path: Path) -> None:
        out = tmp_path / "events"
        fetch_catalogue(
            _template(tmp_path), _catalogue(tmp_path), out, client=FakeClient()
        )
        report = json.loads((out / "catalogue_fetch.json").read_text())
        assert report["counts"] == {"fetched": 3, "skipped": 0, "failed": 0}
        assert [e["status"] for e in report["events"]] == ["fetched"] * 3
        assert not (out / "catalogue_fetch.json.tmp").exists()

    def test_limit_makes_a_pilot(self, tmp_path: Path) -> None:
        results = fetch_catalogue(
            _template(tmp_path),
            _catalogue(tmp_path),
            tmp_path / "events",
            client=FakeClient(),
            limit=1,
        )
        assert len(results) == 1

    def test_a_template_with_an_event_is_refused(self, tmp_path: Path) -> None:
        template = _template(tmp_path, TEMPLATE + '\n[event]\neventid = "x"\n')
        with pytest.raises(ValueError, match=r"must not have an \[event\] table"):
            fetch_catalogue(template, _catalogue(tmp_path), tmp_path / "events")

    def test_the_template_names_the_columns(self, tmp_path: Path) -> None:
        path = tmp_path / "other.csv"
        path.write_text("time,lat,lon,depth\n2020-03-18T13:09:31Z,40.7,-112.1,10\n")
        template = _template(
            tmp_path,
            TEMPLATE
            + '\n[catalogue]\norigin = "time"\nlatitude = "lat"\n'
            + 'longitude = "lon"\ndepth_km = "depth"\nmagnitude = ""\n'
            + 'magnitude_type = ""\n',
        )
        (result,) = fetch_catalogue(
            template, path, tmp_path / "events", client=FakeClient()
        )
        assert result.status == "fetched"


class TestTheShippedTemplate:
    def test_it_fetches_horizontals_only(self) -> None:
        import tomllib  # noqa: PLC0415

        data = tomllib.loads(
            (ROOT / "datasets" / "magna_2020_catalogue.toml").read_text()
        )
        channels = data["stations"]["channel"].split(",")
        assert channels
        assert all(code[-1] in "NE12" for code in channels)
        assert "event" not in data
        assert CatalogueColumns(**data["catalogue"]) == CatalogueColumns()


class TestTheCommand:
    def test_it_reports_counts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from specmod import acquire  # noqa: PLC0415

        monkeypatch.setattr(acquire, "_default_client", lambda centre: FakeClient())
        result = CliRunner().invoke(
            main,
            [
                "fetch-catalogue",
                str(_template(tmp_path)),
                str(_catalogue(tmp_path)),
                "-o",
                str(tmp_path / "events"),
                "--limit",
                "2",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "2 fetched, 0 already there, 0 failed" in result.output
