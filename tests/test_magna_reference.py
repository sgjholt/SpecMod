"""The Magna paper's published values, as committed in ``studies/magna_2020/reference``.

These are the targets the reproduction is compared against, copied from the
paper's working folder. A reference that drifted, through an editor or a
pre-commit hook normalising line endings, would move the target and not the
result. So every file is pinned by hash, and the facts the plan relies on are
asserted from the files rather than restated from the manuscript.
"""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path

import pytest

REFERENCE = Path(__file__).resolve().parents[1] / "studies" / "magna_2020" / "reference"

SHA256 = {
    "CombinedCatalogFinal.csv": (
        "4a3c2026c7cb379d131db4072bc3b2c9ba26cef6f7a335b5e9243b0aeb0d7f7d"
    ),
    "DistanceCorrection.csv": (
        "e5f966a07e59050a9f02359a3f425fdb6268a6528bc7ae9cc35bfee68d31762f"
    ),
    "StationCorrections.csv": (
        "6b8a8d5077c1bb5eb27cc7fc1580c018939cd36438562a251a97cabb9c7cbbdc"
    ),
    "Metadata/DISTCORS.out": (
        "dcaf871a1bf8346c063b847ca391e5794f27a310bc252eb71e13e1461054e92c"
    ),
    "Metadata/EVCODES.out": (
        "42bddab71888623d33e9aab9ce27c8c51d74d7545c02de3b2b8cf76e7249b077"
    ),
    "Metadata/NODECODES.out": (
        "0e4008db43e1b70c6f10c18f9d2b2b365e5003210431b5020cc8ca30279355b9"
    ),
    "Metadata/SMOOTHINGPARS.out": (
        "78d10fce70d456759f80ad788aeb24ce3df8e9189f91abb59765ecc48a8da1ae"
    ),
    "Metadata/STACODES.out": (
        "daeed11def817d2a6481f1e621390fa3e6ca4384a4893a9bc5d6038a96703165"
    ),
    "Metadata/STACORS.out": (
        "4365531eff1aa605903984aa7675092bb0da314c85a25131512acca420cfd661"
    ),
}


def _rows(name: str) -> list[dict[str, str]]:
    # `utf-8-sig` because StationCorrections.csv carries a byte-order mark.
    text = (REFERENCE / name).read_text(encoding="utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def _columns(name: str) -> list[list[str]]:
    return [line.split() for line in (REFERENCE / name).read_text().splitlines()]


@pytest.mark.parametrize("name", sorted(SHA256))
def test_each_file_is_byte_identical_to_the_one_published(name: str) -> None:
    digest = hashlib.sha256((REFERENCE / name).read_bytes()).hexdigest()
    assert digest == SHA256[name], (
        f"{name} has changed. These are published values: restore the file "
        f"rather than updating the hash."
    )


def test_every_file_here_is_pinned() -> None:
    present = {
        str(path.relative_to(REFERENCE)).replace("\\", "/")
        for path in REFERENCE.rglob("*")
        if path.is_file() and path.name != "README.md"
    }
    assert present == set(SHA256)


class TestTheCatalogue:
    def test_it_holds_the_635_events_the_paper_reports(self) -> None:
        assert len(_rows("CombinedCatalogFinal.csv")) == 635

    def test_its_station_counts_are_the_11226_omega(self) -> None:
        """One Ω per event and contributing station: the database's size."""
        rows = _rows("CombinedCatalogFinal.csv")
        assert sum(int(r["count_mw_direct"]) for r in rows) == 11226

    def test_the_mainshock_is_the_first_row(self) -> None:
        mainshock = _rows("CombinedCatalogFinal.csv")[0]
        assert mainshock["origin_time[UTC]"] == "2020-03-18T13:09:31.530000Z"
        assert float(mainshock["median_mw_direct"]) == pytest.approx(5.6239, abs=1e-4)
        assert int(mainshock["count_mw_direct"]) == 56
        assert float(mainshock["dep[km]"]) == 11.9

    def test_some_events_have_fewer_than_three_stations(self) -> None:
        """The catalogue does not apply the inversion's three-station rule."""
        counts = [int(r["count_mw_direct"]) for r in _rows("CombinedCatalogFinal.csv")]
        assert sum(c < 3 for c in counts) == 11
        assert min(counts) == 1

    def test_both_coda_calibrations_cover_280_events(self) -> None:
        rows = _rows("CombinedCatalogFinal.csv")
        for column in ("UC_mw_coda", "MC_mw_coda"):
            assert sum(bool(r[column].strip()) for r in rows) == 280


class TestTheCorrections:
    def test_g_of_r_has_18_nodes_from_1_to_400_km(self) -> None:
        nodes = [float(r["Rn[km]"]) for r in _rows("DistanceCorrection.csv")]
        assert len(nodes) == 18
        assert (nodes[0], nodes[-1]) == (1.0, 400.0)
        assert nodes == sorted(nodes)

    def test_the_supplement_table_is_the_inversion_output(self) -> None:
        table = [
            (float(r["G(Rn)"]), float(r["StdErr"]))
            for r in _rows("DistanceCorrection.csv")
        ]
        output = [(float(g), float(e)) for _, g, e in _columns("Metadata/DISTCORS.out")]
        assert table == output

    def test_88_station_corrections_57_broadband_31_strong_motion(self) -> None:
        rows = _rows("StationCorrections.csv")
        assert len(rows) == 88
        types = [r["Instrument Type"] for r in rows]
        assert (types.count("BB"), types.count("SM")) == (57, 31)

    def test_station_corrections_match_the_inversion_output(self) -> None:
        table = {r["Station"]: float(r["Sj"]) for r in _rows("StationCorrections.csv")}
        output = {s: float(v) for s, v, _ in _columns("Metadata/STACORS.out")}
        assert table == output
        codes = [code for _, code in _columns("Metadata/STACODES.out")]
        assert sorted(codes) == sorted(table)

    def test_station_corrections_sum_to_zero(self) -> None:
        """The inversion's constraint, to the rounding of three decimals."""
        total = sum(float(r["Sj"]) for r in _rows("StationCorrections.csv"))
        assert total == pytest.approx(0.0, abs=88 * 0.0005)

    def test_coy_and_ut01_share_a_row(self) -> None:
        stations = [r["Station"] for r in _rows("StationCorrections.csv")]
        assert "COY/UT01" in stations


class TestTheInversionOutputs:
    def test_it_used_551_events_all_in_the_catalogue(self) -> None:
        """The manuscript says 541; the output lists 551."""
        events = [origin for _, origin in _columns("Metadata/EVCODES.out")]
        catalogue = {r["origin_time[UTC]"] for r in _rows("CombinedCatalogFinal.csv")}
        assert len(events) == 551
        assert set(events) <= catalogue

    def test_20_smoothing_factors_from_0_01_to_5(self) -> None:
        factors = [float(v) for (v,) in _columns("Metadata/SMOOTHINGPARS.out")]
        assert len(factors) == 20
        assert (factors[0], factors[-1]) == (0.01, 5.0)

    def test_the_node_distances_match_the_table(self) -> None:
        nodes = [float(d) for _, d in _columns("Metadata/NODECODES.out")]
        table = [float(r["Rn[km]"]) for r in _rows("DistanceCorrection.csv")]
        assert nodes == pytest.approx(table, abs=0.06)
