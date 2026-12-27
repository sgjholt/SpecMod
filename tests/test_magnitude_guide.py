"""Every ``python`` block in ``docs/magnitudes.md`` runs on the current code.

The blocks run in order, in one namespace, from a temporary working directory.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "magnitudes.md"
BLOCK = re.compile(r"^```python\n(.*?)^```$", re.DOTALL | re.MULTILINE)


def _blocks() -> list[str]:
    return BLOCK.findall(PAGE.read_text(encoding="utf-8"))


def test_the_page_has_code() -> None:
    assert len(_blocks()) >= 10


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_every_block_runs_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from specmod.datasets import PNR_2019  # noqa: PLC0415

    if not PNR_2019.directory(ROOT).is_present():
        pytest.skip("tutorial waveforms not present")
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {"__name__": "magnitudes_guide"}
    for number, source in enumerate(_blocks(), start=1):
        code = compile(source, f"{PAGE.name}, block {number}", "exec")
        exec(code, namespace)
    assert (tmp_path / "pnr_fits.csv").is_file()
    assert (tmp_path / "pnr_station_mw.csv").is_file()
