"""Every ``python`` block in ``docs/inversion.md`` runs on the current code.

The blocks run in order, in one namespace, from a temporary working directory.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("jax", reason="optional extra: specmod[inversion]")

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "inversion.md"
BLOCK = re.compile(r"^```python\n(.*?)^```$", re.DOTALL | re.MULTILINE)


def _blocks() -> list[str]:
    return BLOCK.findall(PAGE.read_text(encoding="utf-8"))


def test_the_page_has_code() -> None:
    assert len(_blocks()) >= 6


def test_every_block_runs_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {"__name__": "inversion_guide"}
    for number, source in enumerate(_blocks(), start=1):
        code = compile(source, f"{PAGE.name}, block {number}", "exec")
        exec(code, namespace)
