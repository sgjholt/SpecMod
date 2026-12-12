"""Every configuration key is read by code, or declared as read by nothing.

A key that the schema accepts and no code reads is a setting that looks
applied and is not. ``[snr] assert_bandwidths`` was one: the Magna study file
set it, ``specmod config show`` displayed it, and the run it described applied
no such gate. :data:`specmod.config.sections.UNREAD` is the list of such keys,
and ``load_config`` refuses a layer that changes one.

The list is only useful if it is true, so this reads the package's source and
checks it both ways: a key in ``UNREAD`` that some code reads is stale, and a
key that no code reads and is not in ``UNREAD`` is the next silent setting.
"""

from __future__ import annotations

import ast
import inspect
from dataclasses import fields
from pathlib import Path

import pytest

from specmod import config
from specmod.config import load_config
from specmod.config.sections import UNREAD, Config, unread_reason
from specmod.config.serialize import to_toml

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "specmod"
ROOT = PACKAGE.parents[1]
SECTIONS = {f.name: f.default_factory() for f in fields(Config)}  # type: ignore[misc]


def _section_of(node: ast.AST) -> str | None:
    """``"snr"`` for ``config.snr``, ``load_config().config.snr`` and the like."""
    if not (isinstance(node, ast.Attribute) and node.attr in SECTIONS):
        return None
    owner = node.value
    if isinstance(owner, ast.Attribute) and owner.attr == "config":
        return node.attr
    if isinstance(owner, ast.Name) and owner.id == "config":
        return node.attr
    return None


def _reads_in_source() -> dict[str, set[str]]:
    """``section -> {key}`` for every key some module outside ``config`` reads.

    Follows one level of aliasing inside a function — ``fitting =
    load_config().config.fitting`` then ``fitting.method`` — which is how the
    package reads its settings.
    """
    reads: dict[str, set[str]] = {name: set() for name in SECTIONS}
    for path in PACKAGE.rglob("*.py"):
        if path.parent.name == "config":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        scopes = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        for scope in [tree, *scopes]:
            aliases: dict[str, str] = {}
            for node in ast.walk(scope):
                if isinstance(node, ast.Assign) and len(node.targets) == 1:
                    target = node.targets[0]
                    section = _section_of(node.value)
                    if isinstance(target, ast.Name) and section:
                        aliases[target.id] = section
            for node in ast.walk(scope):
                if not isinstance(node, ast.Attribute):
                    continue
                section = _section_of(node.value)
                if section is None and isinstance(node.value, ast.Name):
                    section = aliases.get(node.value.id)
                if section is not None:
                    reads[section].add(node.attr)
    return reads


def _estimator_parameters() -> set[str]:
    """``[transform]`` is forwarded whole: a key is read if an estimator takes it.

    ``pipeline.estimate_spectrum`` passes each estimator the keys its
    constructor accepts, so that, not an attribute read, is what consuming a
    transform setting means.
    """
    from specmod.transforms import ESTIMATORS  # noqa: PLC0415

    accepted: set[str] = set()
    for cls in ESTIMATORS.values():
        accepted |= set(inspect.signature(cls).parameters)
    return accepted


def _consumed() -> set[str]:
    reads = _reads_in_source()
    reads["transform"] |= _estimator_parameters()
    return {
        f"{section}.{f.name}"
        for section, default in SECTIONS.items()
        for f in fields(default)
        if f.name in reads[section]
    }


def _every_key() -> list[str]:
    return [
        f"{section}.{f.name}"
        for section, default in SECTIONS.items()
        for f in fields(default)
    ]


class TestTheDeclarationIsTrue:
    def test_the_scan_finds_reads_it_should(self) -> None:
        """A scan that found nothing would pass the checks below vacuously."""
        consumed = _consumed()
        for known in (
            "snr.tolerance",
            "snr.assert_bandwidths",
            "windows.s_velocity",
            "fitting.method",
            "transform.time_bandwidth",
            "geometry.distance_measure",
        ):
            assert known in consumed

    def test_every_key_is_read_or_declared_unread(self) -> None:
        consumed = _consumed()
        silent = [
            key
            for key in _every_key()
            if key not in consumed and unread_reason(*key.split(".")) is None
        ]
        assert not silent, (
            f"{silent} are read by no code and not in UNREAD. Wire each one to "
            f"the code it configures, or declare it in "
            f"specmod.config.sections.UNREAD with the reason."
        )

    def test_nothing_declared_unread_is_read(self) -> None:
        consumed = _consumed()
        stale = [
            key
            for key in _every_key()
            if key in consumed and unread_reason(*key.split(".")) is not None
        ]
        assert not stale, f"{stale} are read now; remove them from UNREAD."

    def test_every_entry_names_a_real_section_or_key(self) -> None:
        every = set(_every_key())
        for entry in UNREAD:
            assert entry in SECTIONS or entry in every, entry
            assert UNREAD[entry].strip(), f"{entry} has no reason"


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "study.toml"
    path.write_text(text, encoding="utf-8")
    return path


class TestLoadingRefusesUnreadSettings:
    def test_a_changed_unread_key_is_refused_with_its_reason(
        self, tmp_path: Path
    ) -> None:
        path = _write(tmp_path, "[snr]\nmin_points = 4\n")
        with pytest.raises(ValueError, match="no code reads them") as caught:
            load_config(project_file=path, use_local=False, use_env=False)
        message = str(caught.value)
        assert "[snr] min_points = 4" in message
        assert str(path) in message
        assert UNREAD["snr.min_points"] in message

    def test_a_whole_unread_section_is_refused(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "[acquire]\nmax_radius_km = 100.0\n")
        with pytest.raises(ValueError, match=r"\[acquire\] max_radius_km"):
            load_config(project_file=path, use_local=False, use_env=False)

    def test_every_offender_is_named_at_once(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path, '[snr]\nmin_points = 4\n[transform]\nwavelet = "paul"\n'
        )
        with pytest.raises(ValueError, match="no code reads them") as caught:
            load_config(project_file=path, use_local=False, use_env=False)
        assert "min_points" in str(caught.value)
        assert "wavelet" in str(caught.value)

    def test_an_unread_key_at_its_default_is_allowed(self, tmp_path: Path) -> None:
        """A frozen configuration lists every key, and setting a no-op to its
        default changes nothing either way."""
        path = _write(tmp_path, "[snr]\nmin_points = 10\n[acquire]\nclient = 'IRIS'\n")
        load_config(project_file=path, use_local=False, use_env=False)

    def test_a_frozen_configuration_still_loads(self, tmp_path: Path) -> None:
        path = _write(tmp_path, to_toml(Config(), header="frozen"))
        assert (
            load_config(project_file=path, use_local=False, use_env=False).config
            == Config()
        )

    def test_the_committed_configurations_load(self) -> None:
        for path in (ROOT / "studies").glob("*.toml"):
            load_config(project_file=path, use_local=False, use_env=False)
        load_config(
            project_file=ROOT / "tests" / "golden" / "reference.toml",
            use_local=False,
            use_env=False,
        )

    def test_an_argument_is_refused_too(self) -> None:
        with pytest.raises(ValueError, match="from arguments"):
            load_config(use_local=False, use_env=False, snr={"min_points": 4})

    def test_the_environment_is_refused_too(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("SPECMOD_SNR__ROTATION_INCREMENT", "0.1")
        with pytest.raises(ValueError, match="from environment"):
            load_config(tmp_path, use_local=False)

    def test_using_refuses_it(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "[windows]\npad_seconds = 2.0\n")
        with pytest.raises(ValueError, match="pad_seconds"), config.using(path):
            pass  # pragma: no cover - the pin itself raises
