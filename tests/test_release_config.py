"""The release configuration must agree with how the version is derived.

Two files decide a release between them, and nothing makes them talk:
``release-please-config.json`` decides what the tag is *called*, and
``pyproject.toml`` decides which tags ``hatch-vcs`` will read (see
``test_versioning.py``). If they disagree the failure is quiet and expensive —
the tag is created, the release is published, and the wheel built from it
carries the fallback version ``0.1.1.postN.devN`` instead of ``0.2.0``. PyPI
will accept that upload and will not let the filename be reused.

So the coupling is asserted here rather than left to be discovered once.
``tools/check_built_version.py`` is the same check made again at publish time,
on the artefact instead of the configuration, and its logic is tested below.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "release-please-config.json"
MANIFEST = ROOT / ".release-please-manifest.json"
WORKFLOW = ROOT / ".github" / "workflows" / "release.yml"


@pytest.fixture(scope="module")
def package_config() -> dict:
    """The root package's entry — this is a single-package manifest."""
    packages = json.loads(CONFIG.read_text())["packages"]
    assert list(packages) == ["."], "one package, at the repository root"
    return packages["."]


@pytest.fixture(scope="module")
def tag_regex() -> re.Pattern[str]:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    return re.compile(pyproject["tool"]["hatch"]["version"]["raw-options"]["tag_regex"])


def _load_check_built_version() -> ModuleType:
    """Import ``tools/check_built_version.py``, which is a script rather than
    a package member and so is not importable by name."""
    path = ROOT / "tools" / "check_built_version.py"
    spec = importlib.util.spec_from_file_location("check_built_version", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_built_version"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def checker() -> ModuleType:
    return _load_check_built_version()


class TestTheTagFormat:
    def test_the_component_stays_out_of_the_tag(self, package_config: dict) -> None:
        """With it left on, release-please tags ``specmod-v0.2.0``, which
        pyproject's ``--match v[0-9]*`` does not describe and its ``tag_regex``
        does not parse. The default differs between release-please's own
        modes, so it is set explicitly rather than relied on."""
        assert package_config["include-component-in-tag"] is False

    @pytest.mark.parametrize("version", ["0.2.0", "0.10.0", "1.0.0", "0.2.0-rc1"])
    def test_the_tag_release_please_will_create_is_one_hatch_vcs_reads(
        self, tag_regex: re.Pattern[str], version: str
    ) -> None:
        # `include-component-in-tag: false` means the tag is exactly this.
        tag = f"v{version}"
        match = tag_regex.match(tag)
        assert match is not None, f"hatch-vcs would not parse the tag {tag}"
        assert match.group("version") == version


class TestTheVersionItWillPropose:
    def test_the_manifest_names_the_same_single_package(self) -> None:
        assert list(json.loads(MANIFEST.read_text())) == ["."]

    def test_the_recorded_version_is_a_release_version(self) -> None:
        """release-please computes the next version from this one, so it has
        to be a version and not a description of one."""
        version = json.loads(MANIFEST.read_text())["."]
        assert re.fullmatch(r"\d+\.\d+\.\d+", version), version

    def test_a_breaking_change_cannot_mint_1_0_0_by_itself(
        self, package_config: dict
    ) -> None:
        """The plan's §6.5 keeps the project on 0.x for the whole refactor.
        There are already two `!` commits in the history, and the default
        behaviour would read either as a 1.0.0 — a version that says the API
        has stopped moving, minted with a DOI that cannot be retracted.

        This only matters below 1.0, which is exactly where the manifest is.
        """
        major = int(json.loads(MANIFEST.read_text())["."].split(".")[0])
        if major >= 1:
            pytest.skip("past 1.0; a breaking change should bump the major")
        assert package_config["bump-minor-pre-major"] is True


class TestTheWorkflowUsesTheseFiles:
    """A rename here is silent: release-please falls back to its defaults and
    releases with none of the settings above.

    Reads the live workflow. It used to read a staged copy under ``ci/``,
    which existed because an agent token could not push ``.github/workflows/``;
    that copy is gone, and this reads the file that actually runs.
    """

    @pytest.mark.parametrize("path", [CONFIG, MANIFEST])
    def test_the_workflow_names_the_config_files(self, path: Path) -> None:
        assert path.name in WORKFLOW.read_text()

    def test_the_publish_step_runs_the_built_version_check(self) -> None:
        assert "tools/check_built_version.py" in WORKFLOW.read_text()


#: The uv every workflow installs. Bump it here and in each workflow together,
#: and build the sdist with it before merging: uv 0.13.0 began refusing source
#: distributions with a colon in a member name, and CI pulling the latest uv is
#: how that reached the release unannounced.
UV_VERSION = "0.13.7"

_SETUP_UV = re.compile(r"^(\s*)- uses: astral-sh/setup-uv@\S+\n((?:\1  .*\n)*)", re.M)


class TestEveryWorkflowPinsUv:
    """Without a version, ``setup-uv`` installs the latest uv on every run."""

    def _steps(self) -> list[tuple[str, str]]:
        steps = []
        for path in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
            for match in _SETUP_UV.finditer(path.read_text()):
                steps.append((path.name, match.group(2)))
        return steps

    def test_there_are_setup_uv_steps_to_check(self) -> None:
        """A changed action reference would leave the check below matching nothing."""
        assert self._steps()

    def test_each_one_names_the_same_version(self) -> None:
        unpinned = [
            name
            for name, body in self._steps()
            if f'version: "{UV_VERSION}"' not in body
        ]
        assert unpinned == [], f"pin uv to {UV_VERSION} in: {unpinned}"


class TestTheBuiltVersionCheck:
    """``tools/check_built_version.py`` runs between `uv build` and the
    upload, where a wrong answer is permanent."""

    def _dist(self, tmp_path: Path, *names: str) -> Path:
        dist = tmp_path / "dist"
        dist.mkdir()
        for name in names:
            (dist / name).touch()
        return dist

    def test_a_matching_pair_passes(self, checker: ModuleType, tmp_path: Path) -> None:
        dist = self._dist(
            tmp_path, "specmod-0.2.0-py3-none-any.whl", "specmod-0.2.0.tar.gz"
        )
        assert checker.check("v0.2.0", dist) == []

    def test_the_fallback_version_is_caught(
        self, checker: ModuleType, tmp_path: Path
    ) -> None:
        """What a tag `tag_regex` cannot parse actually produces."""
        dist = self._dist(tmp_path, "specmod-0.1.1.post1.dev4-py3-none-any.whl")
        problems = checker.check("v0.2.0", dist)
        assert len(problems) == 1
        assert "0.1.1.post1.dev4" in problems[0]

    def test_one_bad_artefact_among_good_ones_is_caught(
        self, checker: ModuleType, tmp_path: Path
    ) -> None:
        dist = self._dist(
            tmp_path, "specmod-0.2.0-py3-none-any.whl", "specmod-0.1.1.tar.gz"
        )
        assert len(checker.check("v0.2.0", dist)) == 1

    def test_an_empty_dist_is_a_failure_not_a_pass(
        self, checker: ModuleType, tmp_path: Path
    ) -> None:
        """Nothing to compare must not read as nothing wrong."""
        assert checker.check("v0.2.0", self._dist(tmp_path)) != []

    def test_a_tag_without_the_v_is_refused(
        self, checker: ModuleType, tmp_path: Path
    ) -> None:
        dist = self._dist(tmp_path, "specmod-0.2.0-py3-none-any.whl")
        assert checker.check("0.2.0", dist) != []


class TestTheRoadmapKeepsUpWithTheReleases:
    """``docs/roadmap.md`` says what shipped in which version. Nothing moved it.

    release-please writes ``CHANGELOG.md`` and the manifest on merge; the
    roadmap is hand-written and was not in its path. So v0.3.0 went out with
    its own contents still filed on that page under *In progress — not yet
    released*, where they sat for a week: the page most likely to be read as
    "what is done" was the one page saying the done work was not.

    The rule was already written down — ``docs/releasing.md`` distinguishes
    merged from shipped, and the roadmap's own closing section says an entry
    gets its version when a release goes out. Both were true and neither was
    checked, which is §6.6's shape exactly.
    """

    #: Every version the roadmap names as carrying shipped work.
    SHIPPED = re.compile(r"^##+ Shipped in v(\d+)\.(\d+)\.(\d+)", re.MULTILINE)

    def _roadmap_versions(self) -> list[tuple[int, int, int]]:
        text = (ROOT / "docs" / "roadmap.md").read_text()
        return [tuple(int(p) for p in m.groups()) for m in self.SHIPPED.finditer(text)]

    #: Every version CHANGELOG.md carries a release section for.
    RELEASED = re.compile(r"^## \[(\d+)\.(\d+)\.(\d+)\]", re.MULTILINE)

    def _released_versions(self) -> list[tuple[int, int, int]]:
        text = (ROOT / "CHANGELOG.md").read_text()
        return sorted(
            tuple(int(p) for p in m.groups()) for m in self.RELEASED.finditer(text)
        )

    def _published_minor(self) -> tuple[int, int]:
        """The newest minor a reader could already have installed.

        Not the newest in the file. release-please prepares a release by
        writing its changelog section and bumping the manifest in a pull
        request, so the newest entry is a proposal until that merges — and the
        roadmap documents shipped work, which a proposal is not.
        """
        minors = sorted({v[:2] for v in self._released_versions()})
        return minors[-2] if len(minors) > 1 else minors[-1]

    def test_the_roadmap_names_some_shipped_version(self) -> None:
        """A heading rename would leave the check below matching nothing."""
        assert self._roadmap_versions()

    def test_every_version_the_roadmap_claims_has_actually_been_released(
        self,
    ) -> None:
        """A section written ahead of its release is the same defect the other
        way round: the page claims a reader can install it and check."""
        changelog = (ROOT / "CHANGELOG.md").read_text()
        missing = [
            f"{major}.{minor}.{patch}"
            for major, minor, patch in self._roadmap_versions()
            if f"## [{major}.{minor}.{patch}]" not in changelog
        ]
        assert not missing, (
            f"docs/roadmap.md files work under {missing}, which CHANGELOG.md "
            "has no release heading for. Unreleased work belongs under "
            "*In progress — not yet released* until the release goes out."
        )

    def test_the_roadmap_is_not_behind_the_published_minor(self) -> None:
        """The roadmap may lag the newest release, but not the one before it.

        Feature and breaking work bumps the minor while this is 0.x, and that
        is the work the roadmap tracks. A patch release is deliberately not
        enough to fail this: a bug fix does not owe the page a section, and a
        check that fires on every release teaches people to add empty ones.

        The comparison is against the *published* minor rather than the newest,
        because the newest is whatever the open release pull request proposes.
        Requiring the page to name that one first is circular — nothing has
        shipped until the pull request merges — and it makes every minor
        release unmergeable. The cost is that a page left stale is caught one
        release later than it went stale, which is what the message says.
        """
        published = self._published_minor()
        newest = max(self._roadmap_versions())
        assert newest[:2] >= published, (
            f"v{published[0]}.{published[1]} has shipped and the newest "
            f"version docs/roadmap.md names is v{'.'.join(map(str, newest))}. "
            "The release pull request should have filed it: check that "
            "release.yml ran tools/file_roadmap.py, and that the section's "
            "heading is exactly `## In progress — not yet released`."
        )


def _load_file_roadmap() -> ModuleType:
    """Import ``tools/file_roadmap.py``, a script like ``check_built_version``."""
    path = ROOT / "tools" / "file_roadmap.py"
    spec = importlib.util.spec_from_file_location("file_roadmap", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["file_roadmap"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def filer() -> ModuleType:
    return _load_file_roadmap()


ROADMAP_SAMPLE = """# Roadmap

## Shipped in v0.8.0

### Earlier work

Text.

## In progress — not yet released

Merged on `main`, and it will name its version when a release goes out.

### New work

What it does.

## Planned

### 1.0
"""


class TestFilingTheRoadmap:
    """The release pull request names the version the in-progress work ships
    in, so the roadmap changes in the same merge as the release."""

    def test_the_section_takes_the_version_and_loses_the_pending_note(
        self, filer: ModuleType
    ) -> None:
        filed = filer.file_roadmap(ROADMAP_SAMPLE, "0.9.0")

        assert "## In progress — not yet released" not in filed
        assert "will name its version" not in filed
        assert "## Shipped in v0.9.0\n\n### New work\n" in filed
        # Everything else is as it was.
        assert filed.replace("## Shipped in v0.9.0\n\n", "") == (
            ROADMAP_SAMPLE.replace(
                "## In progress — not yet released\n\n"
                "Merged on `main`, and it will name its version when a release "
                "goes out.\n\n",
                "",
            )
        )

    def test_filing_twice_changes_nothing_the_second_time(
        self, filer: ModuleType
    ) -> None:
        once = filer.file_roadmap(ROADMAP_SAMPLE, "0.9.0")
        assert filer.file_roadmap(once, "0.9.0") == once

    def test_a_page_with_nothing_in_progress_is_left_alone(
        self, filer: ModuleType
    ) -> None:
        page = ROADMAP_SAMPLE.split("## In progress", maxsplit=1)[0] + "## Planned\n"
        assert filer.file_roadmap(page, "0.9.0") == page

    def test_the_section_is_filed_without_the_pending_note(
        self, filer: ModuleType
    ) -> None:
        bare = ROADMAP_SAMPLE.replace(
            "Merged on `main`, and it will name its version when a release "
            "goes out.\n\n",
            "",
        )
        assert "## Shipped in v0.9.0\n\n### New work" in filer.file_roadmap(
            bare, "0.9.0"
        )

    @pytest.mark.parametrize(
        ("page", "version", "complaint"),
        [
            (ROADMAP_SAMPLE, "v0.9.0", "not a version"),
            (ROADMAP_SAMPLE, "0.9", "not a version"),
            (
                ROADMAP_SAMPLE + "\n## In progress — not yet released\n",
                "0.9.0",
                "should be one",
            ),
            (ROADMAP_SAMPLE, "0.8.0", "would give it two"),
        ],
    )
    def test_what_it_refuses(
        self, filer: ModuleType, page: str, version: str, complaint: str
    ) -> None:
        with pytest.raises(ValueError, match=complaint):
            filer.file_roadmap(page, version)

    def test_the_command_line_writes_the_file_and_says_so(
        self, filer: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        page = tmp_path / "roadmap.md"
        page.write_text(ROADMAP_SAMPLE, encoding="utf-8")

        assert filer.main([str(page), "0.9.0"]) == 0
        assert "## Shipped in v0.9.0" in page.read_text(encoding="utf-8")
        assert "filed" in capsys.readouterr().out

        assert filer.main([str(page), "0.9.0"]) == 0
        assert "no in-progress section" in capsys.readouterr().out
        assert filer.main([str(page), "nine"]) == 1

    def test_the_real_roadmap_is_in_a_state_it_can_file(
        self, filer: ModuleType
    ) -> None:
        """At most one in-progress heading, spelt exactly as the tool expects,
        and filing it under the next patch version raises nothing."""
        text = (ROOT / "docs" / "roadmap.md").read_text(encoding="utf-8")
        loose = [
            line
            for line in text.splitlines()
            if line.startswith("## ") and "in progress" in line.lower()
        ]
        assert all(line == filer.IN_PROGRESS for line in loose), loose
        major, minor, patch = json.loads(MANIFEST.read_text())["."].split(".")
        filer.file_roadmap(text, f"{major}.{minor}.{int(patch) + 1}")

    def test_the_release_workflow_runs_it_on_release_please_s_branch(
        self, package_config: dict
    ) -> None:
        """The branch name is release-please's own, built from the package
        name; a rename in the config would point the step at nothing."""
        workflow = WORKFLOW.read_text()
        assert "tools/file_roadmap.py docs/roadmap.md" in workflow
        branch = (
            "release-please--branches--main--components--"
            + package_config["package-name"]
        )
        assert f"BRANCH: {branch}" in workflow
        assert ".release-please-manifest.json" in workflow
