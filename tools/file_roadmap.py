#!/usr/bin/env python
"""File the roadmap's unreleased work under the version that ships it.

Run as::

    python tools/file_roadmap.py docs/roadmap.md 0.9.0

``docs/roadmap.md`` keeps merged-but-unreleased work under one heading,
:data:`IN_PROGRESS`. This renames that heading to ``## Shipped in v0.9.0`` and
drops the sentence beneath it that says the version is still to come. Nothing
else on the page changes.

``release.yml`` runs it on the release pull request's branch, with the version
that branch proposes, so the page is filed in the same merge that makes the
release. A page with no such section is left as it is, and running it twice
changes nothing the second time.

Standard library only: the release job has no virtualenv.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

#: The heading unreleased work sits under. Matched exactly, on a line of its
#: own: a reworded heading is not filed, and the roadmap tests in
#: ``tests/test_release_config.py`` say so.
IN_PROGRESS = "## In progress — not yet released"

#: The sentence that follows :data:`IN_PROGRESS` and stops being true once the
#: section has a version. Removed with the blank line after it.
PENDING_NOTE = "Merged on `main`, and it will name its version when a release goes out."

_VERSION = re.compile(r"^\d+\.\d+\.\d+$")


def shipped_heading(version: str) -> str:
    """The heading a section shipped in ``version`` carries."""
    return f"## Shipped in v{version}"


def file_roadmap(text: str, version: str) -> str:
    """``text`` with its in-progress section filed under ``version``.

    Returns ``text`` unchanged when there is no in-progress section. Raises
    :class:`ValueError` for a version that is not ``X.Y.Z``, for more than one
    in-progress heading, and for a page that already has a section for this
    version, since renaming would leave two.
    """
    if not _VERSION.match(version):
        raise ValueError(f"{version!r} is not a version of the form X.Y.Z")

    lines = text.splitlines(keepends=True)
    found = [i for i, line in enumerate(lines) if line.rstrip("\n") == IN_PROGRESS]
    if not found:
        return text
    if len(found) > 1:
        raise ValueError(
            f"{len(found)} lines read {IN_PROGRESS!r}; there should be one "
            f"section for unreleased work"
        )

    target = shipped_heading(version)
    if any(line.rstrip("\n") == target for line in lines):
        raise ValueError(
            f"the page already has {target!r}, and renaming the in-progress "
            f"section would give it two"
        )

    (index,) = found
    lines[index] = target + "\n"

    # The heading, a blank line, then the note and its own blank line.
    after = index + 1
    if after < len(lines) and not lines[after].strip():
        note = after + 1
        if note < len(lines) and lines[note].rstrip("\n") == PENDING_NOTE:
            end = note + 1
            if end < len(lines) and not lines[end].strip():
                end += 1
            del lines[note:end]

    return "".join(lines)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: file_roadmap.py <roadmap.md> <version>", file=sys.stderr)
        return 2
    path, version = Path(argv[0]), argv[1]
    before = path.read_text(encoding="utf-8")
    try:
        after = file_roadmap(before, version)
    except ValueError as error:
        print(f"{path}: {error}", file=sys.stderr)
        return 1
    if after == before:
        print(f"{path}: no in-progress section to file")
        return 0
    path.write_text(after, encoding="utf-8")
    print(f"{path}: filed the in-progress section as {shipped_heading(version)!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
