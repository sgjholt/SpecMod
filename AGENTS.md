# Working on SpecMod with a coding agent

Rules for Claude Code, Codex, and any other agent committing to this
repository. `CLAUDE.md` points here so there is one copy.

The long version of everything below is
[`docs/development.md`](docs/development.md).

## Before the first commit

```sh
uv venv && uv pip install -e ".[dev]"
pre-commit install          # installs BOTH the pre-commit and commit-msg hooks
```

`pre-commit install` is required: the `commit-msg` hook enforces the rule below.

## Never publish session links

**No `Claude-Session:` trailers, session URLs, or agent-console links** in
commit messages, PR titles, PR bodies, code comments, or anything else that
lands in the repository. It is public; those links are private state.

`Co-Authored-By:` is fine. If your harness appends a session trailer by
default, strip it; the repository's rule wins. The `commit-msg` hook rejects
it.

## Commit messages are load-bearing

[Conventional Commits](https://www.conventionalcommits.org). `release-please`
reads them to compute the version bump and generate `CHANGELOG.md`. See
[`docs/releasing.md`](docs/releasing.md).

- `feat:` minor, `fix:` patch, `refactor:` / `docs:` / `build:` appear in the
  changelog, `test:` / `ci:` / `chore:` are hidden.
- `!` or a `BREAKING CHANGE:` footer bumps the minor while the project is
  `0.x`, not the major.
- Say *why*, with the measurement if there was one. Commit messages are where
  history and reasoning belong.

**The pull request title is one of them.** A squash merge uses the title as
the subject, and the `commit-msg` hook never sees it; `pr-title.yml` checks it.
Prefer a merge commit.

## Workflow files need a permission you may not have

`.github/workflows/` is editable directly, but only when the session's GitHub
App token carries the `workflows` permission. Without it the push is rejected
outright:

```
refusing to allow a GitHub App to create or update workflow
`.github/workflows/test.yml` without `workflows` permission
```

If you meet it, say so and ask for the permission. Do not add a parallel copy
of the workflows.

## Verify before reporting

Run these, and report what they actually printed:

```sh
pytest -m "not dataset and not notebook"     # the suite CI runs
pytest --without-optional-extras             # what a default install sees
ruff check src/ tests/ tools/ && ruff format --check src/ tests/ tools/
mypy
sphinx-build -b html docs docs/_build/html   # if docs/ changed
```

`--without-optional-extras` matters: CI does not install `specmod[multitaper]`.

## Things that look like noise and are not

- **Golden references.** `tests/golden/*.json` records numbers this code
  produced. Do not regenerate it to make a test pass. If a change moves a
  number, say which, by how much, and why, then regenerate with
  `python tools/make_golden.py`.
- **Measured tables in the docs.** Numbers in `docs/*.md` are generated between
  markers by `python tools/measure_docs.py`. Edit the tool, not the table.
- **Tolerances.** Several carry a comment saying what was measured to choose
  them. Do not widen one to get to green without measuring.

## Say what you did not check

If something is untested, unreproducible, or assumed, write that down next to
the claim, with a bound and a number where there is one.

## Documentation is a guide, not a story

Applies to `docs/`, notebook builders, `studies/` (scripts, docstrings,
comments and study files), and docstrings and comments in `src/`.
Each page, section and docstring opens with what the thing does, and reads on
its own: most readers see only the section they looked up. Name what a thing
operates on and produces (frequency bins, spectral amplitudes) rather than an
internal shorthand defined elsewhere ("the lift", "the floor", "the band
search"). Where a term needs more than a few words, link to the section that
explains it rather than explaining it again. Keep inputs,
outputs, equations, parameters, defaults, assumptions and limits. A design
decision that changes how someone uses the code gets one plain sentence where
it applies.

Do not write:

- why a page, section or equation exists, or why documentation or theory is
  useful ("This exists because…");
- development history: what an earlier version did, what was discovered, how
  a bug was found ("writing it as an equation is what revealed…");
- signposting ("The rest of this document…");
- statements of the obvious.

History goes in commit messages, `docs/upgrading.md` and the changelog. The
full rule is in
[`docs/documentation.md`](docs/documentation.md#a-guide-not-a-story).
