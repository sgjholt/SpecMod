# Developer guide

Working on SpecMod: the tools, the loop, the conventions, and where
development stops and releasing begins. The companion pages are
[Documentation workflow](documentation.md) (previewing, publishing, versions),
[Releasing the software](releasing.md) (tags, PyPI, DOI) and
[Publishing a dataset](releasing-data.md) (`data-v*` artefacts).

**Where to look for what**

| I want to… | Go to |
|---|---|
| Get a working checkout | [Quick start](#quick-start) |
| Know what lives where | [The repository, mapped](#the-repository-mapped) |
| Make a change | [The daily loop](#the-daily-loop) |
| Understand a tool or a check | [Tooling reference](#tooling-reference) |
| Write or fix a test | [Testing](#testing) |
| Read a CI failure | [What CI runs](#what-ci-runs) |
| Understand versions and releases | [Development versus release](#development-versus-release) |
| Preview or publish docs | [Documentation workflow](documentation.md) |
| Use Claude or Codex on this repo | [Working with agents](#working-with-agents) |
| Build a package on top of SpecMod | [The stable surface](#the-stable-surface) |

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/sgjholt/SpecMod.git
cd SpecMod
uv venv && uv pip install -e ".[dev]"
pre-commit install                       # both hook types; see below
pytest -m "not dataset and not notebook" # ~3 minutes, should be all green
```

1. **`pre-commit install` is required.** It installs the `pre-commit` and
   `commit-msg` hooks (`default_install_hook_types` names both).
2. **Install with `[dev]`, not bare.** The I/O suite needs `h5py` and
   `pyarrow`, which `[dev]` pulls in; CI does the same.
3. **`-m "not dataset and not notebook"`** is what CI runs. `dataset` tests
   need a network download and `notebook` executes the tutorial with a Jupyter
   kernel (~40 s).
4. **The editable install must come from a git checkout with history.** The
   version is derived by `hatch-vcs` from `git describe`; a tarball without
   `.git` reports the fallback `0.0.0`.

Optional extras, if you are working on those code paths:

| Extra | Adds | Needed for |
|---|---|---|
| `multitaper` | [`multitaper`](https://github.com/gaprieto/multitaper) | Prieto's estimator, jackknife CIs |
| `wavelet` | [PyWavelets](https://pywavelets.readthedocs.io) | wavelet families beyond the built-in Morlet |
| `io` | h5py, pyarrow | HDF5 and Parquet persistence (in `[dev]` already) |
| `docs` | Sphinx and friends | building this site |
| `tutorial` | ipykernel, nbclient | executing the tutorial notebook |
| `mcmc` | [emcee](https://emcee.readthedocs.io) | sampling-based fits |

## The repository, mapped

```
src/specmod/          the package
  config/             layered settings, provenance stamping
  core/               Spectrum, collections, noise, bandwidth, scalogram, units
  transforms/         FFT, Welch, multitaper, Prieto, quadratic, CWT
  smoothing/          Konno–Ohmachi, log binning
  sources/            source models, attenuation, motion factors
  fitting/            the fitter: base, guess, spectrum, event
  picks/              pick readers, sensor resolution, the registry
  acquire.py          the only module that touches the network
  datasets.py         hash-pinned published datasets, via pooch
  cli.py              the `specmod` command
tests/                the suite, plus tests/golden/ reference numbers
tools/                repository scripts, each with a CI job or test behind it
docs/                 this site
  REFACTOR_PLAN.md    the working document — not part of the built site
datasets/             dataset definitions for `specmod fetch`
tutorial/             the tutorial notebook and its data
stubs/                hand-written ObsPy type stubs
```

**`docs/REFACTOR_PLAN.md`** is a working document, excluded from the built
site. It records decisions and the measurements behind them.
## The daily loop

```sh
git switch -c my-change                      # branch off main
# ... edit ...
pytest -m "not dataset and not notebook"     # the suite CI runs
pytest --without-optional-extras             # what a default install sees
mypy                                         # strict, on the whole package
git commit                                   # Conventional Commits; hooks run
git push -u origin my-change                 # open a PR against main
```

`ruff` runs automatically on commit via pre-commit; run it by hand with
`ruff check src/ tests/ tools/` and `ruff format src/ tests/ tools/`.

**Run `--without-optional-extras` before pushing.** CI installs only `[dev]`,
so a test that passes with `specmod[multitaper]` installed can fail there.

### Branches

- **`main`** is the trunk. Everything lands here, and it is the default branch.
- **`master`** is frozen at `0.1.1`. Its tip, `453c77c`, is the commit the
  Magna paper cites. Never commit to it.
- Feature branches are short-lived and merge into `main` via pull request.

Every pull request must target **`sgjholt/SpecMod`**.

### Commit messages

[Conventional Commits](https://www.conventionalcommits.org). `release-please`
parses them to decide the version and write the changelog
([Development versus release](#development-versus-release)). The type controls
where the commit lands:

| Type | Effect on the release |
|---|---|
| `feat:` | minor bump; **Features** |
| `fix:` | patch bump; **Bug Fixes** |
| `perf:` | patch bump; **Performance** |
| `refactor:`, `docs:`, `build:` | no bump; shown in the changelog |
| `test:`, `ci:`, `style:`, `chore:` | no bump; hidden |
| `feat!:`, or a `BREAKING CHANGE:` footer | **minor** bump while below 1.0 |

There is no `commitlint` hook; the convention is followed by hand.

**No session URLs from AI coding tools** in commit messages or anywhere else
published. A `commit-msg` hook rejects them.

## Tooling reference

| Tool | Runs | Configured in |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | environments, installs, builds | `pyproject.toml` |
| [ruff](https://docs.astral.sh/ruff/) | lint + format, pre-commit and CI | `[tool.ruff]` |
| [mypy](https://mypy.readthedocs.io) | strict types over `src/specmod` | `[tool.mypy]` |
| [pytest](https://docs.pytest.org) | the suite | `[tool.pytest.ini_options]` |
| [hypothesis](https://hypothesis.readthedocs.io) | property tests | in-test |
| [pre-commit](https://pre-commit.com) | hooks on commit | `.pre-commit-config.yaml` |
| [hatch-vcs](https://github.com/ofek/hatch-vcs) | version from git tags | `[tool.hatch.version]` |
| [Sphinx](https://www.sphinx-doc.org) + [MyST](https://myst-parser.readthedocs.io) | this site | `docs/conf.py` |
| [release-please](https://github.com/googleapis/release-please) | changelog and version decision | `release-please-config.json` |

### The `tools/` scripts

All are standard-library-only unless noted.

| Script | Does | Enforced by |
|---|---|---|
| `check_floors.py` | the installed versions really are the declared minimums | `floors` job |
| `check_built_version.py` | the built wheel's version is the tag | `publish` job |
| `make_golden.py` | regenerates `tests/golden/*.json` | run by hand, deliberately |
| `measure_docs.py` | regenerates the measured tables in `docs/` | `tests/test_docs_are_current.py` |

Measured tables in `docs/` are generated by `measure_docs.py`; do not edit them
by hand:

```sh
python tools/measure_docs.py show     # print the tables
python tools/measure_docs.py write    # refresh the docs in place
python tools/measure_docs.py check    # fail if any table is stale
```

Measured numbers live between markers. `tests/test_docs_are_current.py` runs
`check`. The `--field` measurements read `tutorial/data/events/` and are
slower; refresh them by hand after changing an estimator.

### Configuration and provenance

Settings live in `src/specmod/config/` as semantic sections with layered
overrides, not module-level constants read at import time. Two commands:

```sh
specmod config show      # the resolved configuration, with its layers
specmod config freeze    # write it out, pinned
```

Every output records the configuration that produced it, its hash, and the
SpecMod version.

## Testing

```sh
pytest -m "not dataset and not notebook"   # what CI runs
pytest --without-optional-extras           # as a default install sees it
pytest -m notebook                         # executes the tutorial (~40 s)
pytest -m dataset                          # needs a network download
pytest tests/test_transforms.py -q         # one module
```

Markers are declared in `pyproject.toml`; `--strict-markers` is on.

**The tiers:**

1. **Property tests** (`hypothesis`) encoding the physics — Parseval, scaling,
   units — which hold for any input rather than one recorded case.
2. **Synthetic end-to-end**: generate a spectrum with known source parameters,
   run the whole pipeline, recover them.
3. **Golden/regression**: run the current code on the tutorial event and on
   Magna, and compare against committed summaries in `tests/golden/`.
4. **Unit tests** for specific bugs, each written as a failing test first.

### Golden references, and the one rule about them

`tests/golden/*.json` records what this code produced at a known-good point,
compared as a **distributional summary** (median, quantile profile, length)
with a relative tolerance, since numpy and BLAS builds differ in the last bit.

**Do not regenerate it to make a test pass.** If a change moves a number, say
which number, by how much, and why, then regenerate:

```sh
python tools/make_golden.py    # and commit the result, with the reason
```

Each tolerance carries a comment saying what was measured to choose it.

## What CI runs

Six jobs in `test.yml`, plus three more workflows. All of them run on every
pull request except `release.yml`, which fires only on a push to `main`.

| Job | Workflow | Does |
|---|---|---|
| `lint` | `test.yml` | `ruff check` and `ruff format --check` over `src/ tests/ tools/` |
| `typecheck` | `test.yml` | `mypy`, strict, over the whole package |
| `test` | `test.yml` | pytest on 3.11/3.12/3.13 × ubuntu/macOS, coverage to Codecov from one cell |
| `floors` | `test.yml` | installs the *declared minimum* versions and runs the suite |
| `notebook` | `test.yml` | executes the tutorial notebook |
| `ci` | `test.yml` | succeeds only if every job above did. **This is what branch protection requires** — see below |
| `build` | `build.yml` | sdist + wheel, `twine check`, install-from-wheel smoke test |
| `docs` | `docs.yml` | builds the site as a check; publishing is Read the Docs' job |
| `release` | `release.yml` | the release PR, and publishing — see below |

**`floors`** installs `--resolution lowest-direct`, the oldest dependency set
the project declares. If you raise or add a dependency, this job checks the
floor.

**`ci`** depends on every job in `test.yml` and is the required check, with
`docs` and `build`. It runs `if: always()`, since GitHub treats a skipped
required check as satisfied, and counts `skipped` as a failure.

**`docs`** does **not** use `-W`: intersphinx warns when one of its seven
inventories is briefly unreachable.

## Development versus release

**Merging to `main` releases nothing.** `main` is continuously integrated and
documented, not published. Three separate clocks:

| | What moves it | What it produces | Who decides |
|---|---|---|---|
| **Development** | any merge to `main` | updated `main`, updated docs site | whoever merges the PR |
| **Software release** | merging the release PR | a `v*` tag, a GitHub Release, a PyPI upload, a DOI | a human, deliberately |
| **Data release** | creating a `data-v*` tag by hand | a dataset artefact pinned by hash | a human, deliberately |

### How a version comes to exist

No version string is committed anywhere. `hatch-vcs` derives it from
`git describe`, so **the tag is the version**:

- On `main` between releases you get `<last-tag>.postN.devN`.
- On a `v*` tag you get exactly that tag without its `v`.

`pyproject.toml` constrains which tags count, with both a `--match v[0-9]*` on
the describe command and a `tag_regex` on the parse, so a `data-v*` tag never
sets the package version. `tests/test_versioning.py` pins the parse.

### What a release actually does

`release-please` watches `main` and keeps a standing pull request titled
`chore(main): release <version>`, carrying the generated `CHANGELOG.md`.
Merging it creates the tag and the GitHub Release; a gated job then builds from
the tag, checks the built version against it, and uploads to PyPI via Trusted
Publishing; Zenodo mints a DOI from the release webhook.

Nothing publishes until that merge. **A DOI cannot be retracted.**

The step-by-step, including the six repository settings that are turned on
once, is in [Releasing the software](releasing.md).

### What this means day to day

- **Land work whenever it is ready.** The changelog accrues; you are not
  choosing a version when you merge.
- **Write the commit message for the changelog**, because that is where it ends
  up verbatim.
- **Breaking changes land in minor bumps** while the project is `0.x`, with no
  deprecation cycle. See the [roadmap](roadmap.md) for 1.0.
- **Datasets are versioned by registry name**, not by the package version:
  `magna_2020_v1` and `magna_2020_v2` are separate entries, so a published
  result pinned to v1 keeps fetching v1 forever. Nothing revises an entry in
  place.

## The stable surface

`specmod.api` is a small re-export module, and the only part of SpecMod that
carries a compatibility promise: one minor release of `DeprecationWarning`
before anything on it is removed or changes signature, even while the package
is `0.x`. Everything else may move in any release.

A downstream package should import `specmod.api` rather than `specmod.core` or
`specmod.fitting`.

Five properties hold across the surface, enforced by
`tests/test_api_surface.py`: **path-free** (nothing on it opens a file),
**deterministic**, **non-mutating**, **quiet** (no `print`), and **typed
errors** rooted at `SpecModError`, distinguishing bad input, a missing
optional backend, and an internal bug.

Adding an export is a compatibility obligation, and the procedure is in
[`CONTRIBUTING.md`](https://github.com/sgjholt/SpecMod/blob/main/CONTRIBUTING.md).

[Audit: what `specmod.api` found in core](notes/api-audit.md) covers path
coupling, hidden state, determinism and cost. Package-wide,
`tests/test_ambient_state.py` enforces that **no module reads configuration at
import time** and **no module prints**.

```{toctree}
:hidden:

notes/api-audit
```

## Working with agents

The rules for coding agents are in
[`AGENTS.md`](https://github.com/sgjholt/SpecMod/blob/main/AGENTS.md) at the
repository root; `CLAUDE.md` points at it. For a human supervising one:

- **A fresh container has no git hooks.** Run `pre-commit install` in the
  session, or the `commit-msg` check that rejects session links is absent.
- **An agent's token may not be able to push `.github/workflows/`.** The push
  is then rejected, naming `workflows`; grant the permission.
- **A development container often lacks the optional extras.** Run
  `--without-optional-extras`.
- **A harness may append its own commit trailers.** The repository's rules
  take precedence.

**In review**, ask for the command and its output behind any "fixed". Widening
a tolerance or regenerating a golden file to reach green is not a fix.
