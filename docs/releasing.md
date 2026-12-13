# Releasing the software

How a merged commit becomes a tag, a PyPI release and a DOI.
[Publishing a dataset](releasing-data.md) covers the separate `data-v*` tags.

A human **merges the release pull request**; everything after that is
automatic. Every GitHub Release mints a Zenodo DOI, which cannot be retracted.

## What the pieces are

| Piece | Decides |
|---|---|
| Conventional Commit messages | which section of the changelog a commit lands in, and whether it bumps |
| `release-please-config.json` | the bump rules, the changelog sections, the tag format |
| `.release-please-manifest.json` | the version we are on now |
| `.github/workflows/release.yml` | opens and maintains the release PR; publishes when it merges |
| `pyproject.toml` (`tag_regex`) | which tags `hatch-vcs` will read as a version |

No version string is committed. `hatch-vcs` derives it from `git describe`,
so the tag is the version.

## One-time setup

Six repository settings, none of which can be made from a commit. Until they
are made, the release workflow opens a release PR and stops.

1. **Mint `RELEASE_PLEASE_TOKEN_SPECMOD`.** Settings → Developer settings →
   Personal access tokens → Fine-grained tokens → *Generate new token*.

   | Field | Value |
   |---|---|
   | Repository access | Only select repositories → `SpecMod` |
   | Contents | Read and write |
   | Pull requests | Read and write |
   | Expiration | up to 366 days — see the renewal note below |

   Then Settings → Secrets and variables → Actions → *New repository secret*,
   named exactly `RELEASE_PLEASE_TOKEN_SPECMOD`.

   It makes CI run on the release PR; a PR opened by `GITHUB_TOKEN` starts no
   workflow runs. The token is not used for PyPI, which authenticates by OIDC.

   **It expires**, and the release PR then has no checks. Renew the token and
   update the secret. A GitHub App token via `actions/create-github-app-token`
   does not expire.

2. **Let Actions open pull requests.** Settings → Actions → General →
   Workflow permissions → tick *Allow GitHub Actions to create and approve pull
   requests*. A fallback for when `RELEASE_PLEASE_TOKEN_SPECMOD` lapses.

3. **Create the `pypi` environment.** Settings → Environments → New
   environment → `pypi`.

   Required reviewers are optional. They hold the `publish` job at `waiting`
   until approved, and **approval cannot be given from the GitHub mobile app**.
   `tools/check_built_version.py` stops a wrong version reaching PyPI.

4. **Register the trusted publisher on PyPI.** On the project page (or, for
   the first ever upload, under *Publishing* → *Add a new pending publisher*):

   | Field | Value |
   |---|---|
   | Owner | `sgjholt` |
   | Repository | `SpecMod` |
   | Workflow | `release.yml` |
   | Environment | `pypi` |

   The workflow name is matched against the OIDC token. Renaming the workflow
   requires updating this.

5. **Turn on the Zenodo webhook.** Log into Zenodo with GitHub, find `SpecMod`
   in the repository list, and flip the switch. It applies to releases made
   after it is on. `CITATION.cff` supplies the metadata.

6. **Require the checks on `main`.** Branch protection → *Require status
   checks to pass* → add exactly three: **`ci`**, **`docs`**, **`build`**.

   These are job names. `ci` fails unless every job in `test.yml` succeeded.
   A required check that never reports blocks every merge.

## What a version number means while this is 0.x

SemVer below 1.0: **a breaking change bumps the minor**, with no deprecation
cycle. `0.2.0 → 0.3.0` may rename things; `0.2.0 → 0.2.1` will not. Pin an
exact version for published work.

`bump-minor-pre-major` keeps a `feat!:` from producing `1.0.0`.

## The cycle

1. Merge work into `main` with Conventional Commit messages. Nothing is
   released.
2. `release.yml` opens (or updates) a pull request titled
   `chore(main): release <version>`, carrying the generated `CHANGELOG.md` and
   the new version in `.release-please-manifest.json`. It accrues every commit
   since the last release.
3. Read the changelog. Nothing else is asked after the merge.
4. The roadmap is filed in the same pull request: the
   *In progress — not yet released* section of `docs/roadmap.md` has already
   been renamed to *Shipped in vX.Y.Z*, with this release's version, on the
   release branch. See below.
5. Merge it. release-please creates the tag and the GitHub Release; the
   `publish` job builds the sdist and wheel from **the tag**, checks their
   version against it, and uploads to PyPI; Zenodo mints the DOI from the
   release webhook.

To skip a release, do not merge the PR. It stays open and keeps accruing.

### Keeping the roadmap honest

[The roadmap](roadmap.md) distinguishes *In progress — not yet released* from
*Shipped in vX.Y.Z*. Work goes under the first when it merges, in the same
pull request as the work, and the release moves it to the second.

The move is automatic. After release-please runs, `release.yml` checks out the
release pull request's branch, reads the version it proposes from
`.release-please-manifest.json`, and runs:

```bash
python tools/file_roadmap.py docs/roadmap.md 0.9.0
```

That renames the heading to `## Shipped in v0.9.0` and drops the sentence
under it. The result is committed to the release branch as
`chore(roadmap): ...` and lands with the merge.

- release-please rebuilds its branch from `main` when the release notes
  change; the same job then reapplies the commit.
- **Edit in-progress entries on `main`.**

The tool matches the heading exactly: `## In progress — not yet released`.
`tests/test_release_config.py` checks it.

A release with nothing in progress gets no roadmap commit. The version in
"Where it is now" is the `{{ release }}` substitution.

## Configuration

- **The publish job is in `release.yml`** and gates on release-please's
  `release_created` output, which is true only on the run that created the
  release. Zenodo listens to the release webhook.
- **`include-component-in-tag` is `false`**, so tags are `v0.2.0`, which
  `pyproject.toml`'s `--match v[0-9]*` and `tag_regex` read.
  `tests/test_release_config.py` checks the two formats agree, and
  `tools/check_built_version.py` checks the built artefact before upload.
- **`bump-minor-pre-major` is `true`**: below 1.0 a breaking change bumps the
  minor.
- **The changelog sections are listed explicitly.** `feat`, `fix`, `perf`,
  `refactor`, `docs`, `build` and `revert` are shown; `test`, `ci`, `style` and `chore`
  are hidden.

## Checking a release went out

- **PyPI**: the version appears at <https://pypi.org/p/specmod>, and
  `pip install specmod==<version>` in a clean environment works.
- **The version is real**: `python -c "import specmod; print(specmod.__version__)"`
  from that install prints the tag without its `v`, not a `.postN.devN`.
- **Zenodo**: a new DOI under the concept DOI, with `CITATION.cff`'s metadata.
- **Docs**: Read the Docs builds the new tag as its own version and moves
  `stable` onto it. Check that the tag was activated (an automation rule does
  it, see [Documentation workflow](documentation.md#read-the-docs-setup)) and
  that the sidebar shows the release number, not `0.0.0`.

If the `publish` job fails after the release exists, re-run that job from the
Actions UI. Re-running `release-please` does not retry it.

## When the release PR has no checks on it

An empty check list means release-please fell back to `GITHUB_TOKEN`:
`RELEASE_PLEASE_TOKEN_SPECMOD` is unset, expired, or no longer covers
`SpecMod`. Renew it (one-time setup, step 1).

To unblock the open release PR, **close it and reopen it.** That fires
`pull_request.reopened` from your account and the checks run. The
`autorelease: pending` label survives.
