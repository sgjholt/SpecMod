# Documentation workflow

How this site is written, previewed, checked and published.

Companion to the [Developer guide](development.md).

## Where each build goes

| Build | Made by | Lives | Official? |
|---|---|---|---|
| **Local** | you, `sphinx-build` | `docs/_build/html/`, gitignored | no — nobody else can see it |
| **Pull request check** | the `docs` job in GitHub Actions | a downloadable artefact on the run | no — it checks, it does not publish |
| **Pull request preview** | Read the Docs | its own temporary URL, linked from the PR | no — it disappears when the PR closes |
| **`latest`** | Read the Docs, from `main` | `/en/latest/` | yes, but it is the trunk |
| **`stable`** | Read the Docs, from the newest `v*` tag | `/en/stable/`, and the default | yes — this is the site |
| **`v0.2.0`, `v0.3.0`, …** | Read the Docs, from each tag | `/en/v0.2.0/` | yes, and frozen |

**Read the Docs publishes; GitHub Actions only checks.** Read the Docs keeps a
build per release, so the documentation for a pinned version stays readable.

Merging to `main` updates `latest` within a few minutes and does not change
`stable`. `stable` moves when a release is tagged. See
[Development versus release](development.md#development-versus-release).

## Building it locally

```sh
uv pip install -e '.[docs,io,tutorial]'
sphinx-build -b html docs docs/_build/html
python -m http.server -d docs/_build/html 8000   # then open localhost:8000
```

Sphinx rebuilds only changed pages. For a clean build, `rm -rf docs/_build`
first.

**Intersphinx warns once per unreachable inventory.** The build resolves seven
(python, numpy, scipy, pandas, matplotlib, obspy, lmfit) over the network;
offline, cross-references to other projects are left as plain text. Neither
the CI job nor `.readthedocs.yaml` fails on warnings. Any other warning is
real. A clean offline build:

```
build succeeded, 7 warnings.     # all of them intersphinx, offline
```

## The two automatic builds on a pull request

**Read the Docs builds a preview** at its own URL and posts the link as a
status check on the pull request. It is torn down when the pull request
closes.

**The `docs` job in GitHub Actions builds the same site and keeps the HTML**
as an artefact. Autodoc imports every module it documents, so a module that no
longer imports fails here.

To open what Actions built: the pull request → **Checks** → **docs** → the run
summary → download the **docs-html** artefact, then

```sh
unzip docs-html.zip -d preview
python -m http.server -d preview 8000
```

## Read the Docs setup

One-time. None of it can be done from a commit.

**Install the GitHub App first.** The App subscribes to the repository's
events; no webhook is needed.

1. **Install the Read the Docs GitHub App** — from Read the Docs under
   *Settings → Connected Services*, or directly at
   <https://github.com/apps/readthedocs>. Grant it `sgjholt/SpecMod`; *only
   select repositories* is enough. It asks for read
   access to code, and **read and write to checks, commit statuses and pull
   requests** — that write access is what puts the preview link on a pull
   request.
2. **Create the project**, or connect an existing one. *Add project* and search
   for the repository. If the project already exists — imported by URL, say —
   installing the App does not link it retroactively: go to *Settings* and pick
   the repository from the **Connected repository** dropdown.
3. **Check the first build found the config.** `.readthedocs.yaml` is in the
   repository root and is read automatically; the build log names the
   configuration file it used. If it found none, Read the Docs falls back to
   defaults that will not install this package.
4. **Turn on pull request builds.** *Admin → Settings → Advanced settings →
   Build pull requests for this project*.
5. **Add an automation rule for tags.** *Admin → Automation Rules → Add rule*,
   version type **Tag**, action **Activate version**, matching `^v.*`. New
   releases then publish themselves; without a rule each tag is built and then
   left unpublished until someone activates it by hand.
6. **Set the default version to `stable`** once a tag exists. *Admin →
   Settings → Default version*. Until then it is `latest`, which is correct
   while there are no releases.

**Renaming a published page needs a redirect.** Each released version keeps
serving the filename it was built with. *Admin → Redirects → Add redirect*,
type **Page redirect**, applies across versions. `tutorial/SpecModTutorial.html`
→ `tutorial/specmod-tutorial.html` (renamed in `0.3.0`) needs one.

**Do not add a webhook by hand.** A manual webhook triggers builds but cannot
post the preview to the pull request; Read the Docs then reports *"Unable to
attach webhook to this project"*. Delete any manual webhook once the App is
installed, or every push fires two builds.

**It works when** a `docs/readthedocs.org` check with a preview link appears
on a pull request.

The build configuration is
[`.readthedocs.yaml`](https://github.com/sgjholt/SpecMod/blob/main/.readthedocs.yaml):

- **`post_checkout` unshallows the clone and fetches tags**, so `hatch-vcs`
  can derive the version from `git describe`. Without them every build reports
  `0.0.0`.
- **`extra_requirements: [docs, io, tutorial]`.** `io` for autodoc's import of
  `specmod.io` and for the HDF5 file the tutorial saves; `tutorial` for the
  Jupyter kernel. The CI `docs` job installs the same three; keep them in step.

## Versions, and what to link to

- **Link to `/en/stable/`** in papers, READMEs and anywhere durable. It follows
  releases.
- **Link to `/en/v0.2.0/`** for a specific version's behaviour, such as a
  published result.
- **`/en/latest/` is the trunk**, for contributors; do not cite it.

A version's build is frozen at its tag.

## Writing for the site

### A guide, not a story

Each page and section opens with what the stage or tool does, and reads on its
own: most readers see only the section they looked up. Name what a thing
operates on and produces (frequency bins, spectral amplitudes) rather than an
internal shorthand defined elsewhere ("the lift", "the floor", "the band
search"). Where a term needs more than a few words, link to the section that
explains it rather than explaining it again. Keep what a reader needs to use
the code: inputs, outputs, equations, parameters,
defaults, assumptions and limits. A design decision that changes how someone
uses the code gets one plain sentence in the section it affects.

Cut on sight, here, in `studies/` (scripts and study files), and in
docstrings and comments:

- why a page, section or equation exists, or why documentation or theory is
  useful;
- development history: what an earlier version did, what was discovered, how
  a bug was found;
- signposting ("the rest of this page…");
- statements of the obvious.

History belongs in [Upgrading](upgrading.md), the changelog and commit
messages.

### What belongs here

The site is for someone using or developing SpecMod. `REFACTOR_PLAN.md` is a
working document, excluded from the build; link to it on GitHub.
`docs/notes/` is included, because other pages link to it.

### Adding a page

1. Write `docs/<name>.md` in MyST Markdown.
2. **Add it to the `toctree` of the section it belongs to** — not to
   `index.md`. The site has four section pages, each owning its own toctree:
   `getting-started.md`, `guides.md`, `api.md` and `contributing.md`. Add a
   description to the list on that page too, since the sidebar shows titles
   only.
3. Build. A page in no toctree builds but warns, and is reachable only by a
   direct link.

`index.md`'s toctree holds only those four. The theme puts top-level toctree
entries in the header, so a page added there flattens the sidebar.

If a page is a supporting note rather than a top-level one, put it in a hidden
toctree on the page that cites it — that is how `notes/window-position.md` is
attached to `choosing-a-transform.md`:

````markdown
```{toctree}
:hidden:

notes/window-position
```
````

### Markdown, math and directives

[MyST](https://myst-parser.readthedocs.io) with `colon_fence`, `deflist`,
`dollarmath` and `substitution` enabled, and heading anchors down to `h3` so
pages can link to each other's sections.

- Inline math is `$...$`, display math `$$...$$`. `dollarmath` is what makes
  those work; without it MyST does not read `$` at all.
- `amsmath` is **not** enabled — nothing here uses a bare `\begin{align}`
  outside `$` delimiters. A `\begin{cases}` inside `$$` renders without it.
- Markdown and notebooks. `source_suffix` maps `.md` and `.ipynb`, both to
  `myst-nb`, the only parser `myst_nb` registers. There is no reStructuredText
  in `docs/`.
- For a Sphinx directive that has no MyST spelling, drop into rST:

````markdown
```{eval-rst}
.. automodule:: specmod.picks
   :imported-members:
```
````

### The API reference

`docs/api.md` is ordered by what a run does, and each entry is an
`automodule`.

- **Document a package at the path you import from.** `specmod.picks.PickSet`,
  not `specmod.picks.base.PickSet`; documenting both makes cross-references
  ambiguous.
- **`HOLT_2019_UTAH` breaks autodoc's signature formatter.** It is excluded
  with `:exclude-members:` and described in prose.

Type hints come from the annotations via `autodoc_typehints = "description"`.

### The tutorial notebook

`tutorial/specmod-tutorial.ipynb` is written by
[a builder](#the-notebook-builders), published as part of the site, and
**executed on every build** (`nb_execution_mode = "force"`). Every figure and
number on the page came from running that code against the code being
documented, and a notebook that raises fails the build
(`nb_execution_raise_on_error = True`).

**`conf.py` copies it, with its data, into `docs/tutorial/`.** Sphinx builds
only what is under `docs/`, and the notebook reads its 1 MB of waveforms
through relative paths. The copy is gitignored, and is where the notebook's
HDF5 file and flatfiles are written. `tutorial/` is canonical.

**Outputs are stripped in git** by the `nbstripout` pre-commit hook and
regenerated at build time. Do not commit them.

The kernel comes from the `tutorial` extra; `.readthedocs.yaml` and
`.github/workflows/docs.yml` both install `[docs,io,tutorial]`. The `notebook`
CI job also executes it, in a `tmp_path` copy (about 40 s). The import checks
on it run in the `test` matrix job.

### The notebook builders

**Every notebook in the repository is written by a script**, one per notebook,
named after the notebook it writes with underscores where the notebook has
hyphens. `docs/_builders/` is the one place to look for all of them:

```text
docs/_builders/
    _notebook.py             shared: md(), code(), the envelope
    choosing_a_transform.py  writes docs/notebooks/choosing-a-transform.ipynb
    specmod_tutorial.py      writes tutorial/specmod-tutorial.ipynb
```

```sh
uv run python docs/_builders/specmod_tutorial.py
```

`builder_for(__file__)` takes the output name from the script's filename,
mapping underscores to hyphens. A builder sets where its notebook goes with
`into=`: the tutorial goes to `tutorial/`, the transform comparison (not
published) to `docs/notebooks/`.

**The builder is the source of truth.** `tests/test_docs_are_current.py` runs
every builder and fails if a notebook changes, and checks that every builder
has a notebook and every notebook a builder. Edit the builder and re-run it;
do not edit the `.ipynb`.

Cell sources are emitted verbatim, so **write them already formatted**; the
builders do not run `ruff`. Leading and trailing blank lines inside a cell are
stripped. Cell ids are sequential.

`docs/_builders/` is outside the ruff and mypy scopes; keep new builders there
rather than under `tools/`.

### Fonts and the theme

The theme is `furo`, configured against `branding.md`: the palettes live in
`html_theme_options` as CSS custom properties and `_static/academic.css` reads
them back with `var()`, so a colour change is one edit in `conf.py`.

**The fonts are served from this site.** `_static/fonts/` holds eight woff2
files and their licences, and `_static/fonts.css` is generated: run
`python tools/vendor_fonts.py` to refresh them or add a family. Only the
`latin`, `latin-ext` and `greek` subsets are vendored.

**Maths is KaTeX, served from this site.** `sphinxcontrib-katex` serves its
JavaScript from `_static/`, and `python tools/vendor_katex.py` puts the
matching stylesheet there. The stylesheet version is read from the extension,
since a mismatch mis-sizes delimiters. Maths is rendered in the browser.

**Nothing on the published site is fetched from elsewhere.** Grepping a built
tree for `https://cdn` or `fonts.googleapis` should return nothing; repeat it
after adding an extension.

### Numbers in prose

Any table that came from a measurement is generated. Edit
`tools/measure_docs.py` and run `python tools/measure_docs.py write`;
`tests/test_docs_are_current.py` fails if a table is stale. See the
[Developer guide](development.md#the-tools-scripts).
