# Getting started

Install it, run one event end to end, and find out what moved if you have code
written against `0.1`.

```sh
pip install specmod
```

Python 3.11 or newer. Saving and loading spectra needs the `io` extra —
`pip install "specmod[io]"`. The other extras are listed in the
[README](https://github.com/sgjholt/SpecMod#installation).

While this is `0.x`, pin an exact version in anything you intend to publish.
The [roadmap](roadmap.md) says what has shipped and what 1.0 will mean.

[Tutorial](tutorial/specmod-tutorial.ipynb)
: One event from waveforms and picks to source parameters, executed when this
  site is built. **Start here.**

[Upgrading](upgrading.md)
: What changed between releases, including from `0.1.1` on `master`.

## Then

[How a spectrum is processed](processing.md): what each stage does, the
amplitude convention, the Parseval contract, and the moment and magnitude
equations.

```{toctree}
:maxdepth: 2
:hidden:

tutorial/specmod-tutorial
upgrading
```
