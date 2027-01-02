# API reference

Grouped by what a run does in order: get the data, cut it, transform it, fit
it, write it out.

**A package built on SpecMod should import from
[`specmod.api`](#the-stable-surface).** It is the only part with a
compatibility promise; the rest of this page documents internals that move
between `0.x` releases. See
[`CONTRIBUTING.md`](https://github.com/sgjholt/SpecMod/blob/main/CONTRIBUTING.md)
for the exact scope of that promise.

## The stable surface

```{eval-rst}
.. automodule:: specmod.api
   :exclude-members: AmplitudeKind, Config, InternalError, InvalidInputError,
                     MissingBackendError, Motion, ResolvedConfig, SpecModError,
                     Spectrum, SpectrumPair, config_hash, load_config,
                     make_window, window_correction
.. automodule:: specmod.exceptions
```

The names excluded above are re-exports, documented once under the section
that owns them — `Spectrum` and `SpectrumPair` under [Spectra](#spectra),
`Config` and `load_config` under [Configuration](#configuration), and
`make_window` and `window_correction` under
[Transforms](#transforms-and-smoothing). `specmod.api.__all__` is the
authoritative list, and `tests/test_api_surface.py` asserts it.

Packages are documented at the path you import from: `specmod.picks.PickSet`,
not `specmod.picks.base.PickSet`.

## Getting data

```{eval-rst}
.. automodule:: specmod.datasets
.. automodule:: specmod.acquire
```

## Picks

```{eval-rst}
.. automodule:: specmod.picks
   :imported-members:
```

## Preparing waveforms

```{eval-rst}
.. automodule:: specmod.preprocess
```

## Spectra

```{eval-rst}
.. automodule:: specmod.pipeline
.. automodule:: specmod.core.spectrum
.. automodule:: specmod.core.collection
.. automodule:: specmod.core.noise
.. automodule:: specmod.core.bandwidth
.. automodule:: specmod.core.units
.. automodule:: specmod.core.scalogram
```

## Transforms and smoothing

```{eval-rst}
.. automodule:: specmod.transforms
   :imported-members:
.. automodule:: specmod.smoothing
   :imported-members:
```

## Source models

```{eval-rst}
.. automodule:: specmod.sources
   :imported-members:
```

## Fitting

```{eval-rst}
.. automodule:: specmod.fitting
   :imported-members:
.. automodule:: specmod.staged
```

## Magnitude

```{eval-rst}
.. automodule:: specmod.magnitude
.. automodule:: specmod.spreading
   :exclude-members: HOLT_2019_UTAH
```

`HOLT_2019_UTAH` is the piecewise model fitted in Holt (2019), pre-built:
`Piecewise(segments=((0.90, 43.0), (2.57, 76.0), (0.44, 136.0), (1.54, 400.0)))`.
It is excluded above because autodoc cannot format a signature for a callable
dataclass *instance* documented as module data — `inspect.signature` handles it
fine, autodoc's own formatter raises. Excluding one constant is cheaper than
working around that.

## Inversion

Needs the `inversion` extra. [Inverting for spreading and site terms](inversion.md)
shows them in use.

```{eval-rst}
.. automodule:: specmod.inversion
.. automodule:: specmod.inversion.terms
.. automodule:: specmod.inversion.solvers
.. automodule:: specmod.inversion.anchors
.. automodule:: specmod.inversion.field
.. automodule:: specmod.inversion.synthetic
.. automodule:: specmod.inversion.git
```

## Output

```{eval-rst}
.. automodule:: specmod.io
   :imported-members:
.. autodata:: specmod.io.FORMAT_VERSION
   :annotation: = 1
.. automodule:: specmod.tables
.. automodule:: specmod.plotting
   :imported-members:
```

`FORMAT_VERSION` is named explicitly because `:imported-members:` does not
reach it. Autodoc reads a constant's documentation from the `#:` comment above
its assignment, and the assignment is in `specmod.io.layout`, which is where
the format is defined — importing the name into the package carries the value
but not the comment. Documenting `io.layout` as well would give every
re-exported name in it two targets, which is the trap described at the top of
this page.

## Configuration

```{eval-rst}
.. automodule:: specmod.config
.. automodule:: specmod.utils
```
