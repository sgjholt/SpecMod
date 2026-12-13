# SpecMod

A Python toolbox for processing and modelling seismic spectra: cut a window,
estimate its spectrum, decide which part of it is above the noise, and fit a
source model to that band.

:::{admonition} Alpha, pre-1.0 — pin an exact version for anything you publish
:class: warning, dropdown

- **Names and signatures move between `0.x` releases**, without a deprecation
  cycle.
- **Some numbers can move.** `specmod.config`, `specmod.core`,
  `specmod.transforms`, `specmod.picks` and `specmod.fitting` are tested
  against golden references; a fix elsewhere can change a result. The
  changelog names changes that move a published number.
- **Pin an exact version for anything you intend to publish**, and keep the
  configuration stamp every output carries.

The units conventions and the Parseval contract are pinned by tests. The
[roadmap](roadmap.md) says what has shipped and what 1.0 will mean.
:::

```python
import specmod.preprocess as pre
from specmod.pipeline import spectrum_set_from_streams
from specmod.fitting import FitSpectra

stream = pre.with_picks(stream, "event.xml")
signal = pre.s_window(stream, rafp=0.8, tafs=20)
noise = pre.get_noise_p(stream, signal)

spectra = spectrum_set_from_streams(signal, noise)
fits = FitSpectra(spectra)
fits.fit_spectra()
print(fits.table[["id", "llpsp", "fc", "ts"]])
```

## Where to go

[Getting started](getting-started.md)
: Install it, run one event end to end with the tutorial, and — if you have
  code written against `0.1` — find out what moved.

[Guides](guides.md)
: What each stage does, and the conventions: the
  amplitude convention, the Parseval contract, and the moment and magnitude
  equations.

[API reference](api.md)
: Every public object. `specmod.api` is the narrower, more stable subset to
  import from if you are building on this.

[Working on SpecMod](contributing.md)
: The roadmap, the developer guide, how this site is built, and how a merged
  commit becomes a release.

## Units

**Units are typed.** A spectrum carries its ground-motion domain and amplitude
convention as attributes; converting between them returns a new spectrum.

**Fit in the units the sensor recorded.** The model carries a motion factor,
so the plateau it reports is the displacement plateau either way.

```{toctree}
:maxdepth: 3
:hidden:

getting-started
guides
api
contributing
```
