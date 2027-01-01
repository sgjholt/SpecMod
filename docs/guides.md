# Guides

What each stage does, and what the choices change.

## The pipeline, and the conventions

[How a spectrum is processed](processing.md)
: Every step from a raw waveform to a moment magnitude, with the equation it
  applies and a pointer to the code that applies it.

The conventions are stated in the sections that apply them:

[Amplitude convention](processing.md#4-amplitude-convention)
: `FAS` is the folded $2\lvert X\rvert$; `MAGNITUDE` is the unfolded
  $\lvert X\rvert$, **and that is the one $\Omega$ is defined in**. Reading a
  folded plateau as $\Omega$ puts $M_0$ out by two — 0.2 magnitude units.

[The Parseval contract](processing.md#the-parseval-contract)
: The energy relation every estimator satisfies.

[Moment and magnitude](processing.md#9-moment-and-magnitude)
: The $M_0$ and $M_w$ equations, the medium constants and where they come
  from, and the two distances and their units.

## Choices that change the answer

[Choosing a transform](choosing-a-transform.md)
: What each estimator does to your data, measured. On real windows the plateau
  moves by 7–15% between estimators, about 0.03 magnitude units, and window
  position alone reaches 0.08. The bias is systematic.

[Reading picks](pick-formats.md)
: What arrival formats are read out of the box, how to add one, and how a pick
  is matched to a trace.

## Working with data

[From a fit table to Mw](magnitudes.md)
: Station and event moment magnitude from a fit table with
  `specmod.magnitude`: constants, spreading, one value per station, outlier
  rejection, minimum stations and station corrections.

[Inverting for spreading and site terms](inversion.md)
: A model written as functions, solved under hard and soft constraints, with
  a check for what the data leave undetermined; and $\log_{10} G(R)$ and
  station corrections from the plateaus of many events.

[Publishing a dataset](releasing-data.md)
: Taking an event from an FDSN archive to a hash-pinned entry in the registry,
  so a result can be reproduced from the same bytes.

```{toctree}
:maxdepth: 2
:hidden:

processing
choosing-a-transform
pick-formats
magnitudes
inversion
releasing-data
```
