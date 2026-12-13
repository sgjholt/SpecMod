# The Western-US velocity model

The Magna paper takes V_S and ρ in its moment equation from the Western-US
(WUS) model of Herrmann *et al.* (2011), at each event's source depth. No
version of the paper tabulates the values. `WUS.model96` holds them.

**Citation.** Herrmann, R. B., H. Benz, and C. J. Ammon (2011). Monitoring
the earthquake source process in North America, *Bull. Seismol. Soc. Am.*
**101**, 2609–2625, doi:10.1785/0120110095.

**Source.** The "Velocity Model" section of the USGS/SLU regional
moment-tensor page for the Magna mainshock, 2020-03-18 13:09:31 UTC:
<https://www.eas.slu.edu/eqc/eqc_mt/MECH.NA/MECH.NA.2020/20200318130931/HTML.REG/index.html>.
The page says this WUS model was used for the waveform synthetics and surface
wave dispersion. It was last changed on 25 April 2024 and was retrieved on
13 December 2026. The model is in the `model96` format of Herrmann's
*Computer Programs in Seismology*, which is MIT-licensed.

**Contents.** The text inside that section's `<pre>` element, byte for byte.
The trailing spaces on the layer rows are part of it, so
`.pre-commit-config.yaml` excludes this file from the hooks that rewrite text.
`H` is a layer's thickness, and the zero-thickness last row is the
half-space. Read as layer tops, the model is:

| Top (km) | V_S (m/s) | ρ (kg/m³) |
|---:|---:|---:|
| 0.0 | 2008.9 | 2215.0 |
| 1.9 | 3295.3 | 2608.9 |
| 8.0 | 3739.6 | 2781.2 |
| 21.0 | 3768.0 | 2822.3 |
| 40.0 | 4620.0 | 3276.0 |

The 635 catalogue depths run from 1.55 to 11.9 km, so the paper's events
fall in the top three layers. A depth exactly on a layer top takes the layer
below it. One event sits at 8.0 km.

**What is not verified.** This is the WUS model as SLU serves it with its
moment tensors. It has not been checked against the 2011 paper's own table,
nor against `WUS.mod` in the CPS distribution: the distribution's tarball
returned HTTP 403. The paper's own lookup code is not on Drive either, so how
it treated a depth on a layer boundary is unknown.

| SHA-256 | File |
|---|---|
| `4068bd87afed7df7974e258d118285ebe33155447df77cad1235d60455c2f013` | `WUS.model96` |
