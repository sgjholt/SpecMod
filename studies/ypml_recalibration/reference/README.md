# Yellowstone ML recalibration: data and published model

Amplitudes and the non-parametric ML model from
[`sgjholt/YPMLRecalibration`](https://github.com/sgjholt/YPMLRecalibration) at
commit `096cd30a3737596eb03d69f4eb6d684c413c56c3`, MIT licence (`LICENSE`
here, copied from that repository). `tests/test_inversion_ypml.py` inverts the
amplitudes with `specmod.inversion` and checks the result against the model,
and repeats the event selection that produced them.
`../field_synthetic.py` uses the events' and stations' locations for a 2D
path-term synthetic.

| File | Contents | Source |
|---|---|---|
| `amplitudes.csv` | 7,728 rows: `Evid`, `Net`, `Sta`, `Rhyp` (km) and `halfAmpH`, the amplitude the model inverts as `log10 A`. Each value is the source's text, unchanged | the same columns of `catalogs/amplitudes/yellowstone.amps.clean.geobalanced.csv` |
| `events.csv` | 6,225 events before the selection: `Evid`, `EqLon`, `EqLat`, `EqDep` (km) and `Namps`, the event's number of amplitudes. Each value is the source's text, unchanged | the same columns of `catalogs/events/yellowstone.events.clean.csv` |
| `stations.csv` | 20 stations: `Net`, `Sta`, `SLat`, `SLon`, `SElev` (km). Each value is the source's text, unchanged; every row of a station gives the same values | the same columns of `catalogs/amplitudes/yellowstone.amps.clean.geobalanced.csv`, one row per station |
| `model.json` | the regularisation weight `alpha` (21.886), the 39 distance nodes (3–180 km), `-log A0` at each node (`logA0n`), ML per event (`MLi`, 1,383), the correction per station (`Sj`, 20), and the constraints: four ML fixed to moment-tensor Mw, four `Sj` fixed (MB.BUT −0.23, US.AHID −0.43, US.BOZ 0.17, US.BW06 −0.15), and `Sj` summing to zero | the same fields of `mlinversion/.model/YPML-model-MLi-4-Sj-5.json`, the published model, values unchanged |
| `YPML-model-MLi-4-Sj-5-DIST-CORR.csv` | `logA0n` at each node | `miscmeta/`, byte for byte |
| `YPML-model-MLi-4-Sj-5-STA-CORR.csv` | `Sj` per station | `miscmeta/`, byte for byte |

The selection (`catops/catops/geobalance.py`): a grid of 34 × 34 × 5 cells
over longitude −113.5 to −109, latitude 43.7 to 45.7 and depth 0 to 25 km,
each cell `(low, high]` on every axis; in each cell the 10 events with the
most amplitudes. Two events fall outside the grid and are kept. The 12 events
with moment tensors in the source's `catalogs/events/MTCAT.csv` are added
whatever their cell. The result is the 1,383 events in `amplitudes.csv`.

The model here is the published one, `YPML-model-MLi-4-Sj-5`; the
source's `YPML-model-MLi-4-Sj-1` is a preliminary inversion without the four
fixed station corrections, and is not copied.

The model:

$$\log_{10} A_{ij} = \mathrm{logA0n}(R_{ij}) + \mathrm{ML}_i - S_j$$

with `logA0n` interpolated linearly in hypocentral distance between nodes, and
smoothing rows `alpha · DᵀD · logA0n`, `D` the first difference between
neighbouring nodes (zero last row). The inversion is one least-squares solve of
the normal equations under the constraints, by Lagrange multipliers.

| SHA-256 of the source file | Source |
|---|---|
| `af358d38ece21036d668cf89aea1d898b9800f3afd98bd50da8c40e1d631dfff` | `catalogs/amplitudes/yellowstone.amps.clean.geobalanced.csv` |
| `6774fdcc956e51ec951158a4a5c0884712a967942b42c55cf8cf227f4f17b0f9` | `catalogs/events/yellowstone.events.clean.csv` |
| `3682f65e4f194200eb5b914df08b42a02ae294c60baf782c25f46b083ed62f55` | `mlinversion/.model/YPML-model-MLi-4-Sj-5.json` |
| `1539caefbc0bd93dab07bd8e06640695a6ac617c3f09cd6fe6f7ca71786dd0d6` | `miscmeta/YPML-model-MLi-4-Sj-5-DIST-CORR.csv` |
| `ff28aa2df8057e035ddb99e17abf42395b17773bf224cf557c32f634387ea555` | `miscmeta/YPML-model-MLi-4-Sj-5-STA-CORR.csv` |

| SHA-256 of the file here | File |
|---|---|
| `3532b23e5fcd8d576e579a19f177a3fafa546d90d62b551ce10e5bd9972df30c` | `amplitudes.csv` |
| `2e588b9c3a025065d6cc3c05c17ecb764da4a8b5fe6be7e6c789bd52bab7a21c` | `events.csv` |
| `04ab44b4e018f13b739923479b1cae332da27fd8faa242c0d5107a56d694be52` | `stations.csv` |
| `eb58a676e86f616b5aa31b18077e6ff3098400f68feeb080d575bb2ff8442fd8` | `model.json` |
| `1539caefbc0bd93dab07bd8e06640695a6ac617c3f09cd6fe6f7ca71786dd0d6` | `YPML-model-MLi-4-Sj-5-DIST-CORR.csv` |
| `ff28aa2df8057e035ddb99e17abf42395b17773bf224cf557c32f634387ea555` | `YPML-model-MLi-4-Sj-5-STA-CORR.csv` |
