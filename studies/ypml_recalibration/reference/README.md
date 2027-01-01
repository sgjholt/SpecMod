# Yellowstone ML recalibration: data and published model

Amplitudes and the non-parametric ML model from
[`sgjholt/YPMLRecalibration`](https://github.com/sgjholt/YPMLRecalibration) at
commit `096cd30a3737596eb03d69f4eb6d684c413c56c3`, MIT licence (`LICENSE`
here, copied from that repository). `tests/test_inversion_ypml.py` inverts the
amplitudes with `specmod.inversion` and checks the result against the model.

| File | Contents | Source |
|---|---|---|
| `amplitudes.csv` | 7,728 rows: `Evid`, `Net`, `Sta`, `Rhyp` (km) and `halfAmpH`, the amplitude the model inverts as `log10 A`. Each value is the source's text, unchanged | the same columns of `catalogs/amplitudes/yellowstone.amps.clean.geobalanced.csv` |
| `model.json` | the regularisation weight `alpha` (21.886), the 39 distance nodes (3–180 km), `-log A0` at each node (`logA0n`), ML per event (`MLi`, 1,383), the correction per station (`Sj`, 20), and the constraints: four ML fixed to moment-tensor Mw, and `Sj` summing to zero | the same fields of `mlinversion/.model/YPML-model-MLi-4-Sj-1.json`, values unchanged |
| `YPML-model-MLi-4-Sj-1-DIST-CORR.csv` | `logA0n` at each node | `miscmeta/`, byte for byte |
| `YPML-model-MLi-4-Sj-1-STA-CORR.csv` | `Sj` per station | `miscmeta/`, byte for byte |

The model:

$$\log_{10} A_{ij} = \mathrm{logA0n}(R_{ij}) + \mathrm{ML}_i - S_j$$

with `logA0n` interpolated linearly in hypocentral distance between nodes, and
smoothing rows `alpha · DᵀD · logA0n`, `D` the first difference between
neighbouring nodes (zero last row). The inversion is one least-squares solve of
the normal equations under the constraints, by Lagrange multipliers.

| SHA-256 of the source file | Source |
|---|---|
| `af358d38ece21036d668cf89aea1d898b9800f3afd98bd50da8c40e1d631dfff` | `catalogs/amplitudes/yellowstone.amps.clean.geobalanced.csv` |
| `f457165d29e997fa55bc3c6d104fa3897ba9c90cd2fb5c20884cf2fe775535f3` | `mlinversion/.model/YPML-model-MLi-4-Sj-1.json` |
| `32645b8ced88f60acb7abf8a3942cfd401b7b52dd17ad0f44c0e9092c2d31689` | `miscmeta/YPML-model-MLi-4-Sj-1-DIST-CORR.csv` |
| `40ecd1bc89603f70c0a7c986a0532eb24b78c8c7004ebffafe172758181a2a98` | `miscmeta/YPML-model-MLi-4-Sj-1-STA-CORR.csv` |

| SHA-256 of the file here | File |
|---|---|
| `3532b23e5fcd8d576e579a19f177a3fafa546d90d62b551ce10e5bd9972df30c` | `amplitudes.csv` |
| `64444de8cfbbf323350b5ba89e4607e9bee8c572ebfcc522d8766bcd5c0833d9` | `model.json` |
