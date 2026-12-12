# Magna 2020: the paper's published values

Reference values for reproducing Holt *et al.*, "Towards Robust and Routine
Determination of Mw for Small Earthquakes: Application to the 2020 Mw 5.7
Magna, Utah, Seismic Sequence" (*SRL*). The files are copied byte for byte
from the paper's working folder (`Catalogs/` and
`Electronic Supplement/Catalogs/`). They have not been edited: the CSVs keep
their Windows line endings, `StationCorrections.csv` keeps its byte-order
mark, and `CombinedCatalogFinal.csv` has no final newline.
`.pre-commit-config.yaml` excludes this folder from the hooks that rewrite
text, and `tests/test_magna_reference.py` checks every hash below.

How the plan uses them is in `docs/notes/magna-reproduction.md`.

| File | Contents | Supplement item |
|---|---|---|
| `CombinedCatalogFinal.csv` | 635 events. For `mw_direct` and for `nsc_mw_direct` (no station corrections): the mean, median, count, standard deviation and standard error of station Mw. Also the depth, origin, catalogue magnitude and type, and the two coda Mw (`UC_mw_coda`, `MC_mw_coda`, 280 events each) | the Mw catalogue (SRL3 Table S7) |
| `StationCorrections.csv` | S_j, its standard error, elevation, V_S30 and instrument type for 88 stations (57 BB, 31 SM). COY and UT01 share one row | Table S4 |
| `DistanceCorrection.csv` | log₁₀ G(R) and its standard error at 18 hypocentral-distance nodes, 1 to 400 km | Table S3 |
| `Metadata/DISTCORS.out` | The inversion's G(R) output; matches `DistanceCorrection.csv` | — |
| `Metadata/STACORS.out` | The inversion's S_j output; matches `StationCorrections.csv` | — |
| `Metadata/NODECODES.out` | Node index to distance in km | — |
| `Metadata/STACODES.out` | Station index to code, 88 rows | — |
| `Metadata/EVCODES.out` | Event index to origin time, 551 rows | — |
| `Metadata/SMOOTHINGPARS.out` | The 20 smoothing factors tried for the L-curve, 0.01 to 5.00 | — |

Facts these files settle, and which the tests pin:

- `count_mw_direct` sums to **11,226** over the 635 events. The Ω database is
  therefore one Ω per event and station that contributed to an event Mw.
- `median_mw_direct` is the reported event Mw: the paper takes the median of
  station Mw.
- Eleven events have fewer than three stations (one has one, ten have two), so
  the Mw catalogue does not apply the inversion's three-station rule.

Two things the files leave open:

- `EVCODES.out` lists **551** events, all of them in the catalogue. The
  manuscript says the inversion used 541.
- The COY/UT01 row's instrument type is **SM**. The R1 manuscript says UT01
  (broadband) was preferred where the two share a site.

| SHA-256 | File |
|---|---|
| `4a3c2026c7cb379d131db4072bc3b2c9ba26cef6f7a335b5e9243b0aeb0d7f7d` | `CombinedCatalogFinal.csv` |
| `e5f966a07e59050a9f02359a3f425fdb6268a6528bc7ae9cc35bfee68d31762f` | `DistanceCorrection.csv` |
| `6b8a8d5077c1bb5eb27cc7fc1580c018939cd36438562a251a97cabb9c7cbbdc` | `StationCorrections.csv` |
| `dcaf871a1bf8346c063b847ca391e5794f27a310bc252eb71e13e1461054e92c` | `Metadata/DISTCORS.out` |
| `42bddab71888623d33e9aab9ce27c8c51d74d7545c02de3b2b8cf76e7249b077` | `Metadata/EVCODES.out` |
| `0e4008db43e1b70c6f10c18f9d2b2b365e5003210431b5020cc8ca30279355b9` | `Metadata/NODECODES.out` |
| `78d10fce70d456759f80ad788aeb24ce3df8e9189f91abb59765ecc48a8da1ae` | `Metadata/SMOOTHINGPARS.out` |
| `daeed11def817d2a6481f1e621390fa3e6ca4384a4893a9bc5d6038a96703165` | `Metadata/STACODES.out` |
| `4365531eff1aa605903984aa7675092bb0da314c85a25131512acca420cfd661` | `Metadata/STACORS.out` |

Not copied here:

- **The Ω database itself** (`DSMDatabase.csv` in R1): it isn't in the working
  folder under that name.
- **The six `*_spectra.txt` files**: log M0 against frequency by station, plus a
  fitted curve, for six events. Their bands run 0.15–9 Hz, which looks like the
  coda method's moment-rate spectra (Figure 7b, Figure S15) rather than the
  direct method's.
- **Third-party catalogues**: the UUSS moment-tensor tables (`UtahMT.csv`,
  `MTtable_20200504-web.xlsx`), the coda-calibration parameters
  (`CCTModelParameters.csv`), and the intermediate catalogues (`mws.csv`,
  `sghmws.csv`, `magna_curated_cat.csv`, `magna_Mwcoda_upto20200417.txt`).
- **The manuscript drafts.**
