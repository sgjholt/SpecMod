# Changelog

<!-- The 0.2.0 heading below is edited by hand, and is the only entry that is.
release-please generated `compare/v0.1.1...v0.2.0`, which 404s: 0.1.1 predates
this repository's tagging and was never tagged, so there is nothing at that
ref. It is preserved on the frozen `master` branch instead, and comparing
against that branch is the same diff under a name that resolves. Only the first
release could have this problem — every later one has a real predecessor tag —
so leave subsequent headings as generated. release-please only prepends to this
file, so this edit survives. -->

## [0.9.0](https://github.com/sgjholt/SpecMod/compare/v0.8.1...v0.9.0) (2027-01-02)


### ⚠ BREAKING CHANGES

* **config:** a configuration that sets a setting in sections.UNREAD to a non-default value no longer loads, and one that set assert_bandwidths or a [windows] value now changes the result. docs/upgrading.md lists both.

### Features

* **acquire:** fetch a whole catalogue, with each hypocentre taken from the catalogue ([8a2a617](https://github.com/sgjholt/SpecMod/commit/8a2a61771f4c9a1f217ef5ab8223c4bd122c1e26))
* **config:** apply the three-band SNR gate, read [windows], and refuse settings nothing reads ([11dee2f](https://github.com/sgjholt/SpecMod/commit/11dee2f88e64baf3e1209da3ecf827225c6b1866))
* **config:** choose how the band gate measures SNR, and time arrivals over their own distance ([1114a98](https://github.com/sgjholt/SpecMod/commit/1114a98f59d61812eff0a89191a7cb52702c5e8b))
* **inversion:** bootstrap error bars, node diagnostics and an ML anchor ([513fc16](https://github.com/sgjholt/SpecMod/commit/513fc166ad5fcd4ce0606ab5e5b533c01c092fb7))
* **inversion:** choose the misfit and the algorithm separately ([0ef7fad](https://github.com/sgjholt/SpecMod/commit/0ef7faddbf5f62fe180074db81849a350fd816ee))
* **inversion:** curvature and integral smoothing by default; site terms per group ([3510702](https://github.com/sgjholt/SpecMod/commit/3510702a33984a5b9b2ff6c6479f918ad97453d0))
* **inversion:** fields along ray paths, kriging and a matrix-free solve ([928caa4](https://github.com/sgjholt/SpecMod/commit/928caa430a82ae95d5dfa2ef3a130f53a749eeb2))
* **inversion:** fixed Mw, reference-distance rule and per-event fit band ([e048382](https://github.com/sgjholt/SpecMod/commit/e048382c1a97c83000b3a4281eeb0c556cd65752))
* **inversion:** generalised inversion for source, path and site spectra ([bb99faf](https://github.com/sgjholt/SpecMod/commit/bb99faf09f284605af26abb71c154469a5740f62))
* **inversion:** geodesic ray paths, and the local and regional plateau work ([9855c69](https://github.com/sgjholt/SpecMod/commit/9855c6982d5cdc51f3215e4e51ed77c83e20340c))
* **inversion:** integral smoothing, and the penalty stated exactly ([0a96120](https://github.com/sgjholt/SpecMod/commit/0a96120926e0038bf663bf79f0fe2729d0b5af1d))
* **inversion:** keep a limited number of events per cell ([d235e3a](https://github.com/sgjholt/SpecMod/commit/d235e3aa40e6e570de9bce9c115db7e05d205bc3))
* **inversion:** least squares from term functions, and the plateau inversion ([afb06a0](https://github.com/sgjholt/SpecMod/commit/afb06a0b536339cad3f2e74d6170813ef11d9f68))
* **inversion:** plateau inversion for local and regional networks ([61bd5dc](https://github.com/sgjholt/SpecMod/commit/61bd5dc7dfc2487ce702a48f5c3bfc7f85c0f51f))
* **inversion:** project coordinates with pyproj; Voronoi cells in km ([3f4741e](https://github.com/sgjholt/SpecMod/commit/3f4741e1c62eb100e78b90d5e3406d98c185f86e))
* **inversion:** ray paths and fields in a projection ([2f1a1fb](https://github.com/sgjholt/SpecMod/commit/2f1a1fb18c156d7c315d776a045dcd9aca2b648a))
* **inversion:** smoothing pick, coverage tools, per-event K, Yellowstone check ([fb781ed](https://github.com/sgjholt/SpecMod/commit/fb781ed4ac2b704cd8c79f9777f395287871e21e))
* **inversion:** source K per event from a layered medium in fit_sources ([27dccc2](https://github.com/sgjholt/SpecMod/commit/27dccc29adbefd0c5352c90fcd308d90222c2d57))
* **magnitude:** median event Mw with its spread, station corrections, and a layered medium ([59eaafa](https://github.com/sgjholt/SpecMod/commit/59eaafa29e2474f31517f0fba55b52e93a03e4cd))
* **magnitude:** take V_S and rho at each source depth from a layered model ([39882fe](https://github.com/sgjholt/SpecMod/commit/39882fe64916a4a6f1a56a15d8c4659295268f1b))
* **preprocess:** rotate horizontals to radial and transverse by their inventory azimuths ([eca632e](https://github.com/sgjholt/SpecMod/commit/eca632e585bdf64593dbbfd7fb0f282c09e82d0d))
* **studies:** a resumable batch runner for the Magna reproduction ([191cfd5](https://github.com/sgjholt/SpecMod/commit/191cfd5f1ee48785dbdc767665ac674670a558c1))
* **studies:** compare each Magna event's Mw with the published catalogue ([ecbe83f](https://github.com/sgjholt/SpecMod/commit/ecbe83f8442337274fdb9b15d0e22a918b532dd2))


### Bug Fixes

* **inversion:** corner frequencies that fit, and say when the band does not resolve them ([16dd57a](https://github.com/sgjholt/SpecMod/commit/16dd57ac14ef70c409e1cda75d9943666058559c))
* **preprocess:** keep ObsPy's duplicate-epoch warning out of the rotation ([a513dce](https://github.com/sgjholt/SpecMod/commit/a513dce3afd1a470d1b6d99448ece92b67b3c4a6))


### Code Refactoring

* **vendor:** give the qiinv DFT result an explicit complex dtype ([1733d46](https://github.com/sgjholt/SpecMod/commit/1733d46781185f907e43cc958b105d8e9a2ed629))


### Documentation

* **core:** reword the separable-pieces bullet in the collection docstring ([3722552](https://github.com/sgjholt/SpecMod/commit/3722552f4edfdc28bc0a2bc56652889465377d9d))
* **core:** say band selection in the collection docstring ([ef7e92b](https://github.com/sgjholt/SpecMod/commit/ef7e92bdd850c11909e66b963014d788853ef5e9))
* cut narrative and history from the guides, docstrings and comments ([71af9a2](https://github.com/sgjholt/SpecMod/commit/71af9a2d894ea021e62574639addf1952c1f268c))
* each section reads on its own, without internal shorthand ([73fbce3](https://github.com/sgjholt/SpecMod/commit/73fbce381d659ec8d4de427a22ce5b9ba239ada7))
* guide to station and event Mw from a fit table ([f87c728](https://github.com/sgjholt/SpecMod/commit/f87c7287b681de5ec45ea9704d27e7d4e0392e96))
* **inversion:** chord stays the 3D default; surface paths for Lg ([aac351b](https://github.com/sgjholt/SpecMod/commit/aac351b0695afc913557b87127698f75c9fa3818))
* **inversion:** repair the Yellowstone reference hash table ([7df8ef7](https://github.com/sgjholt/SpecMod/commit/7df8ef76d9ec0f6315f65058ce0590350f8e2fd8))
* **inversion:** state the weights behind the integral picks ([9332aa4](https://github.com/sgjholt/SpecMod/commit/9332aa4aa832e5ca8e232fc13cd525e3a94b5c1d))
* **inversion:** write the moment conversion out instead of K ([d5670c5](https://github.com/sgjholt/SpecMod/commit/d5670c54fea0749fb5b29b79e70d5e0ab8fdfaa5))
* link to the section that explains a term instead of shorthand ([9da9c5a](https://github.com/sgjholt/SpecMod/commit/9da9c5afc21779314575fbb2811d8fa18f09b5ab))
* make each section read on its own, linking terms to where they are defined ([b8c2414](https://github.com/sgjholt/SpecMod/commit/b8c24142d7d5f89195bf0e6637dba73c02c0e3f2))
* plain wording in the Magna notebook, plan and study files ([8d31948](https://github.com/sgjholt/SpecMod/commit/8d319487b8262fd8c487727ec166bc1e5b1d3098))
* **plan:** check the Magna plan against the manuscript ([963a2ae](https://github.com/sgjholt/SpecMod/commit/963a2aeb0dd723c4f7e669c97cbf86586ce0109c))
* **plan:** fold in what the R1 manuscript settles about the Magna run ([0122524](https://github.com/sgjholt/SpecMod/commit/0122524a28c5047a18a5bf05ff551a3ce5829f52))
* **plan:** mark the Magna gaps the open PRs close ([044089b](https://github.com/sgjholt/SpecMod/commit/044089bb4640898a99d14cf38365edf7e4424257))
* **plan:** plan the Magna reproduction run, and record the gaps it found ([8397758](https://github.com/sgjholt/SpecMod/commit/8397758f7d40f53fb941e3f16f8bfdc156ae39d3))
* **plan:** plan the Magna stages against the committed reference files ([5abaad2](https://github.com/sgjholt/SpecMod/commit/5abaad26c0c698849382182068f63afc504700c9))
* **plan:** point the Magna plan at [#61](https://github.com/sgjholt/SpecMod/issues/61) now that it holds the rotation ([d4d54b7](https://github.com/sgjholt/SpecMod/commit/d4d54b775c5011fa27afc24ef7f7ff3b40ca2f16))
* **plan:** use the transverse only, fetch the horizontals, and record the rotation gap ([df2f6bc](https://github.com/sgjholt/SpecMod/commit/df2f6bc1b56e9cf583b4d0d6704176319cea4692))
* **roadmap:** list the merged, unreleased 0.9.0 work as in progress ([4ca0796](https://github.com/sgjholt/SpecMod/commit/4ca07967037c85ce34706c4e8abc5fa7bb747484))

## [0.8.1](https://github.com/sgjholt/SpecMod/compare/v0.8.0...v0.8.1) (2026-11-26)


### Documentation

* **roadmap:** file the fit-constraint work as shipped in v0.8.0 ([b56f30f](https://github.com/sgjholt/SpecMod/commit/b56f30f4f4ba729bdc21f370ee2670c74ee8bf2c))

## [0.8.0](https://github.com/sgjholt/SpecMod/compare/v0.7.0...v0.8.0) (2026-11-14)

<!-- Two Bug Fixes and Documentation lines below are corrected by hand.
release-please dropped b211e2c, the `fit_event(quiet=False)` fix: a code span
in its message body held nested parentheses, and the parser rejected the
whole commit ("unexpected token '(' at 4:40"). Its line is added. The roadmap
entry was listed twice, once for e364939 and again for d44bebb, the merge
commit of #54; the entry kept points at the commit. The GitHub Release for
v0.8.0 carries the generated text. release-please only prepends to this file,
so the edit survives. -->

### ⚠ BREAKING CHANGES

* **fitting:** `pass_fitting` is False for a fit whose parameter finishes within 1% of a bound, not only for one exactly on it or whose `stderr` reaches it. With the shipped bounds nothing changes on PNR. With narrower bounds, pinned fits that used to pass now fail and are excluded from `fit_event` unless `ChannelSelection(require_pass=False)` is passed. `fit_spectra(bound_tolerance=None)` is no longer accepted. See docs/upgrading.md, From 0.7 to 0.8.

### Features

* **fitting:** fail a fit that finishes against a bound ([11a2889](https://github.com/sgjholt/SpecMod/commit/11a2889d2f6785b581bbcc5ef916277c83e21dfa))
* **fitting:** warn when a fit comes to rest against a bound ([31dea5b](https://github.com/sgjholt/SpecMod/commit/31dea5bb33a7cf980e1b8479d5aaa57ff7aaf771))
* **plotting:** draw the misfit around a fit, as a slice or a profile ([f9ea169](https://github.com/sgjholt/SpecMod/commit/f9ea169feee7164a1867422740b43c71defc9a34))


### Bug Fixes

* **fitting:** start llpsp at the plateau the model implies, not at the peak ([4639b7d](https://github.com/sgjholt/SpecMod/commit/4639b7d2e9fae59a2b1c6439fa7b6d05b7a8556a))
* **pipeline:** refuse two traces with one id instead of dropping one ([2c7c9fa](https://github.com/sgjholt/SpecMod/commit/2c7c9faa55d3c4afdb2e85a2c74b59695ef01126))
* **preprocess:** pair get_noise_s with its signal stream strictly ([5eefba0](https://github.com/sgjholt/SpecMod/commit/5eefba02fb0a898452bc06c0647ebed852f3d287))
* **preprocess:** refine a window of raw counts without overflowing ([c0ee5d4](https://github.com/sgjholt/SpecMod/commit/c0ee5d4f47f9fa85d873d260352305f027556e9b))
* **staged:** leave stdout alone when fit_event is not quiet ([b211e2c](https://github.com/sgjholt/SpecMod/commit/b211e2cdf3281ec1364d21b373eae13b9fc8c57d))
* **utils:** draw each waveform sample at its own time in plot_traces ([d4cd5b3](https://github.com/sgjholt/SpecMod/commit/d4cd5b397b0d935fec0a786fa829abbe0dfaf9a6))


### Documentation

* **datasets:** keep reading pre-0.7 directory names until 1.0, not 0.8 ([4101f4b](https://github.com/sgjholt/SpecMod/commit/4101f4bf51415f43ae3a709c140ccd1f7a9ecd46))
* **pipeline:** describe what the code does, not what it used to do ([d16eecd](https://github.com/sgjholt/SpecMod/commit/d16eecd3ac09803201e9228cddfa5bbda2167d2d))
* **roadmap:** file the colon-free names as shipped in v0.7.0 ([e364939](https://github.com/sgjholt/SpecMod/commit/e3649393ea013fc2208cd8634a8c02a035f09f66))

## [0.7.0](https://github.com/sgjholt/SpecMod/compare/v0.6.0...v0.7.0) (2026-11-08)


### ⚠ BREAKING CHANGES

* **datasets:** event directories, waveform files and pick files are named in ISO 8601 basic format (`20190826T073047.000000Z`) instead of extended format (`2019-08-26T07:30:47.000000Z`), and `specmod fetch` writes the new names. Run `specmod migrate-names <dir>` on data fetched before 0.7; `Event.directory()` reads the old names with a DeprecationWarning until 0.8. Code that built a path from `Event.origin` or `SpectrumSet.event` should call `specmod.datasets.path_name` on it. See docs/upgrading.md, From 0.6 to 0.7.

### Features

* **datasets:** name times on disk without colons, and migrate existing data ([52168de](https://github.com/sgjholt/SpecMod/commit/52168dea5cd9ffd8ff16dd9dd70996824c0bbb93))


### Code Refactoring

* **config:** narrow the default_factory sentinel instead of suppressing mypy ([961da50](https://github.com/sgjholt/SpecMod/commit/961da50c28aa8ba785879a2b2287c219f64ec216))


### Documentation

* **roadmap:** file the default change and the config pin as shipped in v0.6.0 ([92eff1a](https://github.com/sgjholt/SpecMod/commit/92eff1af91dceea5ee65da5a55b460c026cb75de))

## [0.6.0](https://github.com/sgjholt/SpecMod/compare/v0.5.0...v0.6.0) (2026-09-27)

<!-- One Documentation line below was removed by hand, the third edit in this
file. release-please listed the roadmap entry twice: once for 9f35727, the
commit, and again for ed4e10c, the merge commit of #48, whose body repeated the
commit's subject and so parsed as a second commit. The entry kept points at the
commit itself. release-please only prepends to this file, so the edit
survives. -->

### ⚠ BREAKING CHANGES

* **config:** default to FFT with Konno-Ohmachi smoothing

### Features

* **config:** default to FFT with Konno-Ohmachi smoothing ([1081364](https://github.com/sgjholt/SpecMod/commit/108136484a55ea5cc6c3490ced0fc8cdaf0052b5))
* **config:** hold a configuration across an ambient read, and pin the goldens ([71a4e9c](https://github.com/sgjholt/SpecMod/commit/71a4e9c68c60c7ded332b6e2cdecd8da7c0b7a99))


### Documentation

* **fitting:** say what the fit reads, and document it as a modelling choice ([33975ed](https://github.com/sgjholt/SpecMod/commit/33975ed1042e7374e7750c46aa879e666cf0296a))
* **roadmap:** file the station selection as shipped in v0.5.0 ([9f35727](https://github.com/sgjholt/SpecMod/commit/9f357276a6e6a7fd4694cd5107405b4d53f12f44))

## [0.5.0](https://github.com/sgjholt/SpecMod/compare/v0.4.0...v0.5.0) (2026-09-19)

<!-- The `acquire` entries below are edited by hand, and are the second entry
in this file that is. The work shipped in 2af57e8, the squash merge of #45,
whose subject is not a Conventional Commit — release-please could not parse it
("unexpected token ' ' at 1:5") and generated nothing for it. What it did
generate was the later commit that restored the record, which is documentation
describing the change rather than the change. These name the change and point
at the commit that carries it. release-please only prepends to this file, so
the edit survives. -->

### Features

* **acquire:** rank co-sited instruments with `channel_priorities` and
  `location_priorities`, so a station carrying a broadband and an
  accelerometer contributes one record rather than two
  ([2af57e8](https://github.com/sgjholt/SpecMod/commit/2af57e8e958d474a25e34b9065f9e54d1a1a42fa))


### Bug Fixes

* **acquire:** ask for waveforms by name, so `max_radius_km` applies to the
  download and not only to the station query — FDSN dataselect takes no
  geographic parameters, so a wildcard request was unbounded
  ([2af57e8](https://github.com/sgjholt/SpecMod/commit/2af57e8e958d474a25e34b9065f9e54d1a1a42fa))
* **acquire:** cut the radius against true WGS84 distance rather than a fixed
  111.195 km per degree, which moved the boundary by up to half a percent with
  latitude; `min_radius_km` now applies on its own, and a non-positive radius
  or an inverted annulus is refused
  ([2af57e8](https://github.com/sgjholt/SpecMod/commit/2af57e8e958d474a25e34b9065f9e54d1a1a42fa))


### Documentation

* **acquire:** upgrading notes for the station selection, and for the
  `[smoothing] method` behaviour change in 0.4.0 ([b460d19](https://github.com/sgjholt/SpecMod/commit/b460d1922c21822a81b6aeb06aa6d5f7193d92e1))
* **roadmap:** file v0.4.0 as shipped, and the acquire work as merged ([e113abb](https://github.com/sgjholt/SpecMod/commit/e113abb97d80737a2c4a791a6543d945bdb7ba9c))

## [0.4.0](https://github.com/sgjholt/SpecMod/compare/v0.3.0...v0.4.0) (2026-09-16)


### Features

* **smoothing:** wire [smoothing] method up, and add three more methods ([fff3ab1](https://github.com/sgjholt/SpecMod/commit/fff3ab1ef01a7f4d942fd776821d0418a0642a55))


### Bug Fixes

* **config:** refuse a [smoothing] method the pipeline does not apply ([1f18c68](https://github.com/sgjholt/SpecMod/commit/1f18c68a71794c2b1612a7cf0feedcfef39b625b))
* **test:** compare the roadmap against the published minor, not the proposed one ([1e34b4e](https://github.com/sgjholt/SpecMod/commit/1e34b4e5ab2bdef5d65f6fc0d620a42b9c3891eb))
* **tools:** call the preprocess API that 0.3.0 left behind ([8501c8e](https://github.com/sgjholt/SpecMod/commit/8501c8ed618e5d652b9eeffc36893115a58fd7d5))


### Documentation

* keep the reasoning out of the docstrings, in comments where it belongs ([2684ec9](https://github.com/sgjholt/SpecMod/commit/2684ec923c8dcf59e882b2d11e9dc11ccbcf3766))
* say what tagging the frozen commit does and does not trigger ([2273219](https://github.com/sgjholt/SpecMod/commit/2273219e2a78ac1c1562118c2a1b3bce4df597dd))
* state what the smoothers are, not how they were arrived at ([4c97491](https://github.com/sgjholt/SpecMod/commit/4c97491d50aba5a1468304072ab3c6ed2904f2e0))
* the 0.3.0 work shipped a week ago, so stop calling it unreleased ([e2aaced](https://github.com/sgjholt/SpecMod/commit/e2aaced546a247b2c5967f01586c19928bcfe297))
* v0.1.1 is master's tip, which is what freezing it was for ([db50972](https://github.com/sgjholt/SpecMod/commit/db509729f3b7877a20b5691dddec8a6e139fb466))

## [0.3.0](https://github.com/sgjholt/SpecMod/compare/v0.2.3...v0.3.0) (2026-09-06)


### ⚠ BREAKING CHANGES

* the tutorial page moves from `/tutorial/SpecModTutorial.html` to `/tutorial/specmod-tutorial.html`.
* the ten mutating functions in `specmod.preprocess` are renamed and now return a new stream or trace. `get_signal` is removed, and the two undated deprecation shims are gone.

### Features

* let the fitted band be capped, fixed or corrected by hand ([ba241a9](https://github.com/sgjholt/SpecMod/commit/ba241a95d94a298418b3c6f414a0026b9f310926))
* preprocess returns new streams instead of mutating ([78aabeb](https://github.com/sgjholt/SpecMod/commit/78aabeb4856eda4208787fcd53b0df77bc50bd1c))


### Bug Fixes

* give the noise and bandwidth registries a documented home ([daeb2cc](https://github.com/sgjholt/SpecMod/commit/daeb2cc43eff2869e9617e4111f281f9bd4d33bb))
* **transforms:** re-export every public name from base ([67c24c3](https://github.com/sgjholt/SpecMod/commit/67c24c3dda80f7fbc1bd51861861bde48d943eac))


### Code Refactoring

* **docs:** build the tutorial from a script too ([de846c6](https://github.com/sgjholt/SpecMod/commit/de846c6128fc7922df8e1e3c2c1c01f2b8bf95bb))
* **docs:** one notebook builder per notebook, named after it ([0175f89](https://github.com/sgjholt/SpecMod/commit/0175f890f5f92668341a17bece7149f7d8f8c6b7))
* split io and plotting into packages ([027b77f](https://github.com/sgjholt/SpecMod/commit/027b77f7d050716b7d98fc873a8a4e93098d1d68))


### Documentation

* adopt the academic theme from the branding manual ([76f0aa0](https://github.com/sgjholt/SpecMod/commit/76f0aa0a40a134eeb91b8ada04c8f5fa66243c54))
* kebab-case the tutorial notebook, snake_case its builder ([5a65b73](https://github.com/sgjholt/SpecMod/commit/5a65b7336980bf5d7163c4cad28e7c273715c0a3))
* measure the MathJax figure instead of asserting it ([cba7e01](https://github.com/sgjholt/SpecMod/commit/cba7e0116a09ba8d4565308ee8c0227d138b20cd))
* render maths with KaTeX, served from this site ([902d3fe](https://github.com/sgjholt/SpecMod/commit/902d3fec4230e6af17ea1b7a9d32d9e9c153fd8e))
* self-host the branding fonts ([c1e6f9f](https://github.com/sgjholt/SpecMod/commit/c1e6f9fe16f4ec48c5e788e6b29181c5ffc01bbf))
* the decomposition is finished ([bbb2b71](https://github.com/sgjholt/SpecMod/commit/bbb2b7189b9f98c3baa48fe907bc2c414455f5d9))

## [0.2.3](https://github.com/sgjholt/SpecMod/compare/v0.2.2...v0.2.3) (2026-09-05)


### Bug Fixes

* correct four documented equations and behaviours that the code contradicts ([821792b](https://github.com/sgjholt/SpecMod/commit/821792b66d418b9c0048d717975b5a3716c52c20))
* point the DOI badge at the concept DOI, not v0.2.0's ([11e7f7a](https://github.com/sgjholt/SpecMod/commit/11e7f7a056fc17c91b22c1dc9d834f19b8b6dbe3))


### Documentation

* an upgrade guide, and a table of contents with a shape ([4f35388](https://github.com/sgjholt/SpecMod/commit/4f353885cfd0768edeac225d7db4672a20c9120e))
* derive the roadmap's version, and say when its entries move ([1917d43](https://github.com/sgjholt/SpecMod/commit/1917d432c6fdae1969dacb506bdac986152e40d8))
* document moment and magnitude, which the page said were absent ([026abec](https://github.com/sgjholt/SpecMod/commit/026abecb9c6ed33017b306e825a6f84db2b343e4))
* state what is true now, not what the page used to say ([b17339b](https://github.com/sgjholt/SpecMod/commit/b17339b6ad383afd936f7f2a972549b313e19906))
* the documentation 1.0 was waiting on is done ([9693334](https://github.com/sgjholt/SpecMod/commit/9693334434738ae000bf61f1908524ee983ced17))

## [0.2.2](https://github.com/sgjholt/SpecMod/compare/v0.2.1...v0.2.2) (2026-09-05)


### Bug Fixes

* ignore the tutorial output at the path it is actually written to ([ad34cc7](https://github.com/sgjholt/SpecMod/commit/ad34cc7d44208e5bd49a2d1f1277516670848dc7))


### Documentation

* publish the tutorial, executed on every build ([ccd1842](https://github.com/sgjholt/SpecMod/commit/ccd18429b9da5db875885d88269fb70686e6eaa3))

## [0.2.1](https://github.com/sgjholt/SpecMod/compare/v0.2.0...v0.2.1) (2026-08-23)


### Documentation

* add the Zenodo DOI to the README and the citation metadata ([8a89884](https://github.com/sgjholt/SpecMod/commit/8a89884f654b14bf5eb9ed8a32d10dc22d5e5fb4))
* PyPI and docs badges, and an install section for people who are not us ([d444397](https://github.com/sgjholt/SpecMod/commit/d44439762214b93fd8eef3f64745570b3b8be2b0))
* repoint the 0.2.0 changelog link, which 404s ([f1bbe31](https://github.com/sgjholt/SpecMod/commit/f1bbe3143ca3ca6dd58f584546e716d2170a790a))
* say where the code behind the publication lives ([ae7e906](https://github.com/sgjholt/SpecMod/commit/ae7e906209a87844cf2106a826be5111a6ef2036))
* turn the roadmap's stages into milestones against versions ([b933e69](https://github.com/sgjholt/SpecMod/commit/b933e69d219a54e4a7db894797a507a3bb24e31c))

## [0.2.0](https://github.com/sgjholt/SpecMod/compare/master...v0.2.0) (2026-08-23)


### ⚠ BREAKING CHANGES

* MultitaperEstimator.adaptive and TransformConfig.adaptive now default to False. Adaptive weighting collapses for off-centre transients, and a seismic arrival in a refined window is one.
* modules move to src/specmod/ and are renamed to snake_case (Spectral -> spectral, PreProcess -> preprocess, ModelGuess -> model_guess).

### Features

* **acquire:** fetch an event from FDSN into the layout datasets reads ([61c3ebc](https://github.com/sgjholt/SpecMod/commit/61c3ebce022fcc1c87ff76065390705d23ba4b0a))
* **acquire:** name the event catalogue separately from the waveform archive ([be1a00a](https://github.com/sgjholt/SpecMod/commit/be1a00a9f115aa9569565f12e639047ed7ecb695))
* add centring, which removes the position bias completely ([144db2f](https://github.com/sgjholt/SpecMod/commit/144db2f8d203af9069700794a6702f4056a736a5))
* add floors job to test workflow for minimum dependency resolution ([171e0bc](https://github.com/sgjholt/SpecMod/commit/171e0bc6a23cadd7e99d5dfa1274bf8979206d1f))
* add layered configuration with recorded provenance ([ea7a429](https://github.com/sgjholt/SpecMod/commit/ea7a4299d129d191899a75b0d6e5509d1912ae27))
* add Prieto's multitaper package as an optional backend ([7ff6639](https://github.com/sgjholt/SpecMod/commit/7ff6639382336adc1577d53e31bb48e4702845d3))
* add the pluggable transform layer and its normalisation contract ([1ba5da0](https://github.com/sgjholt/SpecMod/commit/1ba5da04aea7e6b24387e46e7031e55f58b1f20a))
* add the smoothing layer and document a multitaper transient bias ([5ace1a9](https://github.com/sgjholt/SpecMod/commit/5ace1a9f2cdc7b78b8cf5758a0a87a66891487a7))
* add variance normalisation and document what each transform does ([683b353](https://github.com/sgjholt/SpecMod/commit/683b3534cbaf9aa0e0035bab6462d8609c87c8d6))
* **api:** a stable import surface for downstream packages ([72fc3a9](https://github.com/sgjholt/SpecMod/commit/72fc3a9ee500136933d8ac7e42604d55607e985c))
* **core:** add the typed collection layer that replaces SNP and Spectra ([5b7510d](https://github.com/sgjholt/SpecMod/commit/5b7510d5ab7aa7c3f296d7fdc550b41626d4a4c8))
* **core:** make bandwidth selection a registry, and fix a wrap in the default ([9166d86](https://github.com/sgjholt/SpecMod/commit/9166d866021035f4b6a095cb1a0e0e8771ccdd15))
* **core:** name both amplitude conventions instead of implying one ([b2bef97](https://github.com/sgjholt/SpecMod/commit/b2bef9718589a998c570eddc8dd859a2c3f57e40))
* **core:** validate that record geometry is self-consistent ([2bda2a1](https://github.com/sgjholt/SpecMod/commit/2bda2a1200d640c8715995177a063c12a601fb83))
* **datasets:** load published datasets through pooch, pinned by hash ([70735a8](https://github.com/sgjholt/SpecMod/commit/70735a83b078db7fbb79676cea5b12ea7bfb0610))
* **datasets:** name the event layout once, and fix what the move missed ([67a0aa6](https://github.com/sgjholt/SpecMod/commit/67a0aa6808c0007d9bd18b04bbdd51dd417ccbdf))
* **distance:** make the source-to-site distance a registry, and read it ([782760c](https://github.com/sgjholt/SpecMod/commit/782760cbf44800b1f71711d65dcce81f3da2303d))
* **fitting:** default the model to what the configuration asks for ([3a208e6](https://github.com/sgjholt/SpecMod/commit/3a208e65a19e99ee0675ca20fb9e2665c5cf7b63))
* **io:** HDF5 for arrays, Parquet for tables, and no pickle anywhere ([b95a858](https://github.com/sgjholt/SpecMod/commit/b95a858b9408c2e66f8e4b73540cf1d9146c89cc))
* **magnitude:** compute M0 and Mw, and register geometric spreading ([4796605](https://github.com/sgjholt/SpecMod/commit/47966053994c3f797b2048f19260f41ff2a3dece))
* make the package installable and importable ([30b4e89](https://github.com/sgjholt/SpecMod/commit/30b4e8974eeccde3dc3c4f0b7fbb363efbcd8be7))
* **noise:** port ROT_METHOD=1 and reduce utils.py to what has callers ([3485019](https://github.com/sgjholt/SpecMod/commit/3485019a0a1de2865d3a6b4c34baf43838b68ecc))
* **picks:** a reader registry, detected by sniffing rather than by suffix ([333b8b3](https://github.com/sgjholt/SpecMod/commit/333b8b3e4bb3d8ede4944ca7b5619e091ebaab92))
* **picks:** move to QuakeML, and stop acquire discarding the catalogue ([041af07](https://github.com/sgjholt/SpecMod/commit/041af076dbe17be426a1dd263e0fc7aeabda0915))
* **picks:** plugin readers, and a CSV reader you configure yourself ([d00bb5f](https://github.com/sgjholt/SpecMod/commit/d00bb5feda0d3264e3b213997e5f2eaccf668f7f))
* **picks:** resolve arrivals to sensors instead of matching strings ([e16ea23](https://github.com/sgjholt/SpecMod/commit/e16ea231545a50de47e170e8e1558f010c4f2f49))
* **pipeline:** waveforms to SpectrumSet with no legacy object in between ([b9a30fd](https://github.com/sgjholt/SpecMod/commit/b9a30fda5bb4a642e48b6ea5a9bdb9c25441117d))
* **release:** release-please, and PyPI publishing in the same workflow ([47fe5e4](https://github.com/sgjholt/SpecMod/commit/47fe5e42f4b1dcbc55e2a8b788916579dccf870d))
* restore the three capabilities that went with the legacy containers ([abcdb96](https://github.com/sgjholt/SpecMod/commit/abcdb9687930cdc3b5f933d8ee812b16b1e60aef))
* **sources:** connect config.model.source to something, at last ([99da9a4](https://github.com/sgjholt/SpecMod/commit/99da9a4265b6cceaf5e7766417cbb2510ba97ccd))
* **spectral:** convert the legacy container to a SpectrumSet ([0b47b3d](https://github.com/sgjholt/SpecMod/commit/0b47b3d7def76bd91a18134b00789cf1f05942d3))
* **spectral:** run the legacy pipeline on the rewritten estimators ([bdec9ff](https://github.com/sgjholt/SpecMod/commit/bdec9ff473e71312ac39441a95082b8c9bae8232))
* **staged:** the two-stage event fit, with selection after quality control ([0702ba7](https://github.com/sgjholt/SpecMod/commit/0702ba719928f06108c5c5066df6e25aaeade091))
* **tools:** generate the measured tables in the docs, and move CLIs to click ([ad2ad8a](https://github.com/sgjholt/SpecMod/commit/ad2ad8ad996ec35c611b6f77904f0c9d05373129))
* **transforms:** add n_fft padding strategies, and document what padding does ([50d3812](https://github.com/sgjholt/SpecMod/commit/50d3812e5bcac21bc7341c72daa759549ce525ec))
* **transforms:** add quadratic multitaper, vendored from Prieto ([3a20470](https://github.com/sgjholt/SpecMod/commit/3a204704cd882201de53fe11304f56e769975381))
* **transforms:** add the continuous wavelet transform and scalogram QC ([47bb5a9](https://github.com/sgjholt/SpecMod/commit/47bb5a9a29661ded76ce93c73b79f679b161cde2))
* **typing:** close the mypy backlog, and stub lmfit to do it ([b208773](https://github.com/sgjholt/SpecMod/commit/b2087739a3aca63a62d42da5002aa6e79254749b))
* **typing:** stub ObsPy, and annotate utils and preprocess against it ([de640cc](https://github.com/sgjholt/SpecMod/commit/de640ccf107761c6ac4e61282ddf9b4c6b87b351))


### Bug Fixes

* **ci:** keep the suite green without the multitaper extra ([4123677](https://github.com/sgjholt/SpecMod/commit/41236776eddd97208cecabea1f16c4bdfc4b5331))
* **core:** derive the binned noise from the lifted noise, not beside it ([b2adc0b](https://github.com/sgjholt/SpecMod/commit/b2adc0b5c77d41511493dbb808a8c6dc31e9452f))
* **core:** derive the fold tolerance from bin spacing, not a fixed rtol ([b5afbb7](https://github.com/sgjholt/SpecMod/commit/b5afbb714de1d991b6b4dfa5f94cf79c3c3c8db9))
* **core:** read the recorded resolution floor instead of re-deriving it ([15b8efc](https://github.com/sgjholt/SpecMod/commit/15b8efc3d94c12b65490ca50287465047424001b))
* correct commands in build and test workflows to use 'uv' instead of 'uvx' ([c8fde4f](https://github.com/sgjholt/SpecMod/commit/c8fde4f1be11a5b9865c87413b158a579b9da508))
* correct dependency floors that were unsatisfiable ([cb4e0d5](https://github.com/sgjholt/SpecMod/commit/cb4e0d50617d2fe8257ab90f9ec2ff90fc886a40))
* **datasets:** correct the PNR origin time, and source its magnitude ([d0c210b](https://github.com/sgjholt/SpecMod/commit/d0c210bd5c7c1c6a8380c90437cd58497f9e3c0a))
* **datasets:** take the PNR hypocentre from the published catalogue ([2977318](https://github.com/sgjholt/SpecMod/commit/2977318771223685114bfe2e811dce25448b6ea9))
* default multitaper adaptive weighting off, and quantify why ([628d36d](https://github.com/sgjholt/SpecMod/commit/628d36d5f2ece5c5a3c22faeecfe09e1dd9590f6))
* **deps:** raise two floors that were never installable ([41cd88d](https://github.com/sgjholt/SpecMod/commit/41cd88d13b547ef9a3b1a6076507307cdbec589c))
* **fitting:** repair write_flatfile, and stop requiring a mutable container ([80560fd](https://github.com/sgjholt/SpecMod/commit/80560fde466e855a3025d59bb3e6a43a93a8c19f))
* **fitting:** stop freezing configuration at import, and stop printing ([c151425](https://github.com/sgjholt/SpecMod/commit/c151425fbaacdd4a44be5b4ea756b58fa1db0e9f))
* make the golden reference portable, and fix the lint drift ([b366f19](https://github.com/sgjholt/SpecMod/commit/b366f1934c3382f4bae354bd242b3e52546fb95c))
* make the pipeline reproducible by removing three discontinuities ([982cc9f](https://github.com/sgjholt/SpecMod/commit/982cc9f5caf9df3eb168b1f0f8de1c3ae846377b))
* **multitaper:** correct units in Thomson's adaptive weighting ([6410187](https://github.com/sgjholt/SpecMod/commit/641018763b135764cf5973de2bf443ac60d9ee16))
* **noise:** remove the fourth discontinuity, an "already touching" guard ([60c9731](https://github.com/sgjholt/SpecMod/commit/60c973158868182e4af9acc7090e970707d63c79))
* **pipeline:** reject estimator keywords instead of discarding them ([f22c523](https://github.com/sgjholt/SpecMod/commit/f22c523b3064e6f42fbad8d16c4bc2b6f41746fc))
* **preprocess:** repair the six defects the characterisation exposed ([6a869b3](https://github.com/sgjholt/SpecMod/commit/6a869b330221fca8d820590c1257bd5003244303))
* **quadratic:** guard the damping term against a zero denominator ([650a1a7](https://github.com/sgjholt/SpecMod/commit/650a1a7976885255845bc62ca6ac536aac3a3539))
* **quadratic:** renormalise adaptive weights before the curvature fit ([c03b348](https://github.com/sgjholt/SpecMod/commit/c03b3484e0a7bbc7da3877d55c27a6eb5a672d59))
* **spectral:** hand the legacy classes writable arrays ([8e8dc31](https://github.com/sgjholt/SpecMod/commit/8e8dc313055095744aa7f17c4371ba6949351283))
* **spectral:** keep the unfolded amplitude convention Omega is defined in ([2770150](https://github.com/sgjholt/SpecMod/commit/2770150c26e1d1e10c20a083ea27b2c2d168ca6b))
* **spectral:** refuse bandwidth below what the noise window resolves ([48590d1](https://github.com/sgjholt/SpecMod/commit/48590d18e321028747609c4a2e58178e290ff834))
* **spectral:** repair the domain-change path, and delete the dead band search ([b06c14c](https://github.com/sgjholt/SpecMod/commit/b06c14c43606a6c7ea1be44608d517bd862fe4a4))
* **stubs:** drop a parameter lmfit 1.2 does not have, and catch the next one ([b17d17a](https://github.com/sgjholt/SpecMod/commit/b17d17aaf8a9ae38890e4362d828a249f7934be5))
* **test:** gate the checks the pipeline's discontinuities make machine-specific ([a64bfac](https://github.com/sgjholt/SpecMod/commit/a64bfacdd7df272aef322e549c58c5314785ae7a))
* **tests:** make the default-install path checkable locally ([9ddd3e4](https://github.com/sgjholt/SpecMod/commit/9ddd3e45d6a4766dc559c3353eebec1828e81727))
* **test:** the noise divergence is hardware, not library versions ([4265e9e](https://github.com/sgjholt/SpecMod/commit/4265e9e2d99fd0ffbc193157e9c661e28672a970))
* **tools:** stop make_golden.py deleting the legacy record it cannot rebuild ([878e849](https://github.com/sgjholt/SpecMod/commit/878e849eb07c9b3f38817b296a399f5fde62ea28))
* update build workflow to use 'uvx' for metadata check and remove unnecessary steps ([52b026e](https://github.com/sgjholt/SpecMod/commit/52b026e8fdfec56b7d978d6e57b2423d3fef0338))
* update pip install command to remove --system flag ([eb20f8c](https://github.com/sgjholt/SpecMod/commit/eb20f8ce1757fedf5708dc55188875f47b3ac2c4))
* update ruff and mypy commands to use 'uv run' for execution ([d33d2aa](https://github.com/sgjholt/SpecMod/commit/d33d2aa6e6666acf11eef11bcd7a6fc043c94cc8))
* update ruff and mypy commands to use 'uvx' for execution ([5a4ba42](https://github.com/sgjholt/SpecMod/commit/5a4ba42ca59b42908a4712e9b74db1190d4855d9))
* update test workflow to ensure virtual environment is created before dependencies installation ([e70ee1a](https://github.com/sgjholt/SpecMod/commit/e70ee1a613a471dad42d21046228fd18c64b9e4a))
* update test workflow to install mypy and pytest correctly ([e5ae90a](https://github.com/sgjholt/SpecMod/commit/e5ae90a67b5f6adc23bd4afd036c71da7f9864bf))


### Performance

* **rotation:** solve the noise lift instead of searching for it ([c0f9cc8](https://github.com/sgjholt/SpecMod/commit/c0f9cc8499f2b722cc687b9c76aec5f943b97ad0))


### Code Refactoring

* **config:** delete _config_legacy.py, read the typed Config instead ([874b80a](https://github.com/sgjholt/SpecMod/commit/874b80a589660de620f7ef90354e26e697103c51))
* **config:** move the distance measure to its own [geometry] section ([5e9a366](https://github.com/sgjholt/SpecMod/commit/5e9a3661b4ca0d5cbf77d74d3c3397dbefb146ba))
* delete models.py and model_guess.py ([046bdec](https://github.com/sgjholt/SpecMod/commit/046bdeca835c3218cfdc5e76d6c520eeb5fe2c5b))
* delete spectral.py ([d43ce05](https://github.com/sgjholt/SpecMod/commit/d43ce0594a995892735b478f6d6326a1caf7c164))
* **fitting:** accept a SpectrumPair, not just the legacy Signal ([95a48ce](https://github.com/sgjholt/SpecMod/commit/95a48ce79b152ba47096088b9866c64b2daee732))
* **fitting:** split the 745-line module into a package ([a271b12](https://github.com/sgjholt/SpecMod/commit/a271b12f7ca95bcf29ca4bcab7018465f033cad7))
* **picks:** split the delimited reader from the CSV one ([91615d7](https://github.com/sgjholt/SpecMod/commit/91615d7ea692c87b20bba58bdf2e4d67e6375cab))
* **preprocess:** rename set_picks_from_pyrocko to set_picks ([4728c87](https://github.com/sgjholt/SpecMod/commit/4728c878757eb2c2911dd109e083b25dbff9b74d))
* read the golden reference through SpectrumSet ([6f228e4](https://github.com/sgjholt/SpecMod/commit/6f228e4bd1edaa5e189f6483a5889bdd79d51b8d))
* **spectral:** put SNP on SpectrumPair and delete what it duplicated ([cdedb32](https://github.com/sgjholt/SpecMod/commit/cdedb32549e97116abe757c7bd7fa4191ee79423))
* **spectral:** share the binning and rotation with core.collection ([1a969c8](https://github.com/sgjholt/SpecMod/commit/1a969c8a65a2aa05286914d011dcc580e2c53e7f))


### Documentation

* a developer guide, and one for the documentation itself ([aee252d](https://github.com/sgjholt/SpecMod/commit/aee252d8331074f8fa5cc2298940dd1286f6feb5))
* a release runbook, a roadmap, and say plainly that this is alpha ([94ae4b5](https://github.com/sgjholt/SpecMod/commit/94ae4b5b42b417b8fe254fddf921b8e3e78b2d6b))
* a Sphinx site — skeleton, API reference, and the Pages workflow ([97c001e](https://github.com/sgjholt/SpecMod/commit/97c001e8b204033270b99405b1dc394104ebfd7f))
* add a transforms walkthrough notebook and pin down the phase question ([2fbf396](https://github.com/sgjholt/SpecMod/commit/2fbf396e66a51b52827b749f0e2e8fdb7cc3af31))
* add layered configuration architecture ([a100549](https://github.com/sgjholt/SpecMod/commit/a100549c7cbb72604c69ed98beed604521432cab))
* add refactoring plan for modernization and pluggable transforms ([a02f308](https://github.com/sgjholt/SpecMod/commit/a02f308904c5f296f3cddf5db1a6668c5d6b29be))
* add specmod.datasets, pooch hosting and the Magna 2020 validation set ([2203232](https://github.com/sgjholt/SpecMod/commit/2203232621b3e45f4e8ff5b9b984ed6415b094f1))
* adopt clean-break API policy and pre-refactor preservation plan ([e05fb1d](https://github.com/sgjholt/SpecMod/commit/e05fb1df394a62eb02aaf5ccc5fe4be477d6f919))
* adopt main as trunk with master frozen as pre-refactor record ([1e70705](https://github.com/sgjholt/SpecMod/commit/1e707057db77c5afaf0a4832568787944e983697))
* assume noise rotation was on for the published run ([30a71f7](https://github.com/sgjholt/SpecMod/commit/30a71f75b7cd700ec9ded2c74acdc1a2dd7801b3))
* build the window-position note into the site ([87cd678](https://github.com/sgjholt/SpecMod/commit/87cd6784902ffba9fb0d411a0aa9d5eb88a8db15))
* correct test-data recommendation, keep fixtures in git ([83e971b](https://github.com/sgjholt/SpecMod/commit/83e971b2d1d42da87ec5cdea1fb41bdc8826c508))
* correct the multitaper transient-bias explanation ([2a86f2f](https://github.com/sgjholt/SpecMod/commit/2a86f2fefe0a5e436c3333e751cb41a62230efd2))
* derive the copyright year from the build ([b6cd31d](https://github.com/sgjholt/SpecMod/commit/b6cd31d8f7d5f1118dba6d20729b98c03e951106))
* expand refactor plan with scalogram QC, Sphinx and release automation ([cca04f7](https://github.com/sgjholt/SpecMod/commit/cca04f73a1f76ca543917885456f6c1dfa6fd38b))
* give the pick-format page a way in, and correct a stale test docstring ([527386b](https://github.com/sgjholt/SpecMod/commit/527386b0554a2216e275fd39203f7d47888c6487))
* kebab-case the page filenames, since they are URLs ([ebd838d](https://github.com/sgjholt/SpecMod/commit/ebd838d41e64f341e9b34514e6fc358ad57635c9))
* **magnitude:** the PNR catalogue value is unsourced, and probably ML ([d82c807](https://github.com/sgjholt/SpecMod/commit/d82c807efbcc5fbd1e40f8ec4a082fb19b4080c2))
* make waveform acquisition general and config-driven ([bd58652](https://github.com/sgjholt/SpecMod/commit/bd586520e2cd97c9e308ab3cc08f3d5127cf4426))
* measure what reverse-engineering pywt's normalisation actually takes ([657a4c8](https://github.com/sgjholt/SpecMod/commit/657a4c82cf172493fdc6edd5654a65bef7d64991))
* **picks:** make the new docstrings say what the code is, not how it got here ([6282bc9](https://github.com/sgjholt/SpecMod/commit/6282bc9f4bf44489eef16d79538be71e4c3f5fa3))
* **plan:** add §7.1, the work that is designed but not on the path to 1.0 ([8e46a8a](https://github.com/sgjholt/SpecMod/commit/8e46a8aa428e9da8f8fa456cec51c64dd966b796))
* **plan:** audit the enforcement claims, and correct four that were false ([8ba4a17](https://github.com/sgjholt/SpecMod/commit/8ba4a172af56e926f662eb89a7717de75b72a6f8))
* **plan:** bilinear spreading belongs in the design, but one event cannot fit it ([9ce99b7](https://github.com/sgjholt/SpecMod/commit/9ce99b78f225aaf9046536ba370f78ba017d0542))
* **plan:** close out 2b, and correct what building it disproved ([9df20c7](https://github.com/sgjholt/SpecMod/commit/9df20c73ddfca2755497ed9ce0bfb0a29d089fde))
* **plan:** ground the station/channel type in FDSN/SEED, and record what checking it found ([d0d257b](https://github.com/sgjholt/SpecMod/commit/d0d257bfa57a6b889b143bab2da85a9c255c01bf))
* **plan:** keep Magna as the calibration anchor, and say why ([73f630a](https://github.com/sgjholt/SpecMod/commit/73f630a5d101bf7f9260a9b5fdd2fda4fddebb6d))
* **plan:** record what could and could not be verified in the thesis equations ([b1090cf](https://github.com/sgjholt/SpecMod/commit/b1090cf47ce9c44e77c4db130d6afd108d3c617d))
* **plan:** separate the units hazard from the radiation-pattern coefficient ([1806ed9](https://github.com/sgjholt/SpecMod/commit/1806ed971738ceff004e162a59084e5044632839))
* **plan:** source four transform defaults from the published method ([4236e42](https://github.com/sgjholt/SpecMod/commit/4236e4271a2f25fa02d57a1613252070cf32c2df))
* **plan:** source the moment constants from the thesis, and settle both R units ([391ccc0](https://github.com/sgjholt/SpecMod/commit/391ccc0ad0602c5065a0573a4c60f9dbc17b42d5))
* **plan:** spec a pluggable pick-reader layer (§4.9) ([b1db5c0](https://github.com/sgjholt/SpecMod/commit/b1db5c04d25bf04e3634e233386c352fa8a9e1f2))
* **plan:** specify the basic Mw, and settle the spreading exponent by measurement ([32c39a8](https://github.com/sgjholt/SpecMod/commit/32c39a8307dffc7858712195d28888c60f430f18))
* **plan:** the unit of R depends on the formulation, and only calibration settles it ([fa3a4ba](https://github.com/sgjholt/SpecMod/commit/fa3a4badde12920cee60263a1722c2252c7866a9))
* publish through Read the Docs instead of GitHub Pages ([1548017](https://github.com/sgjholt/SpecMod/commit/15480172c658d8a42c22c8accd7fd9d2a41fa617))
* re-measure every figure that depended on the old hypocentre ([4b803a0](https://github.com/sgjholt/SpecMod/commit/4b803a0e30759a34b145bf163d9cee5ecddf08be))
* record fork detachment decision and post-detach checklist ([63c7c75](https://github.com/sgjholt/SpecMod/commit/63c7c75fcc59e79d759bf168312b2b58837ed013))
* record the cwt-only reproducibility residual and the PyWavelets option ([d81d8e3](https://github.com/sgjholt/SpecMod/commit/d81d8e3abe4a57f960c1d523ea1dce4eaa693f7d))
* record which parts of the multitaper package actually work ([c92e99f](https://github.com/sgjholt/SpecMod/commit/c92e99f5ada70be333ee14dc0fbfcb42d0febac4))
* record why the fit is done in the sensor's natural units ([955b005](https://github.com/sgjholt/SpecMod/commit/955b005b3fbae328966223f1d85fb2bb50ad6baf))
* redesign persistence around access patterns instead of pickle ([80b0f84](https://github.com/sgjholt/SpecMod/commit/80b0f849664c90854a4215b4dc6f264ee3048125))
* rewrite the adaptive-weighting story around the fix ([b9dabd8](https://github.com/sgjholt/SpecMod/commit/b9dabd88167ad06350782ed010ff14a8702c3959))
* rewrite the README and remove contact details ([4ecb604](https://github.com/sgjholt/SpecMod/commit/4ecb604c280f3f70f2c8f6932e274cd79f3104c4))
* say what versioned docs would actually take ([839d1b4](https://github.com/sgjholt/SpecMod/commit/839d1b428d765286abdd70a22b9d0cb123b413d8))
* scope validation to a distance-spread broadband subset ([c6f3907](https://github.com/sgjholt/SpecMod/commit/c6f3907a46223ac0092b3b8d87c4e682c1471f82))
* set up Read the Docs through the GitHub App, not a webhook ([acad354](https://github.com/sgjholt/SpecMod/commit/acad354c58232e9a74619811f81e80781d9ce85a))
* state current behaviour and its gotchas, not the change history ([3d519e0](https://github.com/sgjholt/SpecMod/commit/3d519e0a745e3ed3834eae5dc6537cbe9be40311))
* the velocity peak sits at fc for the whole omega-squared family ([9d9db66](https://github.com/sgjholt/SpecMod/commit/9d9db662d5225a9982dc36ca45d508b028e6843e))
* transcribe the published Magna workflow and its validation targets ([987a073](https://github.com/sgjholt/SpecMod/commit/987a0739633038b39c1383a5a624b02eb9be1b12))
* **tutorial:** rewrite the notebook, and fix what running it exposed ([a7ff86e](https://github.com/sgjholt/SpecMod/commit/a7ff86e4375c374d1ce1be0f76dca9625de67b34))
* **tutorial:** show the API and the fifteen lines it replaces, side by side ([49107cc](https://github.com/sgjholt/SpecMod/commit/49107ccf21dc9b80434b638ac4055e865b574dd3))
* **tutorial:** show why the fit needs many stations and two stages ([4e666f3](https://github.com/sgjholt/SpecMod/commit/4e666f387d755cdcf3d979eab0ce264f62466dd5))
* write the processing chain down as equations, and make noise models plural ([46bf00a](https://github.com/sgjholt/SpecMod/commit/46bf00aed52520911ca82e46c7e152b690c77a8b))


### Build System

* delete the ci/ workflow mirror ([5639d28](https://github.com/sgjholt/SpecMod/commit/5639d2870357419b9b13c3bfcb69515e50f7349e))
* install both hook types, and write the rules agents keep breaking ([a047218](https://github.com/sgjholt/SpecMod/commit/a04721853f2f32352d45c86a2a9631f3d90656a5))
* keep data tags out of the package version, and write the release runbook ([7420832](https://github.com/sgjholt/SpecMod/commit/742083249e7351cc344397a371ca7c42efa86de5))
* quiet the floors job, and take docs.yml's venv fix into ci/ ([88370a0](https://github.com/sgjholt/SpecMod/commit/88370a004c0e74e72c25c3788a305710295695aa))
