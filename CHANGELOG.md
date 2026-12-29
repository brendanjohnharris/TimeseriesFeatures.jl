# Changelog

## Unreleased

### Added
- `TimeseriesFeatures.PPC_difference` and `TimeseriesFeatures.PLV_difference` measure phase locking from a series of phase differences.

### Changed
- A joined set or `SuperFeatureSet` without pairwise features has an element type that excludes them, so a pairwise feature cannot be assigned into it.

### Fixed
- Sets of pairwise features compare all pairs after joining or selecting features, including in sets with a broad element type.
- Pairwise sets accept `chart`, feature names and numeric return types. A single series is compared with itself and keeps its name, metadata and reference dimensions.
- `PPC` and `PLV` report when two phase series differ in length.
- Sets compute all immediate parents before the features and share parent values across levels and pairwise features.
- Custom subtypes of `AbstractSuperFeature` can share parents using `getsuper` and `getfeature`.
- Evaluating nested sets takes less time and sends less data to workers.
- Closures built by the same code can share a name when captured arrays and strings have the same type and contents. A feature and its lift by `SuperFeature` also agree.
- `FeatureSet` accepts partly filled vectors and custom feature names, and preserves broad element types for replacement.
- `filter` preserves custom feature set types.
- `map` preserves repeated features and accepts existing name conflicts.
- `reduce(vcat, FeatureSet[])` throws an `ArgumentError` for the empty reduction.
- `stack` checks cell dimensions and lookups and keeps the outer name, metadata and reference dimensions.
- `z_score` computes in at least `Float64`, including for series with a large mean.
- `firstcrossing` returns `NaN` for a `NaN` threshold, first value or value immediately before the crossing.
- `firstcrossing` accepts dates, times and periods again. It is exact for rationals and no longer loses the low digits of large integers.
- `timescale` gives seconds for fixed date steps even with TimeseriesBase 0.2. For months and years it returns whole periods and rejects fractional lags.
- `RAD` checks the delay even for short series. `RAD` and `timescale` preserve the result type when returning `NaN`.
- Type inference improved for constructing sets of super features and selecting several names from a `BitVector` of feature values.
- `BandPower` shares spectra for numerically equal sampling rates and accepts equal band edges of different types without rounding large integer edges.
- `BandPower` throws an `ArgumentError` when two bands would have the same name.

## `0.8.1`

### Fixed
- `firstcrossingacf` gave a wrong lag when the crossing fell just before lag 1, 101, 201, and so on. For an AR(1) process with coefficient 0.1 and a threshold of 0.5, it gave 5.2 instead of 0.55. `RAD(x, :τ)` and `timescale` (from TimeseriesTools) use this lag, so their results can change too.
- `firstcrossingacf` returned `nothing` when the crossing fell after the last full block of 100 lags, or when the autocorrelation at lag 1 is exactly 0. For a series that is anticorrelated at lag 1, it returned a lag for a threshold that is never reached; it now returns `nothing`.
- `firstcrossing` threw an `ArgumentError` when the values never cross the threshold, and a `BoundsError` for an empty vector; it now returns `nothing`.
- `firstcrossing` gave a wrong position when the difference between two samples did not fit their integer type. For `UInt8[200, 100]` at 150 it gave 0.679 instead of 1.5.
- `RAD(x, :τ)` and `timescale(x)` threw a `MethodError` when the autocorrelation never crossed the threshold, as for a constant series. They now return `NaN`.
- With fewer than two samples, `firstcrossingacf` now returns `nothing` and `RAD` and `timescale` return `NaN`.
- `timescale` threw for a fractional lag on a `Dates` axis. With TimeseriesBase 0.3 it now gives the time in seconds for a fixed step.

## `0.8.0`

### Changed
- **Breaking**: when two features in a new or joined (`+` or `∪`) `FeatureSet` share a name, their functions are compared, along with any parents. The first feature is kept if they are identical; otherwise an `ArgumentError` is thrown, and one of the features needs another name. An anonymous function written twice counts as two different functions. Previously, the constructors and `+` kept both features, and `∪` kept the first without comparing.
- Features of a custom type are compared with `===`, unless the type defines `TimeseriesFeatures.Features.operation` (see the `AbstractFeature` docstring).
- `𝒇 ∪ [f, g]` returns a `FeatureSet` instead of a plain vector.
- `FeatureSet(features)` copies the vector `features`, so changing the vector later does not change the set.

### Fixed
- Two different parents with the same name are each computed when used in one `SuperFeatureSet`. Previously, the features of both were computed from the first parent, giving wrong values for the second.
- A `SuperFeatureSet` of pairwise features compares all pairs. Previously, `Pearson` and `Covariance` threw a `MethodError` unless the set was made with `PairwiseSuperFeatureSet`. In a `SuperFeatureSet`, `PPC` and `PLV` treated a single series as phase differences. They now compare the series with itself and give 1.
- A parent used by features and by other parents of a `SuperFeatureSet` is computed once per time series, not once for each level.
- A `SuperPairwiseFeatureSet` computes each parent once, not twice, when a time series is compared with itself.
- Adding a feature to a set of thousands with `+` could take seconds.

## `0.7.3`

### Added
- Feature names in views and in-place broadcasts: `view(F, :sum, :)`, `@views F[:sum, 1:3]`, and `F[:sum, :] .= 0`.

### Changed
- `RAD`'s centering flag is renamed from `doAbs` to `doCentre`. The flag is positional, so calls are unaffected.

### Fixed
- `F[:sum, 3]` (one feature by name, one time series by number) threw a `MethodError` for features of a plain matrix or a vector of time series. If the stored value was a view or another wrapped array, its parent array was returned instead.
- `view(F, :, 1)[[:sum, :length]]` (several features by name, from a view of one time series) threw a `MethodError`.
- `stack(𝒇(X))` threw a `MethodError` for pairwise features of a plain matrix and, before DimensionalData 0.30, of a `DimArray`.
- `filter(f, 𝒇)`, `map(getname, 𝒇)`, and `map(SuperFeature, 𝒇)` threw a `MethodError`. They now return a `FeatureSet`, a `Vector{Symbol}`, and a `SuperFeatureSet`.
- `Feature(mean)` and `FeatureSet([sum, length])` threw a `MethodError`, although the name, description, and keywords are documented as optional.
- The printed tree of a `SuperFeatureSet` could show an extra level for identical parents built separately, and drew some branches as the last when another followed.
- The README examples for a shared z-score and for worker processes threw a `MethodError`.

### Compat
- DimensionalData 0.26 to 0.30.

## `0.7.2`

### Changed
- `DSP` and `Associations` are now loaded through native package extensions rather than `Requires.jl`, which is no longer a dependency. Both extensions precompile, where the `Requires`-loaded code could not, and `DSP` gains a compat bound of `0.7, 0.8`.
- Features provided by an extension (`Analytic_Signal`, `PPC`, `BandPower`, `MI_Kraskov_NN_20` and friends) now always exist as bindings, and raise an informative error when called without their package loaded rather than being undefined.

## `0.7.1`

### Added
- `BandPower(edges; fs, name, psd)` (requires DSP.jl): a `SuperFeatureSet` of power in each successive frequency band, sharing one power-spectral-density estimate across bands. Feature and super names carry `fs`, so sets differing in `fs` keep their own spectra when combined.
- `bandpower(p, lo, hi)`, integrating a periodogram over the half-open band `[lo, hi)`.

### Fixed
- Keyword constructors `FeatureSet(; methods, names, descriptions, keywords)` and `SuperFeatureSet(; features, names, descriptions, keywords, super)` passed `keywords` and `descriptions` to each other's slots.

## `0.7.0`

### Added
- **Breaking**: MoreMaps.jl threading backend; `chart` keyword on feature-set evaluation selects sequential/threaded/distributed/Dagger execution and progress logging.
- The default `Chart` is `Sequential()`, so unlike earlier versions, multithreading is now opt-in via `chart = Chart(Threaded())`.

### Changed
- `LabelledFeatureArray` API: `(F, 𝒇; x = X)` → `(X, F, 𝒇)`.
- `SuperFeatureSet` accepts any `AbstractVector{<:AbstractFeature}` and lifts via `SuperFeature.()`.
- Reworked `FeatureSet` `show`.

### Fixed
- `+`/`\`/`∩`/`∪` when mixing `FeatureSet` and `SuperFeatureSet`.
- `FeatureArray` rebuild via `stack` on Julia 1.12.

## v0.6.1 — 2025-03-05

### Added
- `CR_RAD_raw` (uncentred RAD variant); both now call `RAD(x, τ, doAbs)` explicitly.
- Julia 1.10 in CI matrix.

### Changed
- Tightened `FeatureArray` promote rules (PR #14, @KristofferC).
- `Feature(::Matrix)` signature tweak for Julia nightly.
- Rounding-conversion fix for Julia 1.10.

### Fixed
- `firstcrossingacf` rounding on 1.10; macOS test tolerance relaxed.

### Dependencies
- `codecov/codecov-action` 4 → 5.

## v0.6.0 — 2024-12-16

**Breaking.** Type-stability overhaul (closes #10).

### Added
- `Identity` feature exported from `Features`.
- Parametric `Feature{F}` (method as type parameter).
- Parametric `SuperFeature{F,G}` storing `feature::F` and `super::G`; `SuperFeature(feature, super; merge)` constructor.
- `SuperPairwiseFeature` alias and `PairwiseSuperFeatureSet` constructor.
- `maybe_autocor` / `maybe_pacf` / `maybe_median` stubs in `src/StatsBase.jl`, filled in by `StatsBaseExt`.
- Tuple input `NTuple{2, AbstractVector{<:Number}}` for pairwise features.
- `return_type` argument on pairwise feature-set calls.

### Changed (breaking)
- `FeatureArray` strongly typed; feature dim is now a custom `FeatDim` (`@dim Feat FeatDim "Feature"`), replacing `Dim{:feature}`. `getdim`/`setdim` exports dropped.
- `(::Feature)(::AbstractArray)` uses `eachslice(X; dims=2:ndims(X), drop)` instead of `mapslices`.
- `==` on features replaced by `Base.isequal`.
- `MultivariateFeatures` module removed (subsumed by `PairwiseFeature` paths).
- `StatsBaseExt` is now a proper extension module; autocorrelation/RAD feature definitions moved into `src/StatsBase.jl`.
- New `TimeseriesToolsExt` extension; `TimeseriesTools` added as weak dep (paired with `StatsBase`).
- `Pearson` / `Covariance` use `cor(collect(x), collect(y))` for `AbstractVector` compatibility.

### Fixed
- Multithreaded progress logging in `SuperFeatureSet`.
- Numerous type-instability hotspots in `FeatureArray` construction and feature evaluation.

## v0.5.3 — 2024-12-10

### Fixed
- Multithreaded progress logging.

## v0.5.2 — 2024-12-10

### Added
- `Base.sum` on `Feature` / `FeatureSet`.

### Fixed
- Various `SuperFeatures` evaluation paths surfaced by the new test runner.

## v0.5.1 — 2024-12-10

### Added
- TestItemRunner.jl integration (`@testitem`, `@run_package_tests`).

## v0.5.0 — 2024-12-10

### Added (breaking)
- Julia 1.9 package extensions replace `Requires.jl`: `StatsBaseExt`, `TimeseriesToolsExt` (plus `AssociationsExt` from v0.4.4).
- `src/StatsBase.jl` holds feature definitions; `maybe_*` stubs activate when StatsBase is loaded.
- `Identity` super feature.
- `SuperFeatureSet` redefined as `const SuperFeatureSet = FeatureSet{<:AbstractSuperFeature}`.

### Changed (breaking)
- `FeatureSet` arithmetic (`+`/`\`/`∩`/`∪`) generalised over `AbstractFeatureSet` with `promote_rule`/`convert` lifting `Feature` → `SuperFeature`; mixed feature/feature-set ops supported.
- `getindex(𝒇::AbstractFeatureSet, I)` returns a `SuperFeatureSet` for non-scalar `I`.

### Fixed
- Eltype promotion mixing `Feature` and `SuperFeature`.

## v0.4.4 — 2024-11-05

### Changed
- CausalityTools → Associations migration; `MI_Lord_NN_20` now uses `Associations.mutualinfo(LordEstimator(k=20), …)`. `Associations = "4"` in compat.

## v0.4.3 — 2024-08-19

### Fixed
- DimensionalData `name` behaviour change.
- Multithreading correctness for `SuperFeatures` (multithread CI tests disabled while validating).
- `dimconstructor` on `FeatDim` returns `FeatureArray` (not plain `DimArray`).

## v0.4.2 — 2024-08-13

### Changed
- DimensionalData compat → v0.28.

## v0.4.1 — 2024-06-19

### Changed
- DimensionalData compat → v0.29.
- Exploratory Distances.jl integration.

### Dependencies
- `actions/checkout` 3 → 4; `julia-actions/setup-julia` 1 → 2; `codecov/codecov-action` 3 → 4.

## v0.4.0 — 2024-01-22

### Added
- `FeatureSet` set operations (`+`/`\`/`∩`/`∪`) with consistent naming.
- `(::Feature)(::AbstractArray)` dispatch for vectors-of-vectors and arbitrary-dim arrays.

### Fixed
- Multidimensional array support.
- `DimArray` indexing/construction matches plain `Array`.
- `rebuild` when dims are `nothing`.

## v0.3.0 — 2024-01-22

### Added
- Tests for `PairwiseFeatures` and `MultivariateFeatures`.
- `MultivariateFeature` constructor returns a `Feature`.

## v0.2.0 — 2024-01-22

First substantive release after v0.1.0.

### Added
- `PairwiseFeatures`: `AbstractPairwiseFeature`, `PairwiseFeature`, `SPI` alias, `PairwiseFeatureSet`, `SPISet`; built-in `Pearson`, `Covariance`; composes with `Super`.
- `MultivariateFeatures`: `MultivariateFeature`, `MultivariateFeatureSet`, `PairwiseOrMultivariate`; built-in `Covariance_svd`, `Pearson_svd`.
- `StatsBaseExt`: rewritten from old `src/Autocorrelations.jl`; adds `ACF`, `AC`, `PACF`, `Partial_AC`, `firstcrossing`, `firstcrossingacf`, `RAD`, `CR_RAD`.
- `CausalityToolsExt`: `MI_Lord_NN_20` (Lord nearest-neighbour mutual info).
- `DSPExt`: `Analytic_Signal`, `Analytic_Phase`, `Analytic_Amplitude`; `pairwisephaseconsistency` (Vinck 2010, threaded); `phaselockingvalue`; built-ins `PPC`, `PPC_Analytic_Phase`, `PLV`, `PLV_Analytic_Phase`.
- `.JuliaFormatter.toml`, `dependabot.yml`, `Register.yml`, `test/Project.toml`.

### Removed
- `src/Autocorrelations.jl`, `src/Pairwise.jl` placeholder.

### Changed
- Top-level `__init__` `@require`s `StatsBase`, `CausalityTools`, `DSP`.
- `FeatureArrays` and `SuperFeatures` heavily refactored.

## v0.1.0 — 2023-10-25

### Added
- Zenodo DOI badge.

## v0.0.1 — 2023-10-25

Initial release, forked from Catch22.jl and split via PkgTemplates.

### Added
- `Features`, `FeatureSets`, `FeatureArrays`, `SuperFeatures`.
- `Autocorrelations` (loaded via Requires from StatsBase): `ACF`, `ac`, `PACF`, `partial_ac`, `firstcrossing`.
- `zᶠ` z-score feature.
- Docs scaffold; CI / CompatHelper / TagBot workflows.
