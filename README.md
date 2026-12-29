# TimeseriesFeatures.jl

[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://brendanjohnharris.github.io/TimeseriesDocs.jl/dev/TimeseriesTools/analysis/featuresets)
[![Build Status](https://github.com/brendanjohnharris/TimeseriesFeatures.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/brendanjohnharris/TimeseriesFeatures.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/brendanjohnharris/TimeseriesFeatures.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/brendanjohnharris/TimeseriesFeatures.jl)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.10039292.svg)](https://doi.org/10.5281/zenodo.10039292)
[![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl)

A Julia package providing the core types for representing, composing, and evaluating time-series features. TimeseriesFeatures.jl functionality underpins packages such as [Catch22.jl](https://github.com/brendanjohnharris/Catch22.jl), and is built around three ideas: a `Feature` is a named function with a description and keywords; a `FeatureSet` is a collection of features that can be evaluated against one or many time series in a single call; and a `FeatureArray` is the labelled output, annotated with feature names along its first dimension (a subtype of [`AbstractDimArray`](https://github.com/rafaqz/DimensionalData.jl)).

The package also defines `SuperFeature`s for features that share a common preprocessing step (e.g. z-scoring) so that the shared computation is performed once per time series. All feature-set evaluations are dispatched through [MoreMaps.jl](https://github.com/brendanjohnharris/MoreMaps.jl), which provides configurable backends for sequential, threaded, distributed, and Dagger-based execution, as well as progress logging.

Feature sets work directly on [TimeseriesTools.jl](https://github.com/brendanjohnharris/TimeseriesTools.jl) arrays, as shown in the [classification example](https://brendanjohnharris.github.io/TimeseriesDocs.jl/dev/TimeseriesTools/analysis/features).

Below we provide a getting-started guide. See also [Building feature sets](https://brendanjohnharris.github.io/TimeseriesDocs.jl/dev/TimeseriesTools/analysis/featuresets) and the [TimeseriesFeatures.jl docstrings](https://brendanjohnharris.github.io/TimeseriesFeatures.jl/dev/).

<br>

# Usage
## Installation
```julia
using Pkg
Pkg.add("TimeseriesFeatures")
using TimeseriesFeatures
```

## Defining a feature
A `Feature` is a function annotated with a name (a `Symbol`), a description, and a vector of keyword strings. The wrapped method should accept at minimum an `AbstractVector` of numbers:
```julia
𝑓 = Feature(sum, :sum, "Sum of time-series values", ["distribution"])
𝑓(1:10)              # 55, equivalent to sum(1:10)
getname(𝑓)           # :sum
getdescription(𝑓)    # "Sum of time-series values"
getkeywords(𝑓)       # ["distribution"]
```
Features are callable like ordinary functions. When called on a `Matrix` the wrapped method is applied column-wise (each column is treated as a time series), regardless of any matrix method the underlying function might define.

## Building a feature set
A `FeatureSet` groups features so they can be evaluated together. It can be constructed from a vector of `Feature`s, or from parallel vectors of methods, names, descriptions, and keywords:
```julia
𝒇 = FeatureSet([sum, length],
               [:sum, :length],
               ["∑x¹", "∑x⁰"],
               [["distribution"], ["sampling"]])
```
`FeatureSet`s support indexing by integer, by symbol, or by a vector of symbols, returning either a single `Feature` or a sub-`FeatureSet`:
```julia
𝒇[:sum]              # the :sum Feature
𝒇[[:sum, :length]]   # a 2-feature FeatureSet
```
They also support array-style set operations: `+` (or `∪`) joins, `\` (or `setdiff`) removes, and `∩` intersects. Two features are considered equal if their names match. Features with the same name in a new or joined set have their functions compared, along with any parents: the first is kept if they are identical, and otherwise an error is thrown.

## Evaluating features
A single time series is provided as a `Vector{<:Number}`; multiple time series are stacked into the columns of a `Matrix{<:Number}` (or, more generally, into a higher-dimensional array where the first dimension indexes within a time series). For example:
```julia
𝐱 = randn(1000)        # one time series
X = randn(1000, 10)    # ten time series, one per column
```
Calling a feature set returns a `FeatureArray`:
```julia
𝐟 = 𝒇(𝐱)              # a FeatureVector of length 2
F = 𝒇(X)              # a 2×10 FeatureMatrix
```
A `FeatureArray` behaves like an `Array` but is annotated with feature names along its first dimension. Names can be retrieved with `getnames(F)` and used directly for indexing:
```julia
F[:sum]               # row of :sum values across the 10 time series
F[:sum, 3]            # :sum value for the third time series
```

## SuperFeatures: sharing preprocessing
When several features share an expensive preprocessing step — z-scoring, detrending, computing a power spectrum — it is wasteful to repeat that step for every feature. A `SuperFeature` pairs a feature with a `super` feature representing that preprocessing, and a `SuperFeatureSet` collects them. When evaluated, each unique super is computed once per time series and its result is reused across every feature that shares it:
```julia
using Statistics
μ = Feature(mean, :mean, "Mean", ["distribution"])
σ = Feature(std, :std, "Standard deviation", ["distribution"])
zᶠ = TimeseriesFeatures.zᶠ             # built-in z-score Feature
𝑓₁ = SuperFeature(μ, zᶠ; merge = true) # mean of z-scored input
𝑓₂ = SuperFeature(σ, zᶠ; merge = true) # std of z-scored input
𝒈  = SuperFeatureSet([𝑓₁, 𝑓₂])
𝒈(𝐱)  # z-score is computed once, then reused for both features
```
`SuperFeature`s can be nested. The display tree groups features by their root super. Features must not modify their input because other features share the same parent values.

## PairwiseFeatures
A `PairwiseFeature` measures a relationship between two time series. For example, `Pearson` gives their correlation.
```julia
Pearson(𝐱, randn(1000))        # scalar Pearson correlation
Pearson(X)                     # 10×10 matrix of pairwise Pearson correlations
```
Use `FeatureSet([Pearson, Covariance])` to evaluate both measures together. `SuperFeature(Covariance, zᶠ)` computes the covariance after z-scoring both series.

`PPC` and `PLV` compare two phase series in radians. With one series they compare it with itself and give 1. For phase differences, use `TimeseriesFeatures.PPC_difference` and `TimeseriesFeatures.PLV_difference`. Each gives one value per column.
```julia
δ = [0.0, π, π / 2]
TimeseriesFeatures.PPC_difference(δ) # approximately -1/3
```

<br>

# Parallelism and progress with MoreMaps.jl

Evaluating a feature set across many time series is dispatched through [MoreMaps.jl](https://github.com/brendanjohnharris/MoreMaps.jl). Pass a `chart` keyword to control the execution backend and progress reporting. The default is `Chart()`, i.e. plain sequential evaluation with no progress output; threading and progress logging are opt-in:
```julia
using MoreMaps # ] add MoreMaps
F = 𝒇(X)                                            # default: sequential, no progress
F = 𝒇(X; chart = Chart(Threaded(), ProgressLogger())) # multithreaded with ProgressLogging.jl output
```
Available backends include `Sequential()`, `Threaded()`, `Pmap()`, and `Daggermap()` (with Dagger.jl loaded); available progress loggers include `NoProgress()`, `LogLogger(n)`, `ProgressLogger()`, and `TermLogger()` (with Term.jl loaded). For example, to run distributed across worker processes with ten `@info` progress updates:
```julia
using Distributed
addprocs(4)
@everywhere using TimeseriesFeatures
F = 𝒇(X; chart = Chart(Pmap(), LogLogger(10)))
```

<br>

# Extensions

TimeseriesFeatures.jl loads optional functionality via package extensions when supporting packages are present in the active environment:

- **`StatsBase`**: autocorrelation (`AC`), partial autocorrelation (`Partial_AC`), and the rescaled auto-density (`RAD`).
- **`DSP`** — spectral and filter-based features (loaded automatically when `DSP.jl` is imported).
- **`Associations`** — information-theoretic measures from `Associations.jl` (loaded automatically when `Associations.jl` is imported).
- **`TimeseriesTools`** — interoperability with `TimeseriesTools.jl` time-series types.

<br>

# Related packages

- [PyHCTSA.jl](https://github.com/brendanjohnharris/PyHCTSA.jl): Julia wrapper for the [*pyhctsa*](https://github.com/DynamicsAndNeuralSystems/pyhctsa) feature set.
- [Catch22.jl](https://github.com/brendanjohnharris/Catch22.jl) — the 22 [*catch22*](https://github.com/DynamicsAndNeuralSystems/catch22) features wrapped as a `SuperFeatureSet` over this package.
- [CatchaMouse16.jl](https://github.com/brendanjohnharris/CatchaMouse16.jl) — the [*catchaMouse16*](https://github.com/DynamicsAndNeuralSystems/catchaMouse16) features for fMRI time-series analysis.
- [MoreMaps.jl](https://github.com/brendanjohnharris/MoreMaps.jl) — the mapping framework used to dispatch feature evaluation across backends.
- [DimensionalData.jl](https://github.com/rafaqz/DimensionalData.jl) — the labelled-array foundation that `FeatureArray` extends.
