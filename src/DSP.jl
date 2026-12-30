_needsdsp() = error("DSP.jl must be loaded to use this feature; run `using DSP`")

# Filled by DSPExt; the fallbacks are less specific, so the extension's methods win
maybe_hilbert(::Any...) = _needsdsp()
maybe_welch_pgram(::Any...; kwargs...) = _needsdsp()

Analytic_Signal = Feature(
    maybe_hilbert, :Analytic_Signal,
    "Analytic signal of the time series, from the Hilbert Transform",
    ["transform", "phase", "amplitude", "hilbert"]
)
Analytic_Phase = Feature(
    x -> x |> maybe_hilbert .|> angle, :Analytic_Phase,
    "Analytic phase of the time series, from the Hilbert Transform",
    ["transform", "phase", "hilbert"]
)
Analytic_Amplitude = Feature(
    x -> x |> maybe_hilbert .|> abs, :Analytic_Amplitude,
    "Analytic amplitude of the time series, from the Hilbert Transform",
    ["transform", "amplitude"]
)
export Analytic_Signal, Analytic_Phase, Analytic_Amplitude

function pairwisephaseconsistency(x::AbstractVector) # Eq. 14 of Vinck 2010
    N = length(x)
    Δ = zeros(N - 1)
    Threads.@threads for i in 1:(N - 1)
        δ = @views x[i] .- x[(i + 1):end]
        Δ[i] = sum(cos.(δ))
    end
    return (2 / (N * (N - 1))) * sum(Δ)
end
function pairwisephaseconsistency(x::AbstractVector, y::AbstractVector)
    length(x) == length(y) || throw(DimensionMismatch("phase pairs need equal lengths"))
    return pairwisephaseconsistency(y .- x)
end

PPC = PairwiseFeature(
    pairwisephaseconsistency, :PPC,
    "The pairwise-phase consistency, an unbiased estimate of the phase-locking value",
    ["synchrony", "phase"]
) # Assumes phase time series

const PPC_difference = Feature(
    pairwisephaseconsistency, :PPC_difference,
    "Pairwise phase consistency of phase differences", ["synchrony", "phase"]
)

PPC_Analytic_Phase = SuperFeature(PPC, Analytic_Phase; merge = true)

phaselockingvalue(x::AbstractVector) = exp.(im .* x) |> mean |> abs

function phaselockingvalue(x::AbstractVector, y::AbstractVector)
    length(x) == length(y) || throw(DimensionMismatch("phase pairs need equal lengths"))
    return phaselockingvalue(y .- x)
end

PLV = PairwiseFeature(
    phaselockingvalue, :PLV,
    "The phase-locking value", ["synchrony", "phase"]
) # Assumes phase time series

const PLV_difference = Feature(
    phaselockingvalue, :PLV_difference,
    "Phase-locking value of phase differences", ["synchrony", "phase"]
)

PLV_Analytic_Phase = SuperFeature(PLV, Analytic_Phase; merge = true)

export pairwisephaseconsistency, phaselockingvalue, PPC, PPC_Analytic_Phase, PLV,
    PLV_Analytic_Phase

"""
    bandpower(p, lo, hi)

Integrate the power spectral density `p` over the half-open band `[lo, hi)`, so that
successive bands do not share a frequency bin. A band containing no bin of `p` integrates to
`0`, so bands should be at least as wide as the frequency resolution of `p`.

Implemented by `DSPExt` (loaded with `using DSP`).
"""
function bandpower end
bandpower(::Any...) = _needsdsp()

_numvalue(x) = x
function _numvalue(x::Real)
    iszero(x) && return 0.0
    y = Float64(x)
    y == x && return y
    return x isa Integer ? big(x) : x # Too large for Float64
end
function _numname(x)
    y = _numvalue(x)
    y isa Real && isinteger(y) && return BigInt(y)
    return x isa AbstractFloat ? x : y # 0.1f0 is named 0.1
end
_welch(fs) = x -> maybe_welch_pgram(x; fs)
_band(lo, hi) = p -> bandpower(p, lo, hi)

"""
    BandPower(edges; fs = 1, name = Symbol(:BandPower_, fs), psd)

A `SuperFeatureSet` giving the power in each of the `length(edges) - 1` successive
frequency bands `[edges[i], edges[i + 1])`. Requires DSP.jl.
Frequencies are in the same units as `fs`, which defaults to 1 (so that bands are given in
cycles per sample). The power spectral density is estimated by `psd`, a Welch periodogram
with a Hann window by default, and shared across all bands, so it is computed only once per
time series.

The default `psd` uses Welch segments of `length(x) ÷ 8`, giving a frequency resolution of
`8fs / length(x)`; bands narrower than this contain no frequency bin and so are `0`. Pass a
`psd` with longer segments (and a matching `name`) to resolve narrow bands.

Features are looked up by their names, so `name` carries `fs`: two sets differing in
`fs` are named apart and keep their own spectra when combined, while two sets sharing an
`fs` correctly share one spectrum. Names use numeric values rather than types, so `fs = 1000`
and `fs = 1000.0` share a spectrum. A custom `psd` is not reflected in the name and so needs
its own `name`; otherwise joining it to a set with a matching `fs` and another `psd` throws
an error for any band that is in both.

# Examples
```julia
𝒇 = BandPower(0:5:100; fs = 1000) # 20 linearly spaced bands
𝒈 = BandPower(exp10.(range(0, 2, 21)); fs = 1000) # shares the spectrum of 𝒇
F = (𝒇 + 𝒈)(x)
```
"""
function BandPower(
        edges; fs = 1, name = Symbol(:BandPower_, _numname(fs)),
        psd = _welch(_numvalue(fs))
    )
    super = Feature(
        psd, Symbol(name, :_PSD),
        "Power spectral density (fs = $fs)", ["spectral"]
    )
    bands = collect(zip(edges[1:(end - 1)], edges[2:end]))
    names = [Symbol(name, :_, _numname(lo), :_, _numname(hi)) for (lo, hi) in bands]
    allunique(names) || throw(ArgumentError("two bands have the same name. Check the band edges."))
    return SuperFeatureSet(
        [_band(_numvalue(lo), _numvalue(hi)) for (lo, hi) in bands],
        names,
        ["Power in the frequency band [$lo, $hi)" for (lo, hi) in bands],
        [["spectral", "power"] for _ in bands],
        super
    )
end

export bandpower, BandPower
