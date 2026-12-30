using Statistics
function maybe_autocor end
function maybe_pacf end
function maybe_median end

ac_lags = 1:40
ACF = Feature(
    x -> maybe_autocor(x, ac_lags; demean = true), :ACF,
    "Autocorrelation function to lag $(maximum(ac_lags))", ["autocorrelation"]
)

AC = SuperFeatureSet(
    [x -> x[ℓ] for ℓ in eachindex(ac_lags)],
    Symbol.(["AC_$ℓ" for ℓ in ac_lags]),
    ["Autocorrelation at lag $ℓ" for ℓ in ac_lags],
    [["correlation"] for ℓ in ac_lags],
    ACF
) # We compute the ACF just once, and pick off results for each feature
export AC

PACF = Feature(
    x -> maybe_pacf(x, ac_lags; method = :regression), :PACF,
    "Partial autocorrelation function to lag $(maximum(ac_lags))",
    ["autocorrelation"]
)

Partial_AC = SuperFeatureSet(
    [x -> x[ℓ] for ℓ in eachindex(ac_lags)],
    Symbol.(["Partial_AC_$ℓ" for ℓ in ac_lags]),
    [
        "Partial autocorrelation at lag $ℓ (regression method)"
            for ℓ in ac_lags
    ],
    [["correlation"] for ℓ in ac_lags],
    PACF
)
export Partial_AC

"""
    firstcrossing(r, threshold = 0)

Interpolate the first crossing of `threshold`, or return `nothing` if there is none.
Return `NaN` if the first value, the threshold or the value immediately before
the crossing is `NaN`. Other `NaN` values are ignored.
"""
function firstcrossing(r, threshold = 0)
    isempty(r) && return nothing
    (first(r) != first(r) || threshold != threshold) && return NaN
    first(r) == threshold && return 1
    idx = first(r) < threshold ? findfirst(r .> threshold) : findfirst(r .< threshold)
    isnothing(idx) && return nothing
    a, b = r[idx - 1], r[idx]
    a != a && return NaN
    return idx - 1 + _fraction(a, b, threshold)
end

function _fraction(a, b, c)
    a isa Number && one(a) isa Integer || return (c - a) / (b - a)
    T = typeof((one(c) - one(a)) / one(a))
    a, b = big(1) * a, big(1) * b # Integer differences can wrap around
    return T((c - a) / (b - a))
end

"""
    firstcrossingacf(x, threshold = 0)

Return the first downward autocorrelation crossing in samples, or the first upward
crossing if lag one is negative. Return `nothing` for fewer than two samples or no crossing.
"""
function firstcrossingacf(x::AbstractVector, threshold = 0)
    length(x) < 2 && return nothing
    n = length(x) - 1 # The largest lag
    r1 = first(maybe_autocor(x, [1]; demean = true))
    s = r1 < 0 ? -1 : 1 # If the time series is anticorrelated with itself, we look for the first upward crossing over the threshold
    threshold = threshold * s
    a = s * one(r1) # The autocorrelation at lag 0
    for start in 1:100:n
        lags = start:min(start + 99, n)
        for (lag, b) in zip(lags, maybe_autocor(x, lags; demean = true) .* s)
            a ≥ threshold > b && return lag - 1 + (threshold - a) / (b - a)
            a = b
        end
    end
    return
end

"""
    RAD(x, τ=1, doCentre=true)
Compute the rescaled auto-density, a metric for inferring the
distance to criticality that is insensitive to uncertainty in the noise strength.
Calibrated to experiments on the Hopf bifurcation with variable and unknown
measurement noise.

Inputs:
    x:      The input time series (vector).
    doCentre: Whether to centre the time series such that it has zero median, then take absolute values (logical flag)
    τ:      The embedding and differencing delay in units of the timestep (integer), or :τ

Outputs:
    f:      The RAD feature value, or `NaN` for fewer than two samples or no crossing with `τ = :τ`.
"""
function RAD(z, τ = 1, doCentre = true)
    τ === :τ || isinteger(τ) || error("τ must be an integer or :τ")
    length(z) < 2 && return _nan(eltype(z))
    if doCentre
        z = z .- maybe_median(z)
        z = abs.(z)
    end
    if τ === :τ
        # Make τ the first zero crossing of the autocorrelation function
        τ = firstcrossingacf(z, 0)
        isnothing(τ) && return _nan(eltype(z))
        τ = round(Int, τ)
    end

    y = @view z[(τ + 1):end]
    x = @view z[1:(end - τ)]

    # Median split
    subMedians = x .< maybe_median(x)
    superMedianSD = std(x[.!subMedians])
    subMedianSD = std(x[subMedians])

    # Properties of the auto-density
    sigma_dx = std(y - x)
    densityDifference = 1 / superMedianSD - 1 / subMedianSD

    return f = sigma_dx * densityDifference
end
_nan(::Type{T}) where {T} = isconcretetype(T) ? oftype(float(real(one(T))), NaN) : NaN
RAD(z::AbstractDimArray, args...; kwargs...) = RAD(parent(z), args...; kwargs...)

CR_RAD = Feature(
    x -> RAD(x, 1, true), :CR_RAD,
    "Rescaled Auto-Density criticality metric (centered)",
    ["criticality"]
)
CR_RAD_raw = Feature(
    x -> RAD(x, 1, false), :CR_RAD_raw,
    "Rescaled Auto-Density criticality metric (uncentered)",
    ["criticality"]
)
export RAD, CR_RAD, CR_RAD_raw, firstcrossingacf, firstcrossing
