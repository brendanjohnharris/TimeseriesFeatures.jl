module TimeseriesToolsExt
using TimeseriesTools
using TimeseriesTools.Unitful: uconvert, @u_str
using TimeseriesTools.DimensionalData.Dates: Month, Quarter, Year
import TimeseriesFeatures: firstcrossingacf, _nan
import TimeseriesTools: timescale, UnivariateRegular

function timescale(x::UnivariateRegular, ::Val{:ac_crossing}; threshold = 0)
    τ = firstcrossingacf(parent(x), threshold)
    Δ = step(x)
    if Δ isa Union{Month, Quarter, Year}
        isnothing(τ) && return _nan(eltype(x))
        isinteger(τ) || throw(ArgumentError("a fractional lag is undefined for a $Δ step"))
        return Int(τ) * Δ
    end
    lag = isnothing(τ) ? _nan(eltype(x)) + zero(threshold) : τ
    return lag * (Δ isa Number ? Δ : uconvert(u"s", Δ))
end

end
