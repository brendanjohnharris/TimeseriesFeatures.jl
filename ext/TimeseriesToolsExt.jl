module TimeseriesToolsExt
using TimeseriesTools
import TimeseriesFeatures: firstcrossingacf
import TimeseriesTools: timescale, UnivariateRegular

function timescale(x::UnivariateRegular, ::Val{:ac_crossing}; threshold = 0)
    τ = something(firstcrossingacf(parent(x), threshold), NaN)
    return step(x) isa Number ? τ * step(x) : τ / samplingrate(x)
end

end
