module TimeseriesFeatures
using DimensionalData
using LinearAlgebra
using MoreMaps
import Statistics: mean, std, cov

include("Features.jl")
include("FeatureSets.jl")
include("FeatureArrays.jl")
include("SuperFeatures.jl")
include("PairwiseFeatures.jl")

using .Features, .FeatureSets, .FeatureArrays, .SuperFeatures, .PairwiseFeatures
include("StatsBase.jl")
include("DSP.jl")
include("Associations.jl")

function z_score(𝐱::AbstractVector)
    isempty(𝐱) && return 1.0 .* 𝐱
    μ = mean(x -> 1.0x, 𝐱) # Float32 loses the variation around a large mean
    return (𝐱 .- μ) ./ std(𝐱; mean = μ)
end
const zᶠ = Feature(
    TimeseriesFeatures.z_score, :z_score, "𝐱 → (𝐱 - μ(𝐱))/σ(𝐱)",
    ["normalization"]
)

export AbstractFeature, Feature, getmethod, getname, getkeywords, getdescription, Identity
export AbstractFeatureArray, AbstractFeatureVector, AbstractFeatureMatrix,
    FeatureArray, FeatureVector, FeatureMatrix, FeatDim, Feat
export AbstractFeatureSet, FeatureSet, getfeatures, getmethods, getnames, getkeywords,
    getdescriptions
export PairwiseFeature, PairwiseFeatureSet, AbstractPairwiseFeature, SuperPairwiseFeature,
    SuperPairwiseFeatureSet, PairwiseSuperFeatureSet
export SuperFeature, SuperFeatureSet, Super, AbstractSuper, getsuper, getfeature
export Pearson, Covariance

end
