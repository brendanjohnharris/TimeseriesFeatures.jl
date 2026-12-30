module PairwiseFeatures
using Statistics
export PairwiseFeature, PairwiseFeatureSet, AbstractPairwiseFeature, SuperPairwiseFeature,
    SuperPairwiseFeatureSet, PairwiseSuperFeatureSet
import ..Features: AbstractFeature, Feature, getmethod, getname, getkeywords,
    getdescription, Identity, operation
import ..FeatureSets: FeatureSet, getfeatures, getnames, uniquefeatures
import ..FeatureArrays: FeatureArray
import ..SuperFeatures: AbstractSuperFeature, SuperFeature, getsuper, getmethod, getfeature,
    method, preprocessing, ispairwise, allpairs, SuperFeatureSet, joined
using ..DimensionalData
export Pearson, Covariance

abstract type AbstractPairwiseFeature <: AbstractFeature end

Base.@kwdef struct PairwiseFeature{F} <: AbstractPairwiseFeature where {F <: Function}
    method::F # For an SPI, this should be (x, y) -> f(x, y)
    name::Symbol = Symbol(method)
    description::String = ""
    keywords::Vector{String} = [""]
end
const SuperPairwiseFeature = SuperFeature{<:AbstractPairwiseFeature}
const PairwiseUnion = Union{PairwiseFeature, SuperPairwiseFeature}
SuperFeature(f::PairwiseFeature) = SuperFeature(f, Identity)
Base.convert(::Type{SuperFeature}, f::PairwiseFeature) = SuperFeature(f)

# * AbstractFeature interface
getmethod(𝑓::PairwiseFeature) = 𝑓.method
getname(𝑓::PairwiseFeature) = 𝑓.name
getnames(𝑓::PairwiseFeature) = [𝑓.name]
getkeywords(𝑓::PairwiseFeature) = 𝑓.keywords
getdescription(𝑓::PairwiseFeature) = 𝑓.description
operation(𝑓::PairwiseFeature) = PairwiseFeature, getmethod(𝑓)

# * PairwiseFeature calculations
(𝑓::PairwiseFeature)(x::AbstractVector{<:Number}) = getmethod(𝑓)(x, x)
function (𝑓::PairwiseFeature)(x::AbstractVector{<:Number}, y::AbstractVector{<:Number})
    return getmethod(𝑓)(x, y)
end
function (𝑓::PairwiseFeature)(X::AbstractArray{<:AbstractArray})
    return map(𝑓, Iterators.product(X, X))
end
function (𝑓::AbstractPairwiseFeature)(X::AbstractArray{T}) where {T <: Number}
    dims = NTuple{ndims(X) - 1, Int}(2:ndims(X))
    return 𝑓(eachslice(X; dims, drop = true))
end

# * SuperPairwiseFeature calculations
function (𝑓::SuperPairwiseFeature)(x::AbstractVector{<:Number})
    y = getsuper(𝑓)(x)
    return (getmethod ∘ getfeature)(𝑓)(y, y)
end
function (𝑓::SuperPairwiseFeature)(x::AbstractVector{<:Number}, y::AbstractVector{<:Number})
    _x = getsuper(𝑓)(x)
    _y = getsuper(𝑓)(y)
    return (getmethod ∘ getfeature)(𝑓)(_x, _y)
end
function (𝑓::SuperPairwiseFeature)(X::AbstractArray{<:AbstractArray})
    Y = getsuper(𝑓)(X)
    return map(getfeature(𝑓), Iterators.product(Y, Y))
end
function (𝑓::PairwiseUnion)(xy::NTuple{2, AbstractVector{<:Number}})
    return 𝑓(first(xy), last(xy))
end
function (𝑓::PairwiseUnion)(xs::AbstractMatrix{<:Number})
    return 𝑓(eachcol(xs))
end

# * PairwiseFeatureSet calculations
const PairwiseFeatureSet = FeatureSet{<:AbstractPairwiseFeature}
const SuperPairwiseFeatureSet = FeatureSet{SuperPairwiseFeature}

function PairwiseSuperFeatureSet(f::Vector{<:AbstractSuperFeature})
    return FeatureSet(convert(Vector{SuperPairwiseFeature}, f))
end
function uniquefeatures(features::AbstractVector{<:SuperPairwiseFeature})
    return uniquefeatures(features, SuperPairwiseFeature)
end
function joined(v::Vector{SuperFeature}, sets)
    if !isempty(sets) && all(x -> eltype(x) <: PairwiseUnion, sets)
        return PairwiseSuperFeatureSet(v)
    end
    return FeatureSet(v)
end
function SuperFeatureSet(𝒇::AbstractVector{<:AbstractPairwiseFeature})
    return PairwiseSuperFeatureSet(SuperFeature.(𝒇))
end
SuperFeatureSet(𝒇::PairwiseFeatureSet) = SuperFeatureSet(getfeatures(𝒇))

ispairwise(f::AbstractFeature) = f isa AbstractPairwiseFeature
ispairwise(f::AbstractSuperFeature) = getfeature(f) isa AbstractPairwiseFeature
ispairwise(𝒇::FeatureSet) = !isempty(𝒇) && all(ispairwise, getfeatures(𝒇))
ispairwise(::FeatureSet{<:Union{AbstractPairwiseFeature, SuperPairwiseFeature}}) = true
ispairwise(::FeatureSet{<:Feature}) = false
ispairwise(::FeatureSet{<:SuperFeature{<:Feature}}) = false

pairmethod(f::AbstractPairwiseFeature) = getmethod(f)
pairmethod(f::AbstractSuperFeature) = getmethod(getfeature(f))
function method(f::AbstractPairwiseFeature)
    g = getmethod(f)
    return x -> g(x, x)
end

function (𝒇::FeatureSet)(
        x::AbstractVector{<:Number}, y::AbstractVector{<:Number},
        return_type::Type = Float64
    )
    ispairwise(𝒇) || throw(MethodError(𝒇, (x, y)))
    prepare, indices = preprocessing(𝒇)
    xs = prepare(x)
    ys = x === y ? xs : prepare(y)
    F = map(getfeatures(𝒇), indices) do 𝑓, i
        return pairmethod(𝑓)(xs[i], ys[i])
    end
    return FeatureArray(convert(Vector{return_type}, F), 𝒇)
end
function (𝒇::PairwiseFeatureSet)(
        xy::NTuple{2, AbstractVector{<:Number}},
        return_type::Type = Float64
    )
    return 𝒇(first(xy), last(xy), return_type)
end

celltype(X, T) = T
function celltype(X, ::Type{T}) where {T <: Number}
    labelled = X isa AbstractDimArray || (X isa Base.Slices && parent(X) isa AbstractDimArray)
    return labelled ? DimArray{T} : Array{T}
end

function allpairs(𝒇, X, return_type, chart)
    if eltype(X) <: AbstractVector{<:AbstractArray}
        return FeatureArray([f(X) for f in 𝒇], 𝒇)
    end
    prepare, indices = preprocessing(𝒇)
    Y = map(prepare, chart, X)
    pairs = collect(Iterators.product(Y, Y))
    F = Vector{celltype(X, return_type)}(undef, length(𝒇))
    for (j, 𝑓) in enumerate(getfeatures(𝒇))
        g, i = pairmethod(𝑓), indices[j]
        F[j] = map(chart, pairs) do (a, b)
            return g(a[i], b[i])
        end
    end
    return FeatureArray(F, 𝒇)
end

Pearson = PairwiseFeature(
    (x, y) -> cor(collect(x), collect(y)), :Pearson,
    "Pearson correlation coefficient",
    ["correlation"]
)
Covariance = PairwiseFeature(
    (x, y) -> cov(collect(x), collect(y)), :Covariance,
    "Sample covariance",
    ["covariance"]
)

end # module
