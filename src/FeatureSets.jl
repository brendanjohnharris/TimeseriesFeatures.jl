module FeatureSets
import ..Features: AbstractFeature, Feature, getname, getmethod, getkeywords,
    getdescription,
    formatshort, sameoperation
using DimensionalData
import Base: show, size, getindex, setindex!, similar, eltype, deleteat!, map, convert,
    promote_rule, IndexStyle

export AbstractFeatureSet, FeatureSet,
    getfeatures, getmethods, getnames, getkeywords, getdescriptions

abstract type AbstractFeatureSet <: AbstractVector{AbstractFeature} end

function checkname(a, b)
    sameoperation(a, b) && return
    throw(
        ArgumentError(
            "two features are named $(repr(getname(a))). Their functions (and parents, if \
            any) were compared but look different, so refusing to decide which to \
            keep. Rename one of them."
        )
    )
end

function uniquefeatures(features::AbstractVector{F}, ::Type{T} = F) where {F, T}
    firsts = sizehint!(Dict{Any, Int}(), length(features))
    kept = Vector{T}(undef, length(features))
    n = 0
    for i in eachindex(features)
        if !isassigned(features, i)
            n += 1
            continue
        end
        𝑓 = features[i]
        j = get!(firsts, getname(𝑓), n + 1)
        if j <= n
            checkname(kept[j], 𝑓)
        else
            n += 1
            kept[n] = 𝑓
        end
    end
    return resize!(kept, n)
end

function checkmap(original, mapped)
    firsts = Dict{Any, Int}()
    for i in eachindex(mapped)
        name = getname(mapped[i])
        j = get!(firsts, name, i)
        i == j && continue
        for k in j:(i - 1)
            isequal(getname(mapped[k]), name) || continue
            if isequal(getname(original[k]), name) && isequal(getname(original[i]), name) &&
                    !sameoperation(original[k], original[i])
                continue
            end
            checkname(mapped[k], mapped[i])
        end
    end
    return
end

"""
    FeatureSet(methods, [names, descriptions, keywords])
    FeatureSet(features::Vector{T}) where {T <: AbstractFeature}

Construct a `FeatureSet` from `methods` (a vector of functions) and optionally provide
`names` as a vector of symbols, `descriptions` as a vector of strings, and `keywords` as a
vector of vectors of strings.
A `FeatureSet` can be called on a time-series vector or matrix `X` (with time series occupying columns) to return a `FeatureArray` of feature values.
Subsets of a `FeatureSet` `𝒇` can be obtained by indexing with feature names (as symbols) or the regular linear and logical indices.
`FeatureSet`s also support simple set operations defined for arrays, such as unions and intersections, as well as convenient syntax for concatenation (`+`) and set differencing (`\\`).
Note that two features are considered the same (`isequal') if and only if their names are equal.

Features with the same name in a new or joined (`+` or `∪`) set have their functions compared, along with any parents. The first feature is kept if the functions agree. Otherwise an `ArgumentError` is thrown. Two different parents may share a name, since each feature is given the value of its own parent.
Closures built by the same code compare captured arrays and strings by type and contents.
Other mutable state, such as a `Ref` or a dictionary, must be the same object.
An anonymous function written twice gives two different functions.

# Examples
```julia
𝒇 = FeatureSet([sum, length], [:sum, :length], ["∑x¹", "∑x⁰"], [["distribution"], ["sampling"]])
X = randn(100, 2) # 2 time series, 100 samples long
F = 𝒇(X)

# Joining feature sets
𝒇₁ = FeatureSet([x->min(x...), x->max(x...)], [:min, :max], ["minimum", "maximum"], [["distribution"], ["distribution"]])
𝒈₁ = 𝒇 + 𝒇₁
G = 𝒈₁(X)

# Intersecting feature sets, where features are identified exclusively by their names
𝒇₂ = FeatureSet(x->prod, :sum, "∏x", ["distributions"])
𝒈₂ = 𝒇 ∩ 𝒇₂ # The intersection of two feature sets, both with their own :sum
G = 𝒈₂(X) # The intersection contains the :sum of the first argument to ∩; 𝒇
```
"""
struct FeatureSet{T} <: AbstractFeatureSet where {T}
    features::Vector{T}
    function FeatureSet(features::AbstractVector{<:AbstractFeature}; check = true)
        check && (features = uniquefeatures(features)) # Not for `similar` or indexing
        return new{eltype(features)}(features)
    end
end

function FeatureSet(methods::AbstractVector{<:Function}, args...)
    return Feature.(methods, args...) |> FeatureSet
end
FeatureSet(methods::Function, args...) = [Feature(methods, args...)] |> FeatureSet
function FeatureSet(; methods, names, descriptions, keywords)
    return FeatureSet(methods, names, descriptions, keywords)
end
FeatureSet(f::AbstractFeature; kwargs...) = FeatureSet([f]; kwargs...)

getfeatures(𝒇::FeatureSet) = 𝒇.features
function getmethods(𝒇::Array{T, N})::Array{Function, N} where {T <: AbstractFeature, N}
    return map(getmethod, 𝒇)
end
getmethods(𝒇::AbstractFeatureSet)::Array{Function} = 𝒇 |> collect |> getmethods
getnames(𝒇::AbstractFeatureSet) = getname.(𝒇)
getkeywords(𝒇::AbstractFeatureSet) = getkeywords.(𝒇)
getdescriptions(𝒇::AbstractFeatureSet) = getdescription.(𝒇)

size(𝒇::AbstractFeatureSet) = size(getfeatures(𝒇))

getindex(𝒇::AbstractFeatureSet, i::Int) = getfeatures(𝒇)[i] # ! Not type stable
getindex(𝒇::AbstractFeatureSet, I) = FeatureSet(getfeatures(𝒇)[I]; check = false)

function getindex(𝒇::AbstractFeatureSet, 𝐟::Vector{Symbol})
    i = [findfirst(x -> x == f, getnames(𝒇)) for f in 𝐟]
    return getindex(𝒇, i)
end

function getindex(𝒇::AbstractFeatureSet, f::Symbol) # ! Not type stable
    i = findfirst(x -> x == f, getnames(𝒇))
    return getindex(𝒇, i)
end

function setindex!(𝒇::AbstractFeatureSet, f, i::Int)
    setindex!(𝒇.features, f, i)
    return ()
end

IndexStyle(::AbstractFeatureSet) = IndexLinear()
eltype(::FeatureSet{T}) where {T} = T
eltype(::Type{FeatureSet{T}}) where {T} = T

function similar(::T, ::Type{<:AbstractFeature}, dims::Dims{1}) where {T <: AbstractFeatureSet}
    return FeatureSet(Vector{eltype(T)}(undef, dims); check = false)
end
similar(𝒇::AbstractFeatureSet, ::Type{S}, dims::Dims) where {S} = similar(getfeatures(𝒇), S, dims)

Base.filter(f, 𝒇::T) where {T <: AbstractFeatureSet} = T(filter(f, getfeatures(𝒇)))
Base.filter(f, 𝒇::FeatureSet) = FeatureSet(filter(f, getfeatures(𝒇)); check = false)

function map(f, 𝒇::AbstractFeatureSet) # Base would try to keep the feature type of 𝒇
    y, T = map(f, getfeatures(𝒇)), eltype(𝒇)
    isempty(y) && y isa Vector{Any} && return FeatureSet(T[]) # `f` returns features, but gave none
    y isa AbstractVector{<:AbstractFeature} || return y
    f === identity || checkmap(getfeatures(𝒇), y)
    return FeatureSet(all(𝑔 -> 𝑔 isa T, y) ? convert(Vector{T}, y) : y; check = false)
end

deleteat!(𝒇::AbstractFeatureSet, args...) = deleteat!(𝒇.features, args...)

(𝒇::AbstractFeatureSet)(x, f::Symbol) = 𝒇[f](x)
(𝒇::AbstractFeatureSet)(𝒳::AbstractDimStack) = map(𝒇, 𝒳)

format(𝒇::AbstractFeatureSet) = "$(typeof(𝒇)) with features: $(getnames(𝒇))"
show(𝒇::AbstractFeatureSet) = 𝒇 |> format |> show
show(io::IO, 𝒇::AbstractFeatureSet) = show(io, 𝒇 |> format)
function show(io::IO, m::MIME"text/plain", 𝒇::AbstractFeatureSet)
    if length(𝒇) == 0
        printstyled(io, "Empty FeatureSet", color = :light_red, bold = true)
        return
    end
    print(io, "$(typeof(𝒇)) with features:\n")
    for 𝑓 in 𝒇[1:(end - 1)]
        s = formatshort(𝑓)
        print(io, "    ")
        printstyled(io, s[1], color = :light_blue, bold = true)
        printstyled(io, s[2])
        print(io, "\n")
    end
    s = formatshort(𝒇[end])
    print(io, "    ")
    printstyled(io, s[1], color = :light_blue, bold = true)
    return printstyled(io, s[2])
end

end # module
