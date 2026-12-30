module SuperFeatures
using MoreMaps

import ..Features: AbstractFeature, Feature, getmethod, getname, getkeywords,
    getdescription, Identity, operation, signature, sameoperation
import ..FeatureSets: AbstractFeatureSet, FeatureSet, getfeatures, getnames
import ..FeatureArrays: LabelledFeatureArray
using ..DimensionalData
import Base: union, intersect, setdiff, convert, promote_rule, promote_eltype, cat, +, \
using ProgressLogging

export SuperFeature,
    SuperFeatureSet,
    Super, AbstractSuper,
    getsuper, getfeature

abstract type AbstractSuperFeature <: AbstractFeature end

## Univariate features
"""
    SuperFeature(feature, super; merge = false)

Apply `feature` to the result of `super`. With `merge = true`, combine their names,
descriptions and keywords. A set computes each parent once per series, even across
levels. Features must not modify their input because other features share it.
"""
Base.@kwdef struct SuperFeature{F, G} <:
    AbstractSuperFeature where {
        F <: AbstractFeature, G <:
        AbstractFeature,
    }
    feature::F
    super::G
    name::Symbol
    description::String = getdescription(feature)
    keywords::Vector{String} = getkeywords(feature)
end
function SuperFeature(
        feature::AbstractFeature, super::AbstractFeature;
        merge = false,
        kwargs...
    )
    if merge
        name = Symbol(getname(feature), "_", getname(super))
        description = getdescription(feature) * " [of] " * getdescription(super)
        keywords = unique([getkeywords(feature)..., getkeywords(super)...])
    else
        name = getname(feature)
        description = getdescription(feature)
        keywords = getkeywords(feature)
    end
    return SuperFeature(; feature, super, name, description, keywords, kwargs...)
end
function SuperFeature(
        method::Function, name::Symbol,
        description::String, keywords::Vector{String},
        super::AbstractFeature
    )
    feature = Feature(method, name, description, keywords)
    return SuperFeature(feature, super, name, description, keywords)
end

Base.convert(::Type{SuperFeature}, x::Feature) = SuperFeature(x)
SuperFeature(f::Feature) = SuperFeature(f, Identity)
SuperFeature(f::AbstractSuperFeature) = f

# * Helper functions
# AbstractSuperFeature interface
getsuper(𝑓::SuperFeature) = 𝑓.super
getfeature(𝑓::SuperFeature) = 𝑓.feature

# AbstractFeature interface
getmethod(𝑓::SuperFeature) = (getmethod ∘ getfeature)(𝑓) ∘ getsuper(𝑓)
# getmethod(𝑓::SuperFeature) = (getmethod ∘ getfeature)(𝑓) ∘ (getmethod ∘ getsuper)(𝑓)
getname(𝑓::SuperFeature) = 𝑓.name
getnames(𝑓::SuperFeature) = [𝑓.name]
getkeywords(𝑓::SuperFeature) = 𝑓.keywords
getdescription(𝑓::SuperFeature) = 𝑓.description
function operation(𝑓::AbstractSuperFeature)
    f, p = operation(getfeature(𝑓)), getsuper(𝑓)
    return p === Identity ? f : (f, signature(p))
end

const SuperFeatureSet = FeatureSet{<:AbstractSuperFeature}

function univariate(v) # An element type without pairwise features lets evaluation infer one type
    T = typeintersect(eltype(v), SuperFeature{<:Feature})
    (T === eltype(v) || T === Union{} || isempty(v) || !all(f -> f isa T, v)) && return v
    return convert(Vector{T}, v)
end
function SuperFeatureSet(𝒇::AbstractVector{<:AbstractFeature})
    return FeatureSet(univariate(map(SuperFeature, 𝒇)))
end
SuperFeatureSet(𝒇::FeatureSet) = SuperFeatureSet(getfeatures(𝒇))
SuperFeatureSet(𝒇::SuperFeatureSet) = 𝒇

function SuperFeatureSet(
        features::AbstractVector{<:Function}, names::Vector{Symbol},
        descriptions::Vector{String}, keywords, super
    )
    return SuperFeature.(features, names, descriptions, keywords, super) |> FeatureSet
end
function SuperFeatureSet(features::Feature, args...)
    return [SuperFeature(features, args...)] |> FeatureSet
end
function SuperFeatureSet(; features, names, descriptions, keywords, super)
    return SuperFeatureSet(features, names, descriptions, keywords, super)
end
SuperFeatureSet(f::AbstractFeature) = SuperFeatureSet([f])

# * Evaluation
method(𝑓::AbstractFeature) = 𝑓 # A custom feature can overload its call
method(𝑓::Feature) = getmethod(𝑓)
function method(𝑓::AbstractSuperFeature)
    child = getfeature(𝑓)
    return child isa AbstractSuperFeature ? pipeline(child) : method(child)
end
parentfeature(::AbstractFeature) = Identity
parentfeature(𝑓::AbstractSuperFeature) = getsuper(𝑓)

function parentindex!(parents, inputs, seen, p)
    p === Identity && return 1
    name = getname(p)
    i = get(seen, name, 0)
    if i != 0
        sameoperation(parents[i], p) && return i + 1
        for (j, q) in pairs(parents)
            isequal(getname(q), name) && sameoperation(q, p) && return j + 1
        end
    end
    k = p isa AbstractSuperFeature ? parentindex!(parents, inputs, seen, getsuper(p)) : 1
    push!(parents, p)
    push!(inputs, k)
    seen[name] = length(parents)
    return length(parents) + 1
end

parenttype(𝒇) = AbstractFeature
parenttype(::FeatureSet{<:SuperFeature{F, G}}) where {F, G <: Feature} = G

function preprocessing(𝒇)
    parents, inputs, seen = Vector{parenttype(𝒇)}(), Int[], Dict{Any, Int}()
    indices = [parentindex!(parents, inputs, seen, parentfeature(f)) for f in getfeatures(𝒇)]
    methods = map(parentmethod, parents)
    function prepare(x)
        values = Vector{Any}(undef, length(inputs) + 1)
        values[1] = x
        for i in eachindex(inputs)
            values[i + 1] = methods[i](values[inputs[i]])
        end
        return values
    end
    return prepare, indices
end

parentmethod(f::AbstractFeature) = method(f)
function parentmethod(f::Feature)
    g = getmethod(f)
    return x -> x isa AbstractArray{<:AbstractArray} ? map(g, x) : g(x)
end
pipeline(f::AbstractFeature) = parentmethod(f)
pipeline(f::AbstractSuperFeature) = method(f) ∘ pipeline(getsuper(f))

function stamp(𝒇)
    features = getfeatures(𝒇)
    fs = map(method, features)
    if !isempty(features)
        p = parentfeature(first(features))
        if all(f -> parentfeature(f) === p, features)
            return stamp(pipeline(p), fs)
        end
    end
    prepare, indices = preprocessing(𝒇)
    return function f(x)
        values = prepare(x)
        return [fs[i](values[indices[i]]) for i in eachindex(fs)]
    end
end

function stamp(prepare, fs)
    return function f(x)
        y = prepare(x)
        return [g(y) for g in fs]
    end
end
function stamp(𝒇::FeatureSet{<:Feature})
    fs = getmethod.(getfeatures(𝒇))
    return x -> [f(x) for f in fs]
end

function (𝒇::FeatureSet)(
        x::AbstractVector{<:Number}, ::Type{T} = Float64;
        chart = Chart()
    ) where {T}
    F = convert(Vector{T}, stamp(𝒇)(x))::Vector{T}
    return LabelledFeatureArray(x, F, 𝒇)
end

function ispairwise end
function allpairs end

function evaluate(𝒇, X, series, ::Type{T}, chart) where {T}
    ispairwise(𝒇) && return allpairs(𝒇, series, T, chart)
    shape = eltype(X) <: Number ? size(X)[2:end] : size(X)
    F = Array{T}(undef, length(𝒇), shape...)
    nested = eltype(series) <: AbstractVector{<:AbstractArray}
    f = nested && !(𝒇 isa SuperFeatureSet) ? 𝒇 : stamp(𝒇)
    Fc = map(f, chart, series)
    vec(F) .= Iterators.flatten(Fc)
    return LabelledFeatureArray(X, F, 𝒇)
end
function (𝒇::FeatureSet)(
        X::AbstractArray{<:AbstractVector}, ::Type{T} = Float64;
        chart = Chart()
    ) where {T}
    return evaluate(𝒇, X, X, T, chart)
end
function (𝒇::FeatureSet)(
        X::AbstractArray{<:Number, N}, ::Type{T} = Float64;
        chart = Chart()
    ) where {N, T}
    series = eachslice(X; dims = ntuple(i -> i + 1, N - 1))
    return evaluate(𝒇, X, series, T, chart)
end

# * Feature set arithmetic
function promote_rule(::Type{<:SuperFeatureSet}, ::Type{<:FeatureSet})
    return SuperFeatureSet{SuperFeature}
end
function promote_rule(::Type{<:SuperFeature}, ::Type{<:AbstractFeature})
    return SuperFeature
end
function promote_rule(::Type{AbstractSuperFeature}, ::Type{<:AbstractFeature})
    return SuperFeature
end
function promote_rule(::Type{AbstractSuperFeature}, ::Type{<:Feature{<:H}}) where {H}
    return SuperFeature
end
function promote_rule(::Type{<:SuperFeature}, ::Type{<:Feature{<:H}}) where {H}
    return SuperFeature
end
function Base.promote_eltype(v1::AbstractFeatureSet, v2::AbstractFeatureSet)
    return Base.promote_type(eltype(v1), eltype(v2))
end

# ! None of these are type stable
# Base would skip the check, via `similar`
function joinfeatures(vectors)
    isempty(vectors) && throw(ArgumentError("reducing over an empty collection is not allowed"))
    full = filter(!isempty, vectors)
    v = reduce(vcat, isempty(full) ? vectors : full)
    if !(eltype(v) <: AbstractSuperFeature) && !isempty(v) && all(f -> f isa AbstractSuperFeature, v)
        v = identity.(v)
    elseif eltype(v) <: Feature && any(x -> eltype(x) === Feature, vectors)
        v = convert(Vector{Feature}, v)
    end
    return joined(eltype(v) <: AbstractSuperFeature ? univariate(v) : v, full)
end
joined(v, sets) = FeatureSet(v)
features(𝒇::AbstractFeatureSet) = getfeatures(𝒇)
features(𝑓::AbstractFeature) = [𝑓]
features(v::AbstractVector) = v
function Base.vcat(
        𝒇::AbstractFeatureSet, 𝒇s::Union{AbstractFeature, AbstractVector{<:AbstractFeature}}...
    )
    return joinfeatures([features(𝒈) for 𝒈 in (𝒇, 𝒇s...)])
end
function Base.reduce(::typeof(vcat), 𝒇s::AbstractVector{<:AbstractFeatureSet})
    return joinfeatures(getfeatures.(𝒇s))
end
(+)(𝒇::AbstractFeatureSet, 𝒇′::AbstractFeatureSet) = vcat(𝒇, 𝒇′)
(+)(𝒇::AbstractFeature, 𝒇′::AbstractFeature) = FeatureSet([𝒇, 𝒇′])
function intersect(𝒇::A, 𝒇′::B) where {A <: AbstractFeatureSet, B <: AbstractFeatureSet}
    return FeatureSet(intersect(collect(𝒇), collect(𝒇′)))
end
function union(
        𝒇::AbstractFeatureSet, 𝒇s::Union{AbstractFeature, AbstractVector{<:AbstractFeature}}...
    )
    return vcat(𝒇, 𝒇s...)
end
function setdiff(𝒇::A, 𝒇′::B) where {A <: AbstractFeatureSet, B <: AbstractFeatureSet}
    return FeatureSet(setdiff(collect(𝒇), collect(𝒇′)))
end
(\)(𝒇::AbstractFeatureSet, 𝒇′::AbstractFeatureSet) = setdiff(𝒇, 𝒇′)

# Allow operations between FeatureSet and Feature by converting the Feature
for p in [:+, :\, :setdiff, :union, :intersect]
    eval(
        quote
            ($p)(𝒇::AbstractFeatureSet, f::AbstractFeature) = ($p)(𝒇, FeatureSet(f))
            ($p)(f::AbstractFeature, 𝒇::AbstractFeatureSet) = ($p)(FeatureSet(f), 𝒇)
        end
    )
end

# * Pretty print super feature set

const MAX_TREE_LINES = 100
const TREE_COLORS = [:red, :magenta, :cyan, :light_blue]  # root, mid, leaf, ...

function Base.show(io::IO, m::MIME"text/plain", 𝒇::SuperFeatureSet)
    if length(𝒇) == 0
        printstyled(io, "Empty SuperFeatureSet", color = :light_red, bold = true)
        return
    end

    # Build hierarchical tree structure
    # tree[root_super] = Dict(mid_super => [features...], ...)
    tree = _build_super_tree(𝒇)
    n_roots = length(tree)

    # Calculate display limits to stay under MAX_TREE_LINES
    max_per_leaf, max_mids = _calc_display_limits(tree, MAX_TREE_LINES)

    # Count intermediate supers (mids that are different from their root)
    n_mids = sum(
        sum(!_isroot(mid) for (mid, _) in children)
            for (_, children) in tree
    )
    has_mids = n_mids > 0

    # === Section 1: Tree summary ===
    printstyled(io, "SuperFeatureSet", color = :green, bold = true)
    print(io, " (")
    printstyled(io, "$n_roots", color = TREE_COLORS[1])
    if has_mids
        print(io, " → ")
        printstyled(io, "$n_mids", color = TREE_COLORS[min(2, length(TREE_COLORS))])
        print(io, " → ")
        printstyled(io, "$(length(𝒇))", color = TREE_COLORS[min(3, length(TREE_COLORS))])
    else
        print(io, " → ")
        printstyled(io, "$(length(𝒇))", color = TREE_COLORS[min(2, length(TREE_COLORS))])
    end
    println(io, " features)")

    for (ri, (root, children)) in enumerate(tree)
        is_last_root = (ri == n_roots)
        root_prefix = is_last_root ? "└─ " : "├─ "
        child_prefix = is_last_root ? "   " : "│  "

        # Count total features under this root
        total = sum(length(feats) for (_, feats) in children)

        print(io, root_prefix)
        printstyled(io, string(getname(root)), color = TREE_COLORS[1], bold = true)
        printstyled(io, " ($total)", color = :light_black)
        println(io)

        # Print children (intermediate supers or direct features)
        n_children = length(children)
        mids_to_show = min(max_mids, n_children)

        for (ci, (mid, features)) in enumerate(children)
            if ci > mids_to_show
                break
            end

            is_last_child = (ci == mids_to_show) && (n_children <= max_mids)
            mid_prefix = is_last_child ? "└─ " : "├─ "
            feat_prefix = is_last_child ? "   " : "│  "

            # Check if mid is same as root (no intermediate super)
            if _isroot(mid)
                # Direct features under root (level 2 = index 2)
                n_to_show = min(max_per_leaf, length(features))
                for (fi, f) in enumerate(features[1:n_to_show])
                    is_last_feat = (fi == n_to_show) && (length(features) <= max_per_leaf)
                    print(io, child_prefix, is_last_feat ? mid_prefix : "├─ ")
                    printstyled(
                        io, string(getname(f)),
                        color = TREE_COLORS[min(2, length(TREE_COLORS))]
                    )
                    println(io)
                end
                if length(features) > max_per_leaf
                    print(io, child_prefix, mid_prefix)
                    printstyled(
                        io, "... $(length(features) - max_per_leaf) more",
                        color = :light_black
                    )
                    println(io)
                end
            else
                # Intermediate super with features under it (level 2)
                print(io, child_prefix, mid_prefix)
                printstyled(
                    io, string(getname(mid)),
                    color = TREE_COLORS[min(2, length(TREE_COLORS))]
                )
                printstyled(io, " ($(length(features)))", color = :light_black)
                println(io)

                # Print features under this intermediate super (level 3)
                n_to_show = min(max_per_leaf, length(features))
                for (fi, f) in enumerate(features[1:n_to_show])
                    is_last_feat = (fi == n_to_show) && (length(features) <= max_per_leaf)
                    print(io, child_prefix, feat_prefix, is_last_feat ? "└─ " : "├─ ")
                    printstyled(
                        io, string(getname(f)),
                        color = TREE_COLORS[min(3, length(TREE_COLORS))]
                    )
                    println(io)
                end
                if length(features) > max_per_leaf
                    print(io, child_prefix, feat_prefix, "└─ ")
                    printstyled(
                        io, "... $(length(features) - max_per_leaf) more",
                        color = :light_black
                    )
                    println(io)
                end
            end
        end

        # Show "... more branches" if we truncated mid-level branches
        if n_children > max_mids
            hidden_mids = n_children - max_mids
            hidden_feats = sum(length(feats) for (_, feats) in children[(max_mids + 1):end])
            print(io, child_prefix, "└─ ")
            printstyled(
                io, "... $hidden_mids more branches ($hidden_feats features)",
                color = :light_black
            )
            println(io)
        end
    end

    # === Section 2: Feature list (first 10) ===
    println(io)
    printstyled(io, "Features:", bold = true)
    println(io)
    n_show = min(10, length(𝒇))
    for i in 1:n_show
        printstyled(io, "  [$i] ", color = :light_black)
        printstyled(io, string(getname(𝒇[i])), color = :light_blue, bold = true)
        println(io)
    end
    return if length(𝒇) > 10
        printstyled(io, "  ... $(length(𝒇) - 10) more features", color = :light_black)
    end
end

# Calculate max features per leaf and max mids per root to keep total lines under max_lines
# Returns (max_per_leaf, max_mids_per_root)
function _calc_display_limits(tree, max_lines)
    features_section_lines = 12  # header + 10 features + "more"
    header_lines = 1

    # Try different combinations of max_mids and max_per_leaf
    for max_mids in [typemax(Int), 10, 5, 3, 2, 1]
        for max_per_leaf in 5:-1:1
            total = _estimate_lines(tree, max_mids, max_per_leaf) + header_lines +
                features_section_lines
            if total <= max_lines
                return (max_per_leaf, max_mids)
            end
        end
    end
    return (1, 1)
end

# Estimate total lines for the tree with given limits
function _estimate_lines(tree, max_mids, max_per_leaf)
    total = 0
    for (root, children) in tree
        total += 1  # root line

        n_mids = length(children)
        mids_to_show = min(max_mids, n_mids)

        for (ci, (mid, features)) in enumerate(children)
            if ci > mids_to_show
                break
            end

            if !_isroot(mid)
                total += 1  # mid line
            end

            # Feature lines
            n_feats = length(features)
            total += min(max_per_leaf, n_feats)
            if n_feats > max_per_leaf
                total += 1  # "... more" line
            end
        end

        if n_mids > max_mids
            total += 1  # "... more branches" line
        end
    end
    return total
end

# Get the root superfeature (deepest in the chain)
function _get_root_super(super::AbstractFeature)
    if super isa AbstractSuperFeature
        inner = getsuper(super)
        if inner != Identity
            return _get_root_super(inner)
        end
    end
    return super
end

_isroot(super) = _get_root_super(super) === super

# Group features by a super, keeping supers apart if they are computed separately
function _group_by_super(getter, features)
    groups = Pair{AbstractFeature, typeof(features)}[]
    for 𝑓 in features
        super = getter(𝑓)
        i = findfirst(groups) do (p, _)
            return isequal(getname(p), getname(super)) && sameoperation(p, super)
        end
        if isnothing(i)
            push!(groups, super => empty(features))
            i = length(groups)
        end
        push!(last(groups[i]), 𝑓)
    end
    return groups
end

# Build a nested tree: root -> intermediate -> features
# Returns Vector of (root => Vector of (mid => [features]))
function _build_super_tree(𝒇::SuperFeatureSet)
    roots = _group_by_super(_get_root_super ∘ getsuper, getfeatures(𝒇))
    return [root => _group_by_super(getsuper, features) for (root, features) in roots]
end

end # module
