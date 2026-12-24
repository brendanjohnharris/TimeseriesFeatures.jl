module SuperFeatures
using MoreMaps

import ..Features: AbstractFeature, Feature, getmethod, getname, getkeywords,
    getdescription, Identity, operation, signature
import ..FeatureSets: AbstractFeatureSet, FeatureSet, getfeatures, getmethods, getnames,
    getdescriptions, getkeywords
import ..FeatureArrays: FeatureVector, AbstractDimArray, FeatureArray, _featuredim,
    LabelledFeatureArray
using ..DimensionalData
import Base: union, intersect, setdiff, convert, promote_rule, promote_eltype, cat, +, \
using ProgressLogging

export SuperFeature,
    SuperFeatureSet,
    Super, AbstractSuper,
    getsuper, getfeature

abstract type AbstractSuperFeature <: AbstractFeature end

## Univariate features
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
SuperFeature(f::SuperFeature) = f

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
operation(𝑓::SuperFeature) = operation(getfeature(𝑓)), signature(getsuper(𝑓))

const SuperFeatureSet = FeatureSet{<:AbstractSuperFeature}

SuperFeatureSet(𝒇::AbstractVector{<:AbstractFeature}) = FeatureSet(map(SuperFeature, 𝒇))
SuperFeatureSet(𝒇::FeatureSet) = SuperFeatureSet(map(SuperFeature, collect(𝒇)))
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
# A feature applies its function to the value of its parent. `values` remembers the parents of
# one time series, so each is computed once, however many features or other parents use it
compute(𝑓::AbstractFeature, x, values) = 𝑓(x)
function compute(𝑓::SuperFeature, x, values)
    return (getmethod ∘ getfeature)(𝑓)(supervalue(getsuper(𝑓), x, values))
end
supervalue(𝑓, x, values) = get!(() -> compute(𝑓, x, values), values, signature(𝑓))

function stamp(𝒇)
    return function f(x)
        values = IdDict{Any, Any}()
        return [compute(𝑓, x, values) for 𝑓 in getfeatures(𝒇)]
    end
end
function (𝒇::SuperFeatureSet)(
        x::AbstractVector{<:T},
        return_type::Type = Float64
    ) where {T <: Number}
    F = LabelledFeatureArray(x, Vector{return_type}(undef, length(𝒇)), 𝒇)
    F .= stamp(𝒇)(x)
    return F
end

function (𝒇::SuperFeatureSet)(
        X::AbstractArray{<:AbstractVector},
        return_type::Type = Float64;
        chart = Chart()
    )
    F = LabelledFeatureArray(X, Array{return_type}(undef, length(𝒇), size(X)...), 𝒇)
    Fc = map(stamp(𝒇), chart, X)
    vec(parent(F)) .= Iterators.flatten(Fc)

    return F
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
    full = filter(!isempty, vectors) # An empty set would change the type of the others
    return FeatureSet(isempty(full) ? first(vectors) : reduce(vcat, full))
end
function Base.vcat(
        𝒇::AbstractFeatureSet, 𝒇s::Union{AbstractFeature, AbstractVector{<:AbstractFeature}}...
    )
    return joinfeatures([𝒈 isa AbstractFeature ? [𝒈] : collect(𝒈) for 𝒈 in (𝒇, 𝒇s...)])
end
function Base.reduce(::typeof(vcat), 𝒇s::AbstractVector{<:AbstractFeatureSet})
    return joinfeatures(collect.(𝒇s))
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
    if super isa SuperFeature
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
    seen = IdDict{Any, Int}()
    for 𝑓 in features
        super = getter(𝑓)
        i = get!(seen, signature(super)) do
            push!(groups, super => empty(features))
            return length(groups)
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
