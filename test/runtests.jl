using Test
using TestItems
using TestItemRunner

@run_package_tests

@testsnippet Setup begin
    using DimensionalData
    using Statistics
    using BenchmarkTools
    using DSP
    using Associations
    using StatsBase
    using TimeseriesFeatures
    using TimeseriesFeatures.SuperFeatures.MoreMaps

    x = rand(1000)
    xx = [rand(1000) for _ in 1:10]
    X = rand(1000, 10)
    XX = rand(1000, 3, 4)
    xX = [rand(1000, 3) for _ in 1:4]
    Xd = DimArray(rand(100, 2), (Dim{:x}(1:100), Dim{:var}(1:2)); name = "name")
    μ = Feature(mean, :mean, "μ", ["distribution"])
    σ = Feature(std, :std, "σ", ["distribution"])
    slow = Feature(x -> (sleep(1); sum(x)), :slow, "Slow feature", ["distribution"])
    flow = FeatureSet([μ, σ, slow])
    _fast1 = Feature(x -> 1.0, :fast1, "Fast feature", ["distribution"])
    _fast2 = Feature(x -> 2.0, :fast2, "Fast feature", ["distribution"])
    timestwo = Feature(x -> 2x, :timestwo, "Fast feature", ["distribution"])
    fast = SuperFeatureSet(SuperFeature.([timestwo], [_fast1, _fast2]; merge = true))
    𝒇₁ = FeatureSet(
        [sum, length], [:sum, :length], ["∑x¹", "∑x⁰"],
        [["distribution"], ["sampling"]]
    )
    𝒇 = FeatureSet([μ, σ]) + 𝒇₁
    𝒇₂ = FeatureSet([μ, σ])
    𝒇₃ = 𝒇₁ + 𝒇₂
    𝒇s = FeatureSet([SuperFeature(μ), σ])

    Ts = [Int32, Int64, Float32, Float64]
end

@testitem "Features" setup = [Setup] begin
    using Statistics, TimeseriesFeatures
    μ = @inferred Feature(mean, :mean, "μ", ["distribution"])
    @test μ isa Feature{typeof(mean)}

    _μ = @inferred Feature(mean, :mean, "_μ", ["distribution"]) # * Alternate constructor
    @test isequal(μ, _μ) # Compares names
    @test !==(μ, _μ) # Compares fields
    @test unique([μ, _μ]) == [μ] # Uses isequal

    _μ = @inferred Feature(mean, :_mean, "μ", ["distribution"])
    @test !isequal(μ, _μ) # Compares names
    @test !==(μ, _μ) # Compares fields
    @test unique([μ, _μ]) == [μ, _μ] # Uses isequal

    @test [μ, SuperFeature(μ)] isa Vector{SuperFeature} # * Vector causes a promotion
    for μ in (μ, SuperFeature(μ))
        @inferred Feature(μ)
        @test Feature(μ) == μ

        # * Calculate features
        if VERSION ≥ v"1.12.0"
            f = @inferred μ(x)
        else
            f = μ(x)
        end
        @test f isa Float64
        @test f ≈ 0.5 atol = 0.05

        if VERSION ≥ v"1.12.0"
            f = @inferred μ(xx)
        else
            f = μ(xx)
        end
        @test f isa Vector{Float64}
        @test length(f) == 10

        if VERSION ≥ v"1.12.0"
            f = @inferred μ(X)
        else
            f = μ(X)
        end
        @test f isa AbstractVector{Float64}
        @test length(f) == 10

        if VERSION ≥ v"1.12.0"
            f = @inferred μ(XX)
        else
            f = μ(XX)
        end
        @test f isa AbstractMatrix{Float64}
        @test size(f) == (3, 4)

        if VERSION ≥ v"1.12.0"
            f = @inferred μ(xX)
        else
            f = μ(xX)
        end
        @test f isa AbstractVector{<:AbstractVector{Float64}}
        @test length(f) == 4
        @test length(f[1]) == 3

        if VERSION ≥ v"1.12.0"
            map(Ts) do T
                @inferred μ(convert.(T, round.(x)))
                @inferred μ([convert.(T, round.(x)) for x in xx])
                Y = convert.(T, round.(X))
                @inferred μ(Y)
                @inferred μ(convert.(T, round.(XX)))
                yY = [convert.(T, round.(x)) for x in xX]
                @inferred map(μ, yY)
                @inferred μ(yY)
            end
        end
    end
end

@testitem "FeatureArrays" setup = [Setup] begin
    x = randn(10)
    d = Feat(
        DimensionalData.Categorical(
            Symbol.(1:length(x));
            order = DimensionalData.Unordered()
        )
    )
    @inferred FeatureArray(
        x, DimensionalData.format((d,), x), (), DimensionalData.NoName(),
        DimensionalData.NoMetadata()
    )
    @inferred FeatureArray(x, DimensionalData.format((d,), x))
    f = @inferred FeatureArray(x, (d,))
    f = @inferred FeatureArray(x, Symbol.(1:length(x)))

    𝑓s = [:mean, :std]
    𝑓 = @inferred FeatureSet([μ, σ])

    F = @inferred 𝒇(X)
    @inferred F[1:2]
    @test F[𝑓] == F[𝑓s]
    @test F[𝑓] == F[1:2, :]
    @test all(F[𝑓s, :] .== F[1:2, :])

    X = randn(1000, 200)
    F = 𝒇(X)
    @test F[𝑓] == F[𝑓s]
    @test F[𝑓] == F[𝑓, :] == F[1:2, :]
    @test F[𝑓s] == F[𝑓s, :] == F[1:2, :]

    X = randn(1000, 20, 20)
    F = 𝒇(X)
    @test F[𝑓] == F[𝑓s]
    @test F[𝑓] == F[𝑓, :, :] == F[1:2, :, :]
    @test F[𝑓s] == F[𝑓s, :, :] == F[1:2, :, :]

    @test Array(F) == parent(F)
end

@testitem "Index one time series by feature name" setup = [Setup] begin
    F = 𝒇(X)
    P = copy(parent(F))
    @test F[:std, 3] === F[σ, 3] === P[2, 3]
    @test F[:std, end] === P[2, 10]
    F[:std, 3] += 1
    @test parent(F)[2, 3] === P[2, 3] + 1

    F = 𝒇(Xd) # named time series
    @test F[:std, 2] === F[σ, 2] === parent(F)[2, 2]

    F = 𝒇(X)
    @test F[:std] isa Vector
    for i in (:, 3:3, [3, 1], isodd.(1:10)) # several time series give a plain array
        @test F[:std, i] isa Vector
        @test F[:std, i] == P[2, i]
    end

    cells = [view(X, i:(i + 1), j) for i in 1:2, j in 1:3]
    F = FeatureArray(cells, [:a, :b])
    @test F[:b, 2] === cells[2, 2] # as stored, not its parent
end

@testitem "Views by feature name" setup = [Setup] begin
    F = 𝒇(X)
    for 𝑓 in (:std, σ, [:sum, :std], 𝒇₂)
        @test view(F, 𝑓) == view(F, 𝑓, :) == F[𝑓]
        @test (@views F[𝑓, 2:3]) == F[𝑓, 2:3]
    end
    @test view(F, :std, :) isa SubArray # plain, like F[:std, :]
    @test view(𝒇(Xd), :std, :) isa DimArray # labelled, like 𝒇(Xd)[:std, :]

    P = copy(parent(F))
    view(F, :std, 1:2) .= 0
    F[σ, 3:4] .= 0
    F[[:sum, :std], 5] .= 0
    F[:mean] .+= 1
    P[2, 1:5] .= P[3, 5] = 0
    P[1, :] .+= 1
    @test parent(F) == P # nothing else changed

    F = 𝒇(XX) # multidimensional
    F[:std, :, 2] .= 0
    @test parent(F)[2, :, :] == [𝒇(XX)[:std, i, j] * (j != 2) for i in 1:3, j in 1:4]

    F = 𝒇(X)
    for v in (view(F, :, 2), view(F, [:std, :mean], 2)) # names from a view of one time series
        @test v[[:mean, :std]] == v[𝒇₂] == F[[:mean, :std], 2]
    end

    F = 𝒇(x) # one time series
    @inferred F[[:sum, :std]]
    @test view(F, :std)[] == F[:std]
    F[[:sum, :std]] .= 0
    @test parent(F) == [mean(x), 0, 0, 1000]
end

@testitem "Stack" setup = [Setup] begin
    X = randn(100, 3)
    𝒇 = FeatureSet([Pearson, Covariance])
    F = 𝒇(X) # Each value is a plain matrix
    S = stack(F)
    @test S isa FeatureArray
    @test size(S) == (2, 3, 3)
    @test S[:Covariance, 1, 2] == F[:Covariance][1, 2]
    @test all(parent(S[f]) == F[f] for f in getnames(𝒇))

    D = DimArray(X, (Ti(1:100), Dim{:channel}([:a, :b, :c])))
    S = stack(𝒇(D)) # Each value is a DimArray, which keeps its dimensions
    @test S isa FeatureArray
    @test dims(S)[2:3] == (dims(D, 2), dims(D, 2))
    @test S[:Covariance, 1, 2] == F[:Covariance][1, 2]

    𝒈 = FeatureSet([x -> [minimum(x), maximum(x)], x -> x[[1, end]]], [:range, :ends], ["", ""], [[""], [""]])
    G = 𝒈(X[:, 1], Vector{Float64}) # Each value is a vector
    @test stack(G)[:ends, 2] == X[end, 1]
    G = FeatureArray([G[i] .+ j for i in 1:2, j in 1:4], [:range, :ends]) # Several time series
    @test size(stack(G)) == (2, 4, 2)
    @test stack(G)[:ends, 3, :] == G[:ends, 3]

    double = SuperFeatureSet(Feature(x -> 2x, :double, "", [""]))
    S = stack(double(eachslice(D, dims = 2), Any)) # Labelled values for several time series
    @test S == reshape(2X', 1, 3, 100)
    @test dims(S, 3) == dims(D, 1)
end

@testitem "SuperFeatures" setup = [Setup] begin
    mu = @inferred SuperFeature(μ)
    @inferred SuperFeature(μ, σ)

    @inferred getsuper(mu)
    @inferred getfeature(mu)
end

@testitem "FeatureSet" setup = [Setup] begin
    @test 𝒇₃ isa FeatureSet

    @inferred getfeatures(𝒇₃)
    _ms = [(@inferred getmethod(f)) for f in 𝒇₃]
    ms = @inferred getmethods(𝒇₃)
    @test _ms == ms
    @inferred getnames(𝒇₃)
    @inferred getkeywords(𝒇₃)
    @inferred getdescriptions(𝒇₃)
    @inferred size(𝒇₃)

    @inferred 𝒇₁(X)
    @inferred 𝒇₃(X)
    @test getnames(𝒇₃) == [:sum, :length, :mean, :std]

    ff = @inferred 𝒇₃[[:mean, :sum]]
    𝒈 = deepcopy(𝒇)
    @test_nowarn 𝒈[3] = σ

    # ff = @inferred getfeatures(𝒇)
    # @inferred ff[[3]]
    # @inferred 𝒇[[3]]
    # @inferred 𝒇₃[1]
    # @inferred 𝒇₃[:sum]

    @test getname(𝒇₃[:sum]) == :sum
    @test all([getname(𝒇₃[x]) == x for x in getnames(𝒇₃)])
    # @inferred 𝒇₃(X)[:sum, :] # ! Not type stable!
    @test 𝒇₃(X)[:sum] == 𝒇₃(X)[:sum, :]

    @test hcat(eachslice(𝒇₃(X), dims = 2)...) isa FeatureArray # Check rebuild is ok (does not convert to DimArray

    F = 𝒇₃(X)[:, 1]
    𝑓 = [:sum, :length]
    @inferred getindex(F, 𝑓[1])

    F = 𝒇₃(X)
    # @inferred getindex(F, 𝑓[1]) # ! Not type stable
    @inferred getindex(F, 1:2)
    # @inferred getindex(F, 𝑓) # ! Not typestable

    # @inferred 𝒇₃(X)[[:sum, :length], :]
    @test 𝒇₃(X)[[:sum, :length]] == 𝒇₃(X)[[:sum, :length], :]
    @inferred TimeseriesFeatures.SuperFeatures.promote_eltype(𝒇₃, 𝒇₂)
    @test 𝒇₁ == 𝒇₃ \ 𝒇₂ == setdiff(𝒇₃, 𝒇₂)
    @test 𝒇₃ \ 𝒇₂ isa FeatureSet
    @test 𝒇₃ == 𝒇₁ ∪ 𝒇₂ == union(𝒇₁, 𝒇₂)
    @test 𝒇₁ ∪ 𝒇₂ isa FeatureSet
    @test 𝒇₂ == 𝒇₃ ∩ 𝒇₂ == intersect(𝒇₃, 𝒇₂)
    @test 𝒇₃ ∩ 𝒇₂ isa FeatureSet

    # @inferred vcat(𝒇₃, 𝒇₂)
    # @inferred 𝒇₃ + 𝒇₂
    # @inferred 𝒇₃ + μ
    # @inferred 𝒇₃ \ 𝒇₂
    # @inferred 𝒇₃ ∪ 𝒇₂
    # @inferred 𝒇₃ ∩ 𝒇₂

    # @inferred vcat(𝒇₂, 𝒇s)
    # @inferred 𝒇₂ + 𝒇s
    # @inferred 𝒇₂ + μ
    # @inferred 𝒇₃ \ 𝒇s
    # @inferred 𝒇₂ ∪ 𝒇s
    # @inferred 𝒇₂ ∩ 𝒇s

    @test 𝒇₁ + μ isa FeatureSet
    @test μ + 𝒇₁ isa FeatureSet

    @test FeatureSet(mean, :mean, "μ", ["distribution"]) isa FeatureSet
    fs = FeatureSet([sum], [:sum], ["sum"], [["demo"]])
    s = string(fs)
    @test s isa String
    @test occursin("sum", s)
    @test_nowarn show(𝒇₁)
    @test_nowarn display(𝒇₁)
end

@testitem "Filter and map" setup = [Setup] begin
    @test getnames(filter(𝑓 -> getname(𝑓) != :std, 𝒇)) == [:mean, :sum, :length]
    @test only(filter(𝑓 -> getname(getsuper(𝑓)) == :fast1, fast)::SuperFeatureSet) === fast[1]
    @test isempty(filter(Returns(false), 𝒇)::FeatureSet)

    for 𝒈 in (𝒇, fast, FeatureSet([Pearson]), view(𝒇, 2:3))
        @test map(getname, 𝒈)::Vector{Symbol} == getname.(𝒈)
        @test map(getname, Chart(), 𝒈)::Vector{Symbol} == getname.(𝒈)
    end
    @test map(identity, 𝒇)::FeatureSet == 𝒇
    @test map(identity, 𝒇[1:1])::FeatureSet == 𝒇[1:1]
    @test map(SuperFeature, 𝒇) isa SuperFeatureSet # another type of feature
    @test map(SuperFeature, 𝒇)(X) == 𝒇(X)

    𝒑 = PairwiseSuperFeatureSet(SuperFeature.([Pearson, Covariance]))
    @test map(identity, 𝒑)(X) == 𝒑(X) # still pairwise
    @test isempty(map(identity, 𝒇[1:0])::FeatureSet)
    @test isempty(map(getname, 𝒇[1:0])::Vector{Symbol})
end

@testitem "Printed tree" setup = [Setup] begin
    parent() = Feature(x -> abs.(x), :abs, "", [""]) # identical, but a new object each time
    middle(n) = SuperFeature(Feature(x -> x .+ n, Symbol(:plus, n), "", [""]), parent())
    printed(𝒈) = split(sprint(show, MIME("text/plain"), 𝒈), '\n')
    tree = printed(SuperFeatureSet([SuperFeature(𝒇[:sum], parent()), SuperFeature(μ, middle(1)), SuperFeature(σ, middle(2))]))
    @test tree[1:2] == ["SuperFeatureSet (1 → 2 → 3 features)", "└─ abs (3)"]
    @test count(startswith(r"   ├─ (plus1 \(1\)|plus2 \(1\)|sum)$"), tree) == 2
    @test count(startswith(r"   └─ (plus1 \(1\)|plus2 \(1\)|sum)$"), tree) == 1 # only the last branch
    abs2 = SuperFeature(Feature(x -> x .^ 2, :abs, "", [""]), parent()) # named like its own parent
    @test first(printed(SuperFeatureSet(SuperFeature(μ, abs2)))) == "SuperFeatureSet (1 → 1 → 1 features)"
end

@testitem "Features with the same name" setup = [Setup] begin
    𝑓 = Feature(sum, :a, "first", ["k"])
    𝑓₂ = Feature(sum, :a, "second", ["k"])
    𝑔 = Feature(prod, :a, "third", ["k"])
    𝒂, 𝒃 = FeatureSet(𝑓), FeatureSet(μ)

    # * Identical functions: the first is kept
    @test getdescriptions(FeatureSet([𝑓, 𝑓₂])) == ["first"]
    for 𝒈 in (𝑓 + 𝑓₂, 𝒂 + 𝑓₂, 𝒂 ∪ 𝑓₂, vcat(𝒂, 𝒂, 𝒂), reduce(vcat, [𝒂, 𝒂]))
        @test 𝒈 == 𝒂
    end
    @test getnames(𝒂 + 𝒃 + 𝑓₂) == getnames([𝒂; μ; 𝑓₂]) == [:a, :mean]
    @test getnames(𝒂 + SuperFeature(𝑓₂)) == [:a]
    named(n) = SuperFeature(Feature(sum, n, "", ["k"]), μ; name = :a)
    @test length(named(:b) + named(:c)) == 1 # names within a feature do not matter

    # * Different functions: an error, however the set is made
    for h in (
            () -> FeatureSet([𝑓, 𝑔]),
            () -> FeatureSet([sum, prod], [:a, :a], ["", ""], [["k"], ["k"]]),
            () -> SuperFeatureSet([𝑓, 𝑔]),
            () -> SuperFeatureSet([sum, prod], [:a, :a], ["", ""], [["k"], ["k"]], μ),
            () -> 𝑓 + 𝑔, () -> 𝒂 + 𝑔, () -> 𝒂 ∪ 𝑔, () -> union(𝒂, 𝒃, FeatureSet(𝑔)),
            () -> [𝒂; 𝒃; FeatureSet(𝑔)], () -> [𝒂; 𝒃; 𝑔], () -> [𝒂 + 𝒃; 𝑔],
            () -> reduce(vcat, [𝒂, 𝒃, FeatureSet(𝑔)]),
            () -> 𝒂 + SuperFeature(𝑓, μ), # same function, different parents
            () -> map(h -> Feature(getmethod(h), :a, "", ["k"]), 𝒂 + 𝒃),
        )
        @test_throws ArgumentError h()
        @test_throws "two features are named :a" h()
        @test_throws "look different, so refusing to decide" h()
    end

    # * These go by name alone
    @test 𝒂 ∩ 𝑔 == 𝒂
    @test isempty(𝒂 \ 𝑔)

    # * Indexing returns what was asked for
    @test getnames((𝒂 + 𝒃)[[1, 1]]) == [:a, :a]
    @test copy(𝒂 + 𝒃) == 𝒂 + 𝒃
end

@testitem "Parents with the same name" setup = [Setup] begin
    parent1() = Feature(x -> x .+ 1, :p, "", ["k"]) # identical every time
    p, q = parent1(), Feature(x -> 10x, :p, "", ["k"])
    middle(p, name) = SuperFeature(x -> 2x, name, "", ["k"], p)
    y = [1.0, 2.0, 3.0]
    s₁, s₂ = SuperFeature(sum, :s₁, "", ["k"], p), SuperFeature(prod, :s₂, "", ["k"], parent1())

    @test SuperFeatureSet([s₁, s₂])(y) == [9, 24]
    @test (FeatureSet(s₁) + s₂)([y y]) == [9 9; 24 24]

    # * Parents with one name and different functions are each computed
    s₃ = SuperFeature(sum, :s₃, "", ["k"], q)
    @test SuperFeatureSet([s₁, s₃])(y) == [9, 60] == [s₁(y), s₃(y)]
    @test (FeatureSet(s₁) + s₃ + s₂)([y y]) == [9 9; 60 60; 24 24]
    𝒎 = SuperFeatureSet([SuperFeature(μ, middle(p, :m₁)), SuperFeature(σ, middle(q, :m₂))])
    @test 𝒎(y) ≈ [mean(2 .* (y .+ 1)), std(20y)] # parents of parents
    @test_throws "two features are named :s₁" FeatureSet(s₁) + SuperFeature(sum, :s₁, "", ["k"], q)
    @test_throws "two features are named :s₁" FeatureSet(s₁) + SuperFeature(prod, :s₁, "", ["k"], p)
    𝒏 = SuperFeatureSet([SuperFeature(sum, :a, "", ["k"], middle(p, :m)), SuperFeature(sum, :b, "", ["k"], SuperFeature(x -> 3x, :m, "", ["k"], p))])
    @test 𝒏(y) == [18, 27] # middle parents with one name and parent, and different functions

    # * Parents with different names are computed separately, even if they share a function
    draw = Feature(x -> rand(), :r, "", ["k"])
    draws = (draw, Feature(getmethod(draw), :r′, "", ["k"]), SuperFeature(draw, p), SuperFeature(draw, p; merge = true))
    𝒓 = SuperFeatureSet([SuperFeature(identity, n, "", ["k"], r) for (n, r) in zip((:a, :b, :c, :d), draws)])
    @test allunique(𝒓(y))
    both(x) = 1.0
    both(x, y) = 2.0
    𝒃 = SuperFeatureSet([SuperFeature(identity, :a, "", ["k"], Feature(both, :p, "", ["k"])), SuperFeature(identity, :b, "", ["k"], PairwiseFeature(both, :p, "", ["k"]))])
    @test 𝒃(y) == [1, 2] # a plain parent and a pairwise one with the same name and function
    ρ = SuperFeature(Pearson, p) # a pairwise feature with a parent, as a parent and beside other features
    𝒒 = SuperFeatureSet([SuperFeature(x -> 2x, :a, "", ["k"], ρ), s₁, ρ])
    @test 𝒒(y) ≈ [2, 9, 1]
    @test 𝒒([y 2y]) ≈ [2 2; 9 15; 1 1] # each series with itself, as in a `FeatureSet`

    # * Each distinct parent is computed once
    calls = Ref(0)
    counted = Feature(x -> (calls[] += 1; x .+ 1), :p, "", ["k"])
    𝒄 = SuperFeatureSet(
        [
            SuperFeature(f, n, "", ["k"], c) for (f, n, c) in
                zip((sum, prod, maximum, sum), (:a, :b, :c, :d), (counted, q, counted, q))
        ]
    )
    @test 𝒄(y) == [9, 6000, 4, 60]
    @test calls[] == 1
    calls[] = 0
    𝒅 = SuperFeatureSet([SuperFeature(sum, :a, "", ["k"], counted), SuperFeature(sum, :b, "", ["k"], middle(counted, :m))])
    @test 𝒅(y) == [9, 18]
    @test calls[] == 1 # at two levels
    @test 𝒅([y y]) == [9 9; 18 18]
    @test calls[] == 3 # once more for each time series
    calls[] = 0
    copies = [Feature(getmethod(counted), :p, "", ["k"]) for _ in 1:2]
    @test SuperFeatureSet(SuperFeature.([sum, prod], [:a, :b], "", [["k"]], copies))(y) == [9, 24]
    @test calls[] == 1 # built separately

    # * The tree separates parents that are computed separately
    tree(𝒇) = sprint(show, MIME("text/plain"), 𝒇)
    @test occursin("└─ p (2)", tree(SuperFeatureSet([s₁, s₂])))
    @test occursin("├─ p (1)", tree(SuperFeatureSet([s₁, s₃]))) && occursin("└─ p (1)", tree(SuperFeatureSet([s₁, s₃])))
    @test occursin("(1 → 1 → 2 features)", tree(SuperFeatureSet([s₁, SuperFeature(σ, middle(p, :p))]))) # a parent named like its own

    𝒔 = FeatureSet(SuperFeature[s₁, s₂])
    𝒔[2] = s₃
    @test 𝒔(y) == [9, 60]
    @test 𝒔([y y]) == [9 9; 60 60]

    𝒑 = PairwiseSuperFeatureSet([SuperFeature(Pearson, p), SuperFeature(Covariance, p)])
    @test 𝒑(y, [2.0, 1.0, 5.0]) ≈ [cor(y, [2, 1, 5]), cov(y, [2, 1, 5])]
    𝒑[2] = SuperFeature(Covariance, q)
    @test 𝒑(y, [2.0, 1.0, 5.0]) ≈ [cor(y, [2, 1, 5]), 100cov(y, [2, 1, 5])]
    𝒑 = PairwiseSuperFeatureSet([SuperFeature(Pearson, counted), SuperFeature(Covariance, counted)])
    calls[] = 0
    @test 𝒑(y) ≈ [cor(y, y), cov(y, y)]
    @test calls[] == 1 # both series are the same
end

@testitem "Sets of only pairwise features" setup = [Setup] begin
    𝒑, none = FeatureSet([Pearson, Covariance]), 𝒇[1:0]
    𝒔 = PairwiseSuperFeatureSet(SuperFeature.([Pearson, Covariance]))
    for 𝒈 in (
            𝒑 + none, none + 𝒑, SuperFeatureSet(𝒇)[1:0] + 𝒑, 𝒑 ∪ none, reduce(vcat, [𝒑, none]),
            𝒔 + none, 𝒔 + Pearson, SuperFeature(Pearson) + Covariance, map(SuperFeature, 𝒑),
            SuperFeatureSet(𝒑), SuperFeatureSet([Pearson, Covariance]),
        )
        @test 𝒈(X) == 𝒑(X) # each value is a matrix
    end
    @test isempty((none + none)::FeatureSet)
    𝒎 = SuperFeature(μ) + Pearson
    @test 𝒎 isa SuperFeatureSet
    @test 𝒎(x) ≈ [mean(x), 1]
end

@testitem "Feature types with settings" setup = [Setup] begin
    struct Scaled <: AbstractFeature
        method::Function
        name::Symbol
        scale::Float64
    end
    TimeseriesFeatures.getmethod(𝑓::Scaled) = 𝑓.method
    TimeseriesFeatures.getname(𝑓::Scaled) = 𝑓.name
    (𝑓::Scaled)(x::AbstractVector{<:Number}) = 𝑓.scale .* 𝑓.method(x)

    f, g = Scaled(identity, :s, 2.0), Scaled(identity, :s, 3.0) # same name and method
    𝒇 = SuperFeatureSet([SuperFeature(sum, :a, "", [""], f), SuperFeature(sum, :b, "", [""], g)])
    @test 𝒇([1.0, 2.0]) == [6, 9]
    @test length(FeatureSet([f, Scaled(identity, :s, 2.0)])) == 1
    @test_throws "look different, so refusing to decide" FeatureSet([f, g])

    struct Tagged <: AbstractFeature
        name::Symbol
        tags::Vector{String} # a new object in each copy
    end
    TimeseriesFeatures.getname(𝑓::Tagged) = 𝑓.name
    tagged() = Tagged(:t, ["tag"])
    @test length(FeatureSet([tagged(), tagged()])) == 1
    TimeseriesFeatures.Features.operation(𝑓::Tagged) = Tagged, Tuple(𝑓.tags)
    @test length(FeatureSet([tagged(), tagged()])) == 1
end

@testitem "Joining a set to a vector of features" setup = [Setup] begin
    f, g = Feature(sum, :a, "first", ["k"]), Feature(prod, :a, "second", ["k"])
    h = Feature(maximum, :h, "", ["k"])
    𝒂 = FeatureSet([f, h])
    @test_throws "two features are named :a" vcat(𝒂, [g])
    @test_throws "two features are named :a" [𝒂; [g]]
    @test_throws "two features are named :a" vcat(𝒂, [h], FeatureSet(g))
    @test_throws "two features are named :a" vcat(𝒂, h, [g]) # a feature and a vector
    @test_throws "two features are named :a" [𝒂; [h]; g]
    @test_throws "two features are named :a" 𝒂 ∪ [g]
    @test 𝒂 ∪ [h] == 𝒂 && 𝒂 ∪ [h] isa FeatureSet
    @test [𝒂; [f, h]] == [𝒂; h; [f]] == 𝒂
    @test [𝒂; [f, h]] isa FeatureSet && [𝒂; h; [f]] isa FeatureSet
    𝒃 = [𝒂; [Feature(minimum, :m, "", ["k"])]; SuperFeatureSet([SuperFeature(sum, :s, "", ["k"], f)])]
    @test 𝒃 isa SuperFeatureSet
    @test 𝒃([1.0, 2.0, 3.0]) == [6, 3, 1, 6]
end

@testitem "Multidimensional arrays" setup = [Setup] begin
    X = rand(100, 3, 3)
    @test_nowarn 𝒇₁(X)
    @test_nowarn 𝒇₃(X)
    @test_nowarn 𝒇₃[:sum]
    @test_nowarn 𝒇₃(X)[:sum, :, :]
    @test 𝒇₃(X)[:sum] == 𝒇₃(X)[:sum, :, :]
    @test_nowarn 𝒇₃(X)[[:sum, :length], :, :]
    @test 𝒇₃(X)[[:sum, :length]] == 𝒇₃(X)[[:sum, :length], :, :]

    F = @test_nowarn μ(X)
    @test size(F) == (3, 3) # Extra dims are dropped
end

@testitem "Vector of vectors" setup = [Setup] begin
    X = [randn(100) for _ in 1:9]
    @test_nowarn 𝒇₁(X)
    @test_nowarn 𝒇₃(X)
    @test_nowarn 𝒇₃[:sum]
    @test_nowarn 𝒇₃(X)[:sum, :, :]
    @test 𝒇₃(X)[:sum] == 𝒇₃(X)[:sum, :, :]
    @test_nowarn 𝒇₃(X)[[:sum, :length], :, :]
    @test 𝒇₃(X)[[:sum, :length]] == 𝒇₃(X)[[:sum, :length], :, :]
end

@testitem "SuperFeatures" setup = [Setup] begin
    x = rand(1000, 2)
    @test_nowarn TimeseriesFeatures.zᶠ(x)
    μ = SuperFeature(
        mean, :μ, "Mean value of the z-scored time series", ["0"],
        TimeseriesFeatures.zᶠ
    )
    σ = SuperFeature(
        std, :σ, "Standard deviation of the z-scored time series", ["1"],
        TimeseriesFeatures.zᶠ
    )
    𝒇 = SuperFeatureSet([μ, σ])
    @test all(isapprox.(𝒇(x), [0.0 0.0; 1.0 1.0]; atol = 1.0e-9))

    x = randn(1000)
    @test 𝒇(x) isa AbstractFeatureVector
    X = randn(1000, 2000)
    z = 𝒇(X)
    @test z isa AbstractFeatureMatrix

    X = collect.(eachcol(X)) # Vector of vectors
    @test 𝒇(X) isa AbstractFeatureMatrix
    @test z == 𝒇(X)

    # if Threads.nthreads() ≥ 8 # This will only be faster if the machine has a solid number of threads
    #     Z = randn(500000, 1000)
    #     Z = eachcol(Z)
    #     a = @benchmark 𝒇($Z)
    #     b = @benchmark map(𝒇, $Z)
    #     @test median(a.times) ≤ median(b.times) # Check multithreading works
    #     @test a.allocs ≤ b.allocs

    #     c = @benchmark map(𝒇, Chart(), Z)
    # end

    # @test 𝒇₃(X)[[:sum, :length]] == 𝒇₃(X)[[:sum, :length], :]

    @test vcat(𝒇, 𝒇) isa SuperFeatureSet
    @test vcat(𝒇, 𝒇₁) isa SuperFeatureSet

    # @inferred setdiff(𝒇, 𝒇)
    # @inferred setdiff(𝒇, 𝒇₁)
    @test setdiff(𝒇, 𝒇₁) isa SuperFeatureSet

    @test union(𝒇, 𝒇) isa SuperFeatureSet
    @test union(𝒇, 𝒇₁) isa SuperFeatureSet
    @test union(𝒇₁, 𝒇₁) isa FeatureSet

    @test intersect(𝒇, 𝒇) isa SuperFeatureSet
    @test intersect(𝒇, 𝒇₁) isa SuperFeatureSet
    @test isempty(intersect(𝒇, 𝒇₁))
    @test intersect(𝒇₁, 𝒇₁) isa FeatureSet
    @test !(intersect(union(𝒇, 𝒇₁), 𝒇₁) == 𝒇₁) # One's superfeatures, one is features...
    @test isequal(intersect(union(𝒇, 𝒇₁), 𝒇₁), 𝒇₁) # ...but they have the same names
    @test intersect(union(𝒇, 𝒇₁), 𝒇) == 𝒇

    @test setdiff(𝒇₃, 𝒇₂) == 𝒇₃[1:2]
    @test setdiff(𝒇₃, 𝒇₂) isa FeatureSet
    @test setdiff(𝒇 + 𝒇₂, 𝒇₂) isa SuperFeatureSet

    @test SuperFeatureSet(𝒇₁) isa SuperFeatureSet
    @test 𝒇 \ 𝒇[[1]] == 𝒇[[2]] == 𝒇 \ 𝒇[1]
    @test 𝒇₁ == 𝒇₃ \ 𝒇₂ == setdiff(𝒇₃, 𝒇₂)
    @test 𝒇₃ \ 𝒇₂ isa FeatureSet
    @test 𝒇₃ == 𝒇₁ ∪ 𝒇₂ == union(𝒇₁, 𝒇₂)
    @test 𝒇₁ ∪ 𝒇₂ isa FeatureSet
    @test 𝒇₂ == 𝒇₃ ∩ 𝒇₂ == intersect(𝒇₃, 𝒇₂)
    @test 𝒇₃ ∩ 𝒇₂ isa FeatureSet

    @test 𝒇s isa SuperFeatureSet
    @inferred getfeatures(𝒇s)
    _ms = [(@inferred getmethod(f)) for f in 𝒇s]
    ms = @inferred getmethods(𝒇s)
    @test _ms == ms
    @inferred getnames(𝒇s)
    @inferred getkeywords(𝒇s)
    @inferred getdescriptions(𝒇s)
    @inferred size(𝒇s)
end

@testitem "DimArrays" setup = [Setup] begin
    μ = Feature(mean, :mean, "μ", ["distribution"])
    σ = Feature(std, :std, "σ", ["distribution"])
    𝒇₁ = FeatureSet(
        [sum, length], [:sum, :length], ["∑x¹", "∑x⁰"],
        [["distribution"], ["sampling"]]
    )
    𝒇 = FeatureSet([μ, σ]) + 𝒇₁

    m = Dict(:a => "yolo")
    n = "Bert"
    x = DimArray(randn(100), (Dim{:x}(1:100),); metadata = m, name = n)
    @test σ(x) == σ(x |> vec)
    @test 𝒇(x) == 𝒇(x |> vec)
    @inferred 𝒇(x)
    @test DimensionalData.metadata(𝒇(x)) == m
    @test DimensionalData.name(𝒇(x)) == n

    x = DimArray(rand(100, 2), (Dim{:x}(1:100), Dim{:var}(1:2)); name = n, metadata = m)
    @test σ(x) == σ(x |> Matrix)
    @test 𝒇(x).data == 𝒇(x |> Matrix).data
    @test DimensionalData.metadata(𝒇(x)) == m
    @test DimensionalData.name(𝒇(x)) == n
    @test dims(𝒇(x), 2) == dims(x, 2)

    μ = SuperFeature(
        mean, :μ, "Mean value of the z-scored time series", ["0"],
        TimeseriesFeatures.zᶠ
    )
    σ = SuperFeature(
        std, :σ, "Standard deviation of the z-scored time series", ["1"],
        TimeseriesFeatures.zᶠ
    )
    𝒇 = SuperFeatureSet([μ, σ])

    F = @test_nowarn σ(x)
    @test F isa DimArray{<:Float64}
    @test all(F .≈ 1.0)
    F = @test_nowarn μ(x)
    @test all(abs.(F) .< 1.0e-10)

    F = 𝒇(x)
    @test F isa FeatureArray{<:Float64}
    @test F ≈ [0 0; 1 1]
    @test dims(F, 2) == dims(x, 2)

    x = DimArray(
        rand(100, 2, 2), (Dim{:x}(1:100), Dim{:var}(1:2), Y(1:2)); name = n,
        metadata = m
    )
    @test σ(x) == σ(x |> Array)
    @test 𝒇(x).data == 𝒇(x |> Array).data
    @test DimensionalData.metadata(𝒇(x)) == m
    @test DimensionalData.name(𝒇(x)) == n

    μ = SuperFeature(
        mean, :μ, "Mean value of the z-scored time series", ["0"],
        TimeseriesFeatures.zᶠ
    )
    σ = SuperFeature(
        std, :σ, "Standard deviation of the z-scored time series", ["1"],
        TimeseriesFeatures.zᶠ
    )
    𝒇 = SuperFeatureSet([μ, σ])

    F = @test_nowarn σ(x)
    if VERSION ≥ v"1.12.0"
        @inferred σ(x)
    end
    @test all(F .≈ 1.0)
    @test F isa DimArray{Float64}
    @test dims(F, 1) isa Dim{:var}
    @test dims(F, 2) isa Y
    F = @test_nowarn μ(x)
    @test F isa DimArray{Float64}
    @test DimensionalData.metadata(𝒇(x)) == m
    @test DimensionalData.name(𝒇(x)) == n

    F = @inferred 𝒇(x)
    y = parent(x)
    @inferred 𝒇(y)

    @test F isa FeatureArray{<:Float64}
    @test F ≈ cat([0 0; 1 1], [0 0; 1 1], dims = 3)
    @test DimensionalData.metadata(𝒇(x)) == m
    @test DimensionalData.name(𝒇(x)) == n
end

@testitem "ACF and PACF" setup = [Setup] begin
    X = randn(1000, 10)
    _acf = mapslices(
        x -> autocor(x, TimeseriesFeatures.ac_lags; demean = true), X;
        dims = 1
    )
    @test all(AC(X) .== _acf)
    _pacf = mapslices(
        x -> pacf(x, TimeseriesFeatures.ac_lags; method = :regression), X;
        dims = 1
    )
    @test all(Partial_AC(X) .== _pacf)
end

@testitem "PACF superfeatures" setup = [Setup] begin
    X = randn(1000, 10)
    lags = TimeseriesFeatures.ac_lags
    AC_slow = FeatureSet(
        [x -> autocor(x, [ℓ]; demean = true)[1]::Float64 for ℓ in lags],
        Symbol.(["AC_$ℓ" for ℓ in lags]),
        ["Autocorrelation at lag $ℓ" for ℓ in lags],
        [["correlation"] for ℓ in lags]
    )
    AC_partial_slow = FeatureSet(
        [
            x -> pacf(x, [ℓ]; method = :regression)[1]::Float64
                for ℓ in lags
        ],
        Symbol.(["Partial_AC_$ℓ" for ℓ in lags]),
        [
            "Partial autocorrelation at lag $ℓ (regression method)"
                for ℓ in lags
        ],
        [["correlation"] for ℓ in lags]
    )

    @test all(AC_slow(X) .== AC(X))
    @test all(AC_partial_slow(X) .== Partial_AC(X))
    println("\nFeature autocorrelation: ")
    @time AC_slow(X)
    println("\nSuperFeature autocorrelation: ")
    @time AC(X)
    println("\nFeature partial autocorrelation: ")
    @time AC_partial_slow(X)
    println("\nSuperfeature partial autocorrelation: ")
    @time Partial_AC(X)
end

@testitem "Threshold crossings" begin
    using StatsBase
    import TimeseriesFeatures: firstcrossing, firstcrossingacf
    @test isnothing(firstcrossing([0.9, 0.8, 0.7], 0))
    @test isnothing(firstcrossing(Float64[], 0))
    @test firstcrossing([1.0, -1.0], 0) == 1.5
    @test firstcrossing(UInt8[200, 100], UInt8(150)) == 1.5
    @test isnothing(firstcrossingacf([1.0]))
    @test isnan(RAD(Float64[], :τ))

    crossing(r, c) = (k = findfirst(<(c), r); k - 2 + (c - r[k - 1]) / (r[k] - r[k - 1])) # r[1] is lag 0
    x = cos.(2π .* (1:20000) ./ 402)
    @test 100 < crossing(autocor(x, 0:200), 0) < 101 # so it falls on the first lag of the second block
    @test firstcrossingacf(x) ≈ crossing(autocor(x, 0:200), 0)
    z = randn(5001)
    y = z[2:end] .+ 0.3 .* z[1:(end - 1)] # crosses 0.5 before lag 1
    @test firstcrossingacf(y, 0.5) ≈ crossing(autocor(y, 0:3), 0.5)
    ramp = 1.0:150.0
    @test firstcrossingacf(ramp, -0.408) ≈ crossing(autocor(ramp, 0:149), -0.408) # beyond the last full block
    @test firstcrossingacf([1, 0, -1], 0.5) == 0.5 # uncorrelated at lag 1
    @test isnothing(firstcrossingacf([1, -1, 1, -1], -0.9)) # the lowest autocorrelation is -0.75
    @test firstcrossingacf(Float32[1, 2, 3, 4, 5], 0.5f0) isa Float32
    @test_throws MethodError firstcrossingacf([ramp ramp])
end

@testitem "RAD" setup = [Setup] begin
    x = sin.(0.01:0.01:10)
    r = autocor(x, 1:(length(x) - 1))
    τ = TimeseriesFeatures.firstcrossingacf(x)
    @test 161 < τ < 163
    @test_nowarn CR_RAD(x)
    @test isnan(RAD(ones(100), :τ)) # the autocorrelation never crosses zero
end

@testitem "PairwiseFeatures" setup = [Setup] begin
    using LinearAlgebra
    X = randn(100000, 5)
    𝑓 = Pearson
    @test 1.0 == @inferred 𝑓(randn(100))
    f = @test_nowarn 𝑓(X)
    @inferred 𝑓(X)

    # @inferred SuperFeature(𝑓)
    @inferred 𝑓(X)
    @test 𝑓(X) ≈ I(5) atol = 0.05

    X = DimArray(randn(100000, 2), (Dim{:x}(1:100000), Dim{:var}(1:2)))
    f = @test_nowarn 𝑓(X)
    @test dims(f, 1) == dims(X, 2) == dims(f, 2)

    𝒇 = FeatureSet([Pearson, Covariance])
    f = @inferred 𝒇(X)
    f = 𝒇(eachcol(X))
    f = 𝒇(X)
    @test 𝒇(X) isa FeatureArray
    @test 𝒇(X)[1] isa DimArray # * Then stack() them to get a 3D array
    @test stack(𝒇(X)) isa AbstractFeatureArray
    @test cat(𝒇(X); dims = 1) isa AbstractFeatureArray
    @test stack(𝒇(X)) isa FeatureArray
    @test stack(𝒇(X))[:Pearson] isa DimArray
    @test stack(𝒇(X))[:Pearson] ≈ [1 0; 0 1] atol = 0.05

    X = randn(10000, 5)
    f = @inferred 𝒇(eachcol(X))
    f = @inferred 𝒇(X)
    @test f[:Pearson] ≈ I(5) atol = 0.1
    @test f[:Covariance] ≈ cov(X) atol = 1.0e-3

    # ! Now SuperPairwiseFeatureSets
    𝒇 = SuperFeature.(𝒇, [timestwo]) |> PairwiseSuperFeatureSet
    @test 𝒇 isa SuperPairwiseFeatureSet
    # f = @inferred 𝒇(x, x)
    f = @test_nowarn 𝒇(x, x)
    @test f[:Covariance] == Covariance(2.0 * x) # SuperFeature is applied
    f = 𝒇(X)
    @test 𝒇(X) isa FeatureArray

    X = DimArray(randn(100000, 2), (Dim{:x}(1:100000), Dim{:var}(1:2)))
    @test 𝒇(X)[1] isa DimArray # * Then stack() them to get a 3D array
    @test stack(𝒇(X)) isa FeatureArray
    @test stack(𝒇(X))[:Pearson] isa DimArray
    @test stack(𝒇(X))[:Pearson] ≈ [1 0; 0 1] atol = 0.1

    X = randn(100000, 5)
    f = @inferred 𝒇(eachcol(X))
    # f = @inferred 𝒇(X)
    @test f[:Pearson] ≈ I(5) atol = 0.05
    @test f[:Covariance] ≈ cov(2.0 .* X) atol = 1.0e-4
end

# @testitem "MultivariateFeatures" setup=[Setup] begin
#     X = DimArray(randn(100000, 20), (Dim{:x}(1:100000), Dim{:var}(1:20)))
#     @test all(isapprox.(Covariance_svd(X), Covariance(X), atol = 1e-4))
#     @time f1 = Covariance(X) # Much faster
#     @time f2 = Covariance_svd(X) # Much faster
#     @time cov(X) # Faster again
# end

@testitem "AssociationsExt" setup = [Setup] begin
    X = randn(1000, 2)
    F = @test_nowarn MI_Kraskov_NN_20(X)
    @test F[2] < 0.1

    x = sin.(0.01:0.01:10) .^ 2
    y = cos.(0.01:0.01:10) .^ 3
    F = @test_nowarn MI_Kraskov_NN_20([x y])
    @test F[2] > 3
end

@testitem "Super" setup = [Setup] begin
    using StatsBase, TimeseriesFeatures, Test
    𝐱 = rand(1000, 2)
    μ = Feature(mean, :μ, "Mean value of the time series", ["0"])
    σ = Feature(std, :σ, "Standard deviation of the time series", ["1"])
    μ_z = @test_nowarn SuperFeature(μ, TimeseriesFeatures.zᶠ; merge = true)
    σ_z = @test_nowarn SuperFeature(σ, TimeseriesFeatures.zᶠ; merge = true)
    @test μ_z isa SuperFeature
    @test μ_z(𝐱) ≈ [0, 0] atol = 1.0e-13
    𝒇 = SuperFeatureSet([μ_z, σ_z])
    @test all(isapprox.(𝒇(𝐱), [0.0 0.0; 1.0 1.0]; atol = 1.0e-9))

    # Check speed
    μ = [
        Feature(mean, Symbol("μ_$i"), "Mean value of the time series", ["0"])
            for i in 1:100
    ]
    superfeature = @test_nowarn SuperFeatureSet(
        SuperFeature.(
            μ, [TimeseriesFeatures.zᶠ];
            merge = true
        )
    )
    feature = [
        Feature(
                x -> (zscore(x)), Symbol("μ_$i"),
                "Mean value of the time series", ["0"]
            ) for i in 1:100
    ]

    setup = (
        superfeature = SuperFeatureSet(
            SuperFeature.(
                μ, [TimeseriesFeatures.zᶠ];
                merge = true
            )
        );
        𝐱 = rand(1000, 2)
    )
    a = @benchmark superfeature(𝐱; chart = Chart()) setup = setup

    setup = (
        feature = [
            Feature(
                    x -> (zscore(x)), Symbol("μ_$i"),
                    "Mean value of the time series", ["0"]
                )
                for i in 1:100
        ];
        𝐱 = rand(1000, 2)
    )
    b = @benchmark [f(𝐱) for f in feature] setup = setup
    @test median(a.times) < median(b.times) / 1.5

    # using PProf
    # using Profile
    # Profile.clear()
    # # @profile 𝒇(𝐱)
    # # pprof()
    # @profile superfeature(𝐱)
    # pprof()
end

@testitem "PPC" setup = [Setup] begin
    using DimensionalData, DSP, Test, TimeseriesFeatures
    X = randn(1000, 2)
    F = @test_nowarn PPC_Analytic_Phase(X)

    X = DimArray(randn(1000, 2), (Ti(1:1000), Dim{:var}(1:2)))
    F = @test_nowarn Analytic_Phase(X)
    F = @test_nowarn PPC_Analytic_Phase(X)

    x = 0.01:0.01:100
    X = [sin.(x) cos.(x)]
    F = PPC_Analytic_Phase(X)
    @test F ≈ [1 1; 1 1] rtol = 1.0e-3
    @test F == PPC_Analytic_Phase(eachcol(X))

    PFS = PairwiseSuperFeatureSet([PPC_Analytic_Phase, PLV_Analytic_Phase])
    @test PFS isa SuperPairwiseFeatureSet
    @test PFS(x)[1] == PPC_Analytic_Phase(x) == PFS[1](x)
end

@testitem "TimeseriesToolsExt" setup = [Setup] begin
    using StatsBase
    using TimeseriesTools
    x = colorednoise(0.1:0.1:10000)
    @test_nowarn TimeseriesTools.timescale(x; method = :ac_crossing)

    x = set(x, sin.(times(x) ./ 2π))
    τ = TimeseriesTools.timescale(x) # This is 1/4 the period; i.e. the time shift it requires to become anti-phase
    y = TimeseriesTools.TimeseriesBase.Operators.ℬ(x, Int(τ ÷ step(x)))
    @test cor(x, y) ≈ 0 atol = 0.05
    @test isnan(TimeseriesTools.timescale(Timeseries(ones(100), 1:100))) # no crossing
    using DimensionalData.Dates
    y = Timeseries([1.0, 2, 3, 2, 1], Date(2020):Day(1):Date(2020, 1, 5))
    using TimeseriesTools.Unitful: @u_str
    @test TimeseriesTools.timescale(y) ≈ firstcrossingacf(parent(y)) * 86400u"s"
end

@testitem "Calculation type stability" setup = [Setup] begin
    𝒇s = SuperFeature.(𝒇₃) |> SuperFeatureSet

    # * Features
    @inferred getmethod(μ)(x)
    if VERSION ≥ v"1.12.0"
        f = @inferred μ(x)
        @inferred μ(x)
        @inferred μ(xx)
        @inferred μ(X)
    end

    # * Super Features
    @inferred SuperFeature(μ, TimeseriesFeatures.zᶠ)
    𝑓 = SuperFeature(μ, TimeseriesFeatures.zᶠ)
    @test 𝑓(rand(1000)) ≈ 0.0 atol = 1.0e-10
    if VERSION ≥ v"1.12.0"
        @inferred getsuper(𝑓)(x)

        @inferred 𝑓(x)
        @inferred 𝑓(xx)
        @inferred 𝑓(X)
    end

    @test all(abs.(𝑓(xx)) .< 1.0e-10)
    @test all(abs.(𝑓(X)) .< 1.0e-10)

    # * FeatureSets (x, xx, X)
    if VERSION ≥ v"1.12.0"
        @inferred 𝒇₃(x)
        @inferred 𝒇₃(X)
        @inferred 𝒇₃(XX)
        @inferred 𝒇₃(xx)

        @inferred 𝒇₃(x, Any)
        @inferred 𝒇₃(X, Any)
        @inferred 𝒇₃(XX, Any)
        @inferred 𝒇₃(xx, Any)

        # * SuperFeatureSets (x, xx, X)
        @inferred fast(x)
        @inferred fast(X)
        @inferred fast(xx)
        @inferred fast(XX)
    end
end

@testitem "Optional arguments" setup = [Setup] begin
    f = @inferred Feature(mean)
    @test (getmethod(f), getname(f), getdescription(f), getkeywords(f)) == (mean, :mean, "", [""])
    @test getname(Feature(mean, :average)) == :average
    @test getdescription(Feature(mean, :average, "∑x/n")) == "∑x/n"
    @test Feature(μ) === μ # features are functions too

    @test FeatureSet([sum, length])([1, 2, 4]) == [7, 3]
    @test getnames(FeatureSet([sum, length], [:a, :b])) == [:a, :b]
    @test getdescriptions(FeatureSet([sum, length], [:a, :b], ["∑x¹", "∑x⁰"])) == ["∑x¹", "∑x⁰"]
    @test getnames(FeatureSet(sum)) == [:sum]
end

@testitem "Keyword constructors" setup = [Setup] begin
    using Test, TimeseriesFeatures
    methods = [sum, length]
    names = [:sum, :length]
    descriptions = ["∑x¹", "∑x⁰"]
    keywords = [["distribution"], ["sampling"]]

    𝒈 = FeatureSet(; methods, names, descriptions, keywords)
    @test getdescriptions(𝒈) == descriptions
    @test getkeywords(𝒈) == keywords

    super = Feature(identity, :id, "Identity", ["transformation"])
    𝒉 = SuperFeatureSet(; features = methods, names, descriptions, keywords, super)
    @test getdescriptions(𝒉) == descriptions
    @test getkeywords(𝒉) == keywords
end

@testitem "BandPower" setup = [Setup] begin
    using DSP, Statistics, Test, TimeseriesFeatures

    fs = 100
    t = range(0, 10 - 1 / fs; step = 1 / fs)
    y = sin.(2π * 12.5 .* t) |> collect # 12.5 Hz, centred in the [10, 15) band

    𝒇 = BandPower(0:5:50; fs)
    @test 𝒇 isa SuperFeatureSet
    @test length(𝒇) == 10
    @test getnames(𝒇)[1] == :BandPower_100_0_5
    @test getnames(𝒇)[3] == :BandPower_100_10_15

    # * The PSD is shared, so it is computed only once per time series
    @test length(unique(getsuper.(𝒇))) == 1
    @test getname(getsuper(𝒇[1])) == :BandPower_100_PSD

    F = 𝒇(y)
    @test F isa FeatureVector
    @test argmax(F) == 3

    # * Absolute scaling: band powers over [0, fs/2) sum to the mean square (Parseval)
    @test sum(F)≈mean(y .^ 2) rtol=0.05

    # * Bands are half open, so adjacent bands partition their union
    @test sum(BandPower([10, 12.5, 15]; fs)(y))≈F[3] rtol=1.0e-10

    # * Matrix input, one column per time series
    Y = hcat(y, reverse(y), randn(length(y)))
    @test size(𝒇(Y)) == (10, 3)
    @test parent(𝒇(Y)[:, 1]) == parent(F)

    # * A differing `fs` is named apart by default, so combined sets do not alias
    𝒈 = BandPower(0:5:50; fs = 300)
    @test isempty(getnames(𝒇) ∩ getnames(𝒈))
    @test getname(getsuper(𝒈[1])) != getname(getsuper(𝒇[1]))
    @test argmax(𝒈(y)) == 8 # y is 0.125 cycles/sample, so 37.5 Hz at fs = 300
    @test parent((𝒇 + 𝒈)(y)) == [parent(F); parent(𝒈(y))]

    # * A matching `fs` shares one spectrum across different band edges
    𝒌 = BandPower(0:10:50; fs)
    @test isequal(getsuper(𝒌[1]), getsuper(𝒇[1]))
    @test length(unique(getsuper.(𝒇 + 𝒌))) == 1
    @test parent((𝒇 + 𝒌)(y)) == [parent(F); parent(𝒌(y))]

    # * Names carry numeric values, not types, so an equal `fs` or edge of another type aliases
    @test isequal(getsuper(BandPower(0:5:50; fs = 100.0)[1]), getsuper(𝒇[1]))
    @test getnames(BandPower(0.0:5.0:50.0; fs)) == getnames(𝒇)
    @test 𝒇 ∪ BandPower(0.0:5.0:50.0; fs = 100.0) == 𝒇
    𝒉 = BandPower(0:5:10; fs, name = Symbol(:BandPower_, 100), psd = x -> DSP.welch_pgram(x, 64; fs))
    @test getname(getsuper(𝒉[1])) == getname(getsuper(𝒇[1])) # a custom `psd` under the default name
    @test_throws "two features are named :BandPower_100_0_5" 𝒇 + 𝒉
    @test parent((𝒇[3:end] + 𝒉)(y)) == [parent(F)[3:end]; parent(𝒉(y))] # each has its own spectrum

    # * `name` remains overridable, for distinguishing a custom `psd`
    @test getnames(BandPower(0:5:50; fs, name = :Alt))[1] == :Alt_0_5
end

@testitem "Joining wide feature vectors" setup = [Setup] begin
    X = [1 2; 3 0]
    𝒑 = FeatureSet(AbstractFeature[Pearson]) + FeatureSet(Covariance)
    @test 𝒑(X)[:Pearson] ≈ [1 -1; -1 1]
    @test 𝒑(X)[:Covariance] == [2 -2; -2 2]
    @test 𝒑(X[:, 1], X[:, 2]) ≈ [-1, -2]

    calls = Ref(0)
    p = Feature(x -> (calls[] += 1; sum(x)), :total)
    part(n) = FeatureSet(AbstractFeature[SuperFeature(identity, n, "", [""], p)])
    𝒈 = part(:a) + part(:b)
    @test 𝒈 isa SuperFeatureSet
    @test 𝒈(1:3) == [6, 6]
    @test calls[] == 1
    @test_throws ArgumentError reduce(vcat, FeatureSet[])
end

@testitem "Parents before children" setup = [Setup] begin
    events = Symbol[]
    p = Feature(x -> (push!(events, :p); sum(x)), :p)
    q = SuperFeature(x -> (push!(events, :q); 2x), :q, "", [""], p)
    child(n, parent) = SuperFeature(x -> (push!(events, n); x), n, "", [""], parent)
    𝒈 = SuperFeatureSet([child(:a, p), child(:b, q)])
    @test 𝒈(1:3) == [6, 12]
    @test events == [:p, :q, :a, :b]
end

@testitem "Custom super features and sets" setup = [Setup] begin
    struct Derived <: TimeseriesFeatures.SuperFeatures.AbstractSuperFeature
        name::Symbol
        parent::Feature
    end
    TimeseriesFeatures.getname(f::Derived) = f.name
    TimeseriesFeatures.getsuper(f::Derived) = f.parent
    TimeseriesFeatures.getfeature(::Derived) = Identity
    calls = Ref(0)
    p = Feature(x -> (calls[] += 1; sum(x)), :total)
    𝒈 = FeatureSet([Derived(:a, p), Derived(:b, p)])
    @test 𝒈(1:5) == [15, 15]
    @test calls[] == 1

    struct Library <: AbstractFeatureSet
        features::Vector{Feature}
    end
    TimeseriesFeatures.getfeatures(s::Library) = s.features
    lib = filter(==(μ), Library([μ, σ]))
    @test lib isa Library
    @test getfeatures(lib) == [μ]
end

@testitem "Unknown crossing positions" setup = [Setup] begin
    @test isnan(firstcrossing([NaN, 1.0, -2.0]))
    @test isnan(firstcrossing([1.0, 2.0], NaN))
    @test isnan(firstcrossing([1.0, NaN, -1.0]))
    @test firstcrossing([1.0, NaN, 1.0, -1.0]) == 3.5
    @test isnothing(firstcrossing([1.0, NaN, 2.0]))
end

@testitem "Phase series and differences" setup = [Setup] begin
    δ = [0.0, π, π / 2]
    D = [δ zeros(3)]
    𝒑 = SuperFeatureSet([PPC, PLV])
    @test PPC(δ) == PLV(δ) == 1
    @test 𝒑(δ) == [1, 1]
    @test FeatureSet([PPC, PLV])(δ) == [1, 1]
    @test_throws "equal lengths" 𝒑([δ, [0.0, π]])
    @test_throws "equal lengths" PLV(δ, [0.0])
    d = DimArray(δ, Ti(1:3); name = :trace, metadata = (trial = 1,), refdims = (Y(2),))
    F = 𝒑(d)
    @test DimensionalData.name(F) == :trace
    @test DimensionalData.metadata(F) == (trial = 1,)
    @test refdims(F) == (Y(2),)

    ppc(x) = mean([cos(x[i] - x[j]) for i in eachindex(x) for j in 1:(i - 1)])
    plv(x) = abs(sum(cis, x)) / length(x)
    a, b = TimeseriesFeatures.PPC_difference, TimeseriesFeatures.PLV_difference
    @test a isa Feature && b isa Feature
    @test a(δ) ≈ ppc(δ)
    @test b(δ) ≈ plv(δ)
    @test a(D) ≈ [ppc(δ), 1]
    @test b(D) ≈ [plv(δ), 1]
    @test getnames(a + b) == [:PPC_difference, :PLV_difference]
    @test (a + b)(δ) ≈ [ppc(δ), plv(δ)]
    @test (a + b)(D) ≈ [ppc(δ) 1; plv(δ) 1]
    @test (𝒑 + a + b)(D) ≈ [1 1; 1 1; ppc(δ) 1; plv(δ) 1]
end

@testitem "Z-score precision" setup = [Setup] begin
    using TimeseriesTools.Unitful: @u_str
    using TimeseriesFeatures: z_score
    for off in (0, 1000, 10^7), T in (Float16, Float32, Int)
        T == Float16 && off > 1000 && continue
        y = T.(off .+ repeat([0, 1, 0, 2], 256))
        b = BigFloat.(y)
        c = b .- sum(b) / length(b)
        z = c ./ sqrt(sum(abs2, c) / (length(b) - 1))
        @test z_score(y) isa Vector{Float64}
        @test z_score(y) ≈ z rtol = 1.0e-8
    end
    @test isempty(z_score(Float32[]))
    @test z_score(x) == (x .- mean(x)) ./ std(x)
    @test eltype(z_score(BigFloat[1, 2, 3])) === BigFloat
    @test z_score(Float32[1, 2, 3]u"m") ≈ [-1, 0, 1]
    d = DimArray(Float32[1, 2, 3], Ti(1:3))
    @test dims(z_score(d)) == dims(d)
    @test eltype(z_score(d)) === Float64
end

@testitem "Charted pairwise sets" setup = [Setup] begin
    X = [1 2; 3 0]
    d = DimArray(X, (Ti(1:2), Dim{:channel}([:a, :b])))
    for 𝒑 in (FeatureSet([Pearson]), SuperFeatureSet([Pearson]), PairwiseSuperFeatureSet([SuperFeature(Pearson)]))
        for chart in (Chart(Sequential()), Chart(Threaded()))
            for series in (X, collect(eachcol(X)), d)
                @test 𝒑(series; chart) == 𝒑(series)
                @test only(𝒑(series; chart)) ≈ [1 -1; -1 1]
            end
            @test dims(only(𝒑(d; chart))) == (dims(d, 2), dims(d, 2))
        end
    end
end

@testitem "Pairwise subsets" setup = [Setup] begin
    X = [0.0 0; π 0]
    m = SuperFeatureSet([PPC, μ])
    for s in (m[1:1], map(identity, m[1:1]), filter(==(m[1]), m), m ∩ PPC, setdiff(m, m[2:2]), m[1:1] ∪ PPC)
        @test only(s(X)) ≈ [1 -1; -1 1]
    end
end

@testitem "Calendar and fixed time steps" setup = [Setup] begin
    using DimensionalData.Dates
    using TimeseriesTools: Timeseries, timescale
    using TimeseriesTools.Unitful: @u_str
    z = [1.0, 1, 0, 0, -1, -1]
    t(x, Δ) = timescale(Timeseries(x, range(DateTime(2020); step = Δ, length = length(x))))
    for (Δ, seconds) in ((Week(1), 604800), (Day(1), 86400), (Hour(2), 7200), (Second(1), 1), (Millisecond(2), 0.002))
        a, b, c = t(z, Δ), t([1.0, 0, -1, 0], Δ), t(ones(6), Δ)
        @test a ≈ 2seconds * u"s"
        @test b ≈ seconds * u"s"
        @test isnan(c)
        @test typeof(a) == typeof(b) == typeof(c)
        y = Timeseries(z, range(DateTime(2020); step = Δ, length = 6))
        f = timescale(y, Val(:ac_crossing); threshold = 0.75) # r(0) = 1, r(1) = 1/2
        @test f ≈ 0.5seconds * u"s"
        @test typeof(f) == typeof(a)
    end
    for Δ in (Month(1), Year(1))
        @test t(z, Δ) == 2Δ
        @test isnan(t(ones(6), Δ))
        y = Timeseries(z, range(DateTime(2020); step = Δ, length = 6))
        @test_throws "fractional" timescale(y, Val(:ac_crossing); threshold = 0.75)
    end
end

@testitem "BandPower numeric arguments" setup = [Setup] begin
    a = BandPower(0:1; fs = 64)
    for fs in (64.0f0, big(64), 64 // 1, big(64.0))
        @test length(a ∪ BandPower(0:1; fs)) == 1
        b = a + BandPower(1:2; fs)
        @test occursin("(1 → 2 features)", sprint(show, MIME("text/plain"), b))
    end
    @test length(a ∪ BandPower(Float32[-0.0, 1]; fs = 64)) == 1
    @test length(BandPower([0, 1 // 2]) ∪ BandPower([0.0, 0.5])) == 1
    @test getnames(BandPower(Float32[0.1, 0.5]; fs = 44.1f0)) == [Symbol("BandPower_44.1_0.1_0.5")]
    @test length(BandPower([0, 10, 10, 20])) == 3
    @test_throws ArgumentError BandPower([0, 1, 1, 1, 2])
    @test_throws "band" BandPower([0, 1, 2, 0, 1])
    fs = Int64(2)^54
    edges = [fs ÷ 2, fs ÷ 2 + 1]
    y = [1.0, -1.0] # all power at the Nyquist frequency
    @test only(BandPower(edges; fs, psd = x -> DSP.periodogram(x; fs))(y)) ≈ 1
    @test only(BandPower(edges; fs)(repeat(y, 16))) ≈ 0.5 # four-sample Hann window
end

@testitem "Stacked cell dimensions" setup = [Setup] begin
    a = DimArray([1, 2], Ti(1:2))
    for b in (DimArray([3, 4], Ti(5:6)), DimArray([3, 4], Y(1:2)))
        @test_throws DimensionMismatch stack(FeatureArray([a, b], [:f, :g]))
        @test_throws DimensionMismatch stack(FeatureArray(reshape([a, b], 1, 2), [:f]))
    end
    F = FeatureArray(fill(a, 1, 2), [:f]; name = :run, metadata = (trial = 1,), refdims = (Y(2),))
    @test_throws ArgumentError stack(FeatureArray(Vector{Int}[], Symbol[]))
    S = stack(F)
    @test S[:f, 2, At(2)] == 2
    @test DimensionalData.name(S) == :run
    @test DimensionalData.metadata(S) == (trial = 1,)
    @test refdims(S) == (Y(2),)
end

@testitem "Crossings of dates and numbers" setup = [Setup] begin
    using DimensionalData.Dates
    using TimeseriesTools.Unitful: @u_str
    for (a, Δ) in ((Date(2020), Day(1)), (DateTime(2020), Hour(1)), (Time(1), Minute(1)), (Second(1), Second(1)))
        @test firstcrossing([a, a + 2Δ], a + Δ) == 1.5
    end
    @test firstcrossing([2 // 3, -1 // 3]) === 5 // 3
    @test firstcrossing([1, -1]) === 1.5
    @test firstcrossing(big.([1, -1])) isa BigFloat
    @test firstcrossing([1, 3], 2.0f0) === 1.5f0
    @test firstcrossing(UInt8[200, 100], 150) == 1.5
    @test firstcrossing(Int8[126, -120], Int8(3)) == 1.5
    for n in (Int64(2)^54, big(2)^300)
        @test firstcrossing([n, n + 3], n + 2) ≈ 5 / 3
        @test firstcrossing([n, n + 2]u"ms", (n + 1)u"ms") == 1.5
    end
    @test firstcrossing([typemax(UInt128), UInt128(0)], typemax(UInt128) ÷ 3) ≈ 5 / 3
    @test firstcrossing([1, 3]u"s", 2000u"ms") == 1.5
end

@testitem "Pairwise names and return types" setup = [Setup] begin
    X = [1 2; 3 0]
    @test SuperFeatureSet([Pearson, Covariance])(X, :Covariance) == [2 -2; -2 2]
    𝒑 = SuperFeatureSet([PPC])
    D = [0.0 0; π 0]
    for series in (D, collect(eachcol(D)))
        @test only(𝒑(series, Float32)) isa Matrix{Float32}
        @test only(𝒑(series, Float32)) ≈ [1 -1; -1 1]
    end
    s = FeatureSet([Pearson, Covariance]) ∪ FeatureSet(Feature[])
    @test s([1.0, 2.0, 3.0]) ≈ [1, 1]
    @test s(X; chart = Chart())[:Covariance] == [2 -2; -2 2]
end

@testitem "Shared input" setup = [Setup] begin
    y = copy(x)
    for f in (AC, Partial_AC, CR_RAD, CR_RAD_raw, TimeseriesFeatures.zᶠ, BandPower(0:2), PPC_Analytic_Phase, PLV_Analytic_Phase)
        f(x)
        @test x == y
    end
    calls = Ref(0)
    p = Feature(x -> (calls[] += 1; copy(x)), :buffer)
    𝒑 = SuperFeatureSet([SuperFeature(PPC, p), SuperFeature(PLV, p)])
    @test 𝒑([0.0 0; π 0])[:PPC] ≈ [1 -1; -1 1]
    @test calls[] == 2

    calls[] = 0
    q = SuperFeature(sum, :sum, "", [""], p)
    𝒈 = FeatureSet(SuperFeature[SuperFeature(first, :a, "", [""], p), SuperFeature(identity, :b, "", [""], q)])
    @test 𝒈([1 2; 3 4]) == [1 2; 4 6]
    @test calls[] == 2
end

@testitem "Mapping repeated names" setup = [Setup] begin
    s = FeatureSet([μ, σ])[[1, 2, 1]]
    @test getnames(map(identity, s)) == [:mean, :std, :mean]
    @test getnames(map(SuperFeature, s)) == [:mean, :std, :mean]
    s[2] = Feature(sum, :mean)
    @test getfeatures(map(identity, s)) == [μ, s[2], μ]
    @test_throws ArgumentError map(f -> Feature(getmethod(f), :same), 𝒇₂)
    @test_throws ArgumentError map(f -> Feature(getmethod(f), :mean), 𝒇₂)
    @test length(map(Returns(μ), 𝒇₂)) == 2
end

@testitem "Rebuilt features" setup = [Setup] begin
    struct Settings{T}
        weights::T
        label::String
    end
    weighted(s) = x -> sum(x .* s.weights) + length(s.label)
    make(w) = Feature(abs ∘ weighted(Settings(w, join(["a", "b"]))), :score)
    @test length(make([1, 2]) + make([1, 2])) == 1
    @test_throws ArgumentError make([1, 2]) + make([1, 3])
    @test_throws ArgumentError make([1, 2]) + make([1.0, 2.0])
    labelled(t) = make(DimArray([1, 2], Ti(t)))
    @test length(labelled(1:2) + labelled(1:2)) == 1
    @test_throws ArgumentError labelled(1:2) + labelled(5:6)
    window(w) = BandPower(0:1; psd = x -> welch_pgram(x, 64; window = w))
    @test length(window(hanning(64)) ∪ window(hanning(64))) == 1
    state(v) = Feature(x -> (v, x), :state)
    for new in (() -> Ref(1), () -> Dict(:a => 1), () -> IOBuffer(), () -> StatsBase.Random.Xoshiro(1))
        v = new()
        @test length(state(v) + state(v)) == 1
        @test_throws ArgumentError state(v) + state(new())
        @test_throws ArgumentError state([v]) + state([new()])
    end
    @test_throws ArgumentError Feature(x -> sum(x), :s) + Feature(x -> sum(x), :s)
    @test length(FeatureSet(AbstractFeature[μ]) ∪ FeatureSet(AbstractFeature[SuperFeature(μ)])) == 1

    calls = Ref(0)
    parentof(w) = Feature(x -> (calls[] += 1; x .* w), :weighted)
    for q in (parentof([1, 2]), SuperFeature(parentof([1, 2])))
        calls[] = 0
        s = SuperFeatureSet([SuperFeature(μ, parentof([1, 2])), SuperFeature(σ, q)])
        @test s([1, 2]) ≈ [2.5, sqrt(4.5)]
        @test calls[] == 1
    end
end

@testitem "Feature storage" setup = [Setup] begin
    function filled()
        s = FeatureSet(Vector{Feature}(undef, 2))
        s[1], s[2] = μ, σ
        return getnames(s)
    end
    @test filled() == [:mean, :std]
    v = Vector{Feature}(undef, 3)
    v[1], v[3] = μ, Feature(sum, :mean)
    @test_throws ArgumentError FeatureSet(v)

    struct Tagged <: AbstractFeature
        name::String
    end
    TimeseriesFeatures.getname(f::Tagged) = f.name
    TimeseriesFeatures.getmethod(::Tagged) = sum
    @test getnames(FeatureSet([Tagged("total")])) == ["total"]
    @test FeatureSet([Tagged("total")])(1:3) == [6]

    s = FeatureSet(SuperFeature[SuperFeature(PPC)])
    @test eltype(s) === SuperFeature
    @test only(s([0.0 0; π 0])) ≈ [1 -1; -1 1]
    @test (s[1] = SuperFeature(μ)) isa SuperFeature
    @test s([1 2; 3 4]) == [2 3]
    a, b = FeatureSet(Feature[]), FeatureSet(SuperFeature[])
    @test a ∪ b isa SuperFeatureSet
    @test b ∪ a isa SuperFeatureSet
    t = FeatureSet(Identity) ∪ a
    @test (t[1] = Feature(sum)) isa Feature
    @test t([1, 2]) == [3]
end

@testitem "Short series and inference" setup = [Setup] begin
    using TimeseriesTools: Timeseries, timescale
    @test_throws "τ must be an integer" RAD([1.0], 0.75)
    @test RAD(Float32[1], 0, false) === NaN32
    @test RAD(ones(Float32, 6), :τ) === NaN32
    @test timescale(Timeseries(ones(Float32, 6), 1:6)) === NaN32
    if VERSION ≥ v"1.12.0"
        z = Float32[1, 1, 0, 0, -1, -1]
        @test (@inferred CR_RAD_raw(z)) isa Float32
        @test (@inferred timescale(Timeseries(z, 1:6))) === 2.0f0
        @test (@inferred FeatureSet([SuperFeature(Identity)])) isa SuperFeatureSet
        @test (@inferred (AC + CR_RAD)(X)) isa FeatureArray{Float64, 2}
        F = FeatureArray(BitVector([1, 0]), [:a, :b])
        @test parent(@inferred F[[:b, :a]]) == BitVector([0, 1])
    end
end
