#!/usr/bin/env julia
# The nonlinearity alpha_eff (the nonlocal metric of Supplementary Sec. 4.3) of every community of a folder and its fold
# probability, both from its boundary scan, and the local measure of nonlinearity it is compared with there.
#
#   julia --project=. pipeline/alpha_eff.jl COMMUNITIES_DIR SCANS_DIR OUT.tsv

include(joinpath(@__DIR__, "..", "models", "all.jl"))
using Statistics

# --- The per-capita growth rates over the region ---

# The state v and the rates of the region, for a state z of the tracked system: the abundances and their per-capita
# growth rates.
region_state(p::CommunityModel, z) = abundances(p, z)
region_rates(p::CommunityModel, v) = per_capita_rates(p, v)
unstressed_growth_rates(p::CommunityModel) = region_rates(p, zeros(n_variables(p)))       # the rates at zero abundance

# The saturating model is measured in the form of a GLV model with higher-order interactions.
region_state(p::Zenari2026, y) = y
region_rates(p::Zenari2026, y) = (1 .- y) .* (1 .+ p.A * y ./ p.h) .- y ./ p.h

# The growth rate that is stressed, where it is not the rate at zero abundance: a term of the rates has no limit there
# (Hatton, Gao), or ecosystem engineers multiply it (Mougi).
unstressed_growth_rates(p::Hatton2024) = fill(-p.z, p.n)
unstressed_growth_rates(p::Gao2016) = fill(-1.0, p.n)
unstressed_growth_rates(p::Mougi2024) = p.r

# Resources in a chemostat are not species: the rates of the consumers at the resources' equilibrium.
region_state(p::Letten2019, z) = z[species(p)]
region_rates(p::Letten2019, v) =
    per_capita_rates(p, p.supply == "logistic" ? v : [v; chemostat_resources(p, v)])[species(p)]
unstressed_growth_rates(p::Letten2019) = region_rates(p, zeros(length(species(p))))

function chemostat_resources(p::Letten2019, N)
    return map(axes(p.k, 2)) do j
        excess(R) = p.d * (1 - R) - sum(p.Q[i, j] * p.mu * R / (p.k[i, j] + R) * N[i] for i in eachindex(N))
        slope(R) = -p.d - sum(p.Q[i, j] * p.mu * p.k[i, j] / (p.k[i, j] + R)^2 * N[i] for i in eachindex(N))
        lo, hi = 0.0, 1.0                                           # `excess` decreases with R
        while (R = (lo + hi) / 2; lo < R < hi)
            excess(R) > 0 ? (lo = R) : (hi = R)
        end
        for _ in 1:2                                                # Newton steps, for the derivatives with respect to N
            hi -= excess(hi) / slope(hi)
        end
        hi
    end
end

# --- alpha_eff ---

"""
The corners of the region (columns): x_star, and the state just before the boundary of every direction that meets one.
"""
function region_corners(p, x_star, directions)
    corners = [region_state(p, tracked(p, x_star))]
    for d in directions
        d["flag"] in ("negative", "fold", "unstable") || continue
        v = region_state(p, Float64.(d["x_preboundary"]))
        all(>(0), v) || error("a state before a boundary has an abundance that is not positive")
        push!(corners, v)
    end
    return reduce(hcat, corners)
end

"Random points of the region: averages of its corners with Dirichlet weights."
random_points(rng, corners) =
    corners * rand(rng, Dirichlet(size(corners, 2), ALPHA_EFF_CONCENTRATION), ALPHA_EFF_POINTS)

"""
The share of the variation of the per-capita growth rates over the points (columns of X) that no affine function
explains.  The rate of every species is measured relative to its growth rate without stress.
"""
function nonlinearity(p, X)
    Y = reduce(hcat, (region_rates(p, v) for v in eachcol(X)))
    Y ./= abs.(unstressed_growth_rates(p))
    design = [ones(size(X, 2)) transpose(X)]
    residual = transpose(Y) - design * (design \ transpose(Y))
    return sum(abs2, residual) / sum(abs2, Y .- mean(Y; dims=2))
end

function alpha_eff(p, x_star, directions)
    corners = region_corners(p, x_star, directions)
    size(corners, 2) > 1 || return NaN
    return nonlinearity(p, [random_points(MersenneTwister(ALPHA_EFF_SEED), corners) corners])
end

# --- The local measure ---

"""
Q / (P + Q), with P and Q the mean magnitudes of the first- and second-order terms of the Taylor expansion of the
per-capita growth rates at x_star, at the scale of x_star.
"""
function alpha_taylor(p, x_star)
    v = p isa Letten2019 ? x_star[species(p)] : x_star
    rates(v) = p isa Letten2019 ? region_rates(p, v) : per_capita_rates(p, v)
    along(t) = rates((1 + t) .* v)
    first_order = ForwardDiff.derivative(along, 0.0)
    second_order = ForwardDiff.derivative(t -> ForwardDiff.derivative(along, t), 0.0) ./ 2
    P, Q = mean(abs, first_order), mean(abs, second_order)
    return Q / (P + Q)
end

function main(communities_dir, scans_dir, out)
    mkpath(dirname(abspath(out)))
    open(out, "w") do io
        println(io, "community\talpha_eff\talpha_taylor\tfold_probability")
        for file in community_files(communities_dir)
            c = read_community(file)
            directions = only(read_json(joinpath(scans_dir, basename(file)))["scans"])["directions"]
            folds = count(d -> d["flag"] == "fold", directions) / length(directions)
            println(io, join((splitext(basename(file))[1], alpha_eff(c.p, c.x_star, directions),
                              alpha_taylor(c.p, c.x_star), folds), '\t'))
        end
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS...)
