#!/usr/bin/env julia
# Fig. 4, one community: follows every perturbation of its five searches and its 128 random directions to the first
# crossing, finds the state after every fold, compares the worst perturbations with typical ones of the same stress, and
# lowers the stress again after the worst ones.
#
#   julia --project=. reproduce/fig4_community.jl COMMUNITY.json SEARCHES_DIR OUT_DIR
#
# SEARCHES_DIR holds the output of pipeline/worst_perturbations.py, named <community>_r<repeat>.json.
# Writes OUT_DIR/<community>.tsv, one line per fold:
#   source        where the perturbation comes from: `start` (level 0 of a search: a typical perturbation), `search` (a
#                 higher level), `scan` (the 128 random directions) or `extra` (typical ones drawn for the comparison)
#   delta, lost   stress at the fold and number of species lost after it (empty if the state could not be determined)
#   state         rest, cycle or undetermined
#   evenness, mean_change    of the perturbation delta u: (sum u)^2 / n and delta mean(u)
#   worst_for     the k for which this is the worst perturbation: the smallest one that removes at least k species
#   compared_with the k whose worst perturbation this typical one is compared with
#   outcome, hysteresis      of the return run (worst perturbations only)

include(joinpath(@__DIR__, "..", "pipeline", "boundary_scan.jl"))
include(joinpath(@__DIR__, "..", "pipeline", "state_after_fold.jl"))
include(joinpath(@__DIR__, "..", "pipeline", "return_after_fold.jl"))

const REPEATED_SEARCHES = 5
const WINDOW            = 1.25        # a typical perturbation is compared if its stress is within this factor of the worst's
const COMPARED          = 10          # typical perturbations needed for every worst one
const DRAWS_AT_ONCE     = 1_000
const MOST_DRAWS        = 200_000

@kwdef mutable struct Fold
    source::Symbol
    u::Vector{Float64}
    delta::Float64
    after::Attractor
    lost::Union{Int,Nothing} = species_lost(after)
    worst_for::Vector{Int} = Int[]
    compared_with::Vector{Int} = Int[]
    outcome::Union{Symbol,Nothing} = nothing
    hysteresis::Float64 = NaN
end

"The fold along u with the state after it, or `nothing` if the first crossing is not a fold or `wanted(stress)` is false."
function fold_along(p, ws, z_star, u, source; wanted=_ -> true)
    crossing = scan_direction(ws, z_star, u)
    crossing.flag === :fold && wanted(crossing.delta_c) || return nothing
    x_fold = abundances(p, crossing.x_boundary)
    after = state_after_fold(p, x_fold, crossing.delta_c * (1 + RELEASE) .* u)
    return Fold(; source, u, delta=crossing.delta_c, after)
end

"The distinct perturbations of the searches of a community, with their source."
function searched_perturbations(searches_dir, name)
    source = Dict{Vector{Float64},Symbol}()
    for r in 0:REPEATED_SEARCHES-1
        levels = read_json(joinpath(searches_dir, "$(name)_r$r.json"))["levels"]
        for (k, level) in enumerate(levels), u in level
            k == 1 ? (source[Float64.(u)] = :start) : get!(source, Float64.(u), :search)
        end
    end
    return sort!(collect(source); by=first)
end

"Marks, for k = 1, 2, ..., the fold at the smallest stress among those that remove at least k species."
function mark_worst!(folds, n)
    for k in 1:n
        candidates = filter(f -> f.lost !== nothing && f.lost >= k, folds)
        isempty(candidates) || push!(argmin(f -> f.delta, candidates).worst_for, k)
    end
    return filter(f -> !isempty(f.worst_for), folds)
end

near(f, worst) = worst.delta / WINDOW <= f.delta <= worst.delta * WINDOW

# FNV-1a hash: the seed of a set of draws
hash_fnv(text) = foldl((h, c) -> (h ⊻ UInt64(c)) * 0x00000100000001b3, codeunits(text); init=0xcbf29ce484222325)

"""
Typical perturbations to compare with the worst ones: the starts of the searches and, where these are fewer than
`COMPARED`, the folds along further random directions.
"""
function compare_with_typical!(folds, worst, p, ws, z_star, info)
    compared = zeros(Int, length(worst))
    for (i, w) in enumerate(worst), f in folds
        f.source === :start && f !== w && f.lost !== nothing && near(f, w) || continue
        append!(f.compared_with, w.worst_for)
        compared[i] += 1
    end
    for set in 0:MOST_DRAWS÷DRAWS_AT_ONCE-1
        all(>=(COMPARED), compared) && break
        rng = Xoshiro(hash_fnv("$(info["search_name"]):$(info["search_number"]):$set:20261208"))
        for _ in 1:DRAWS_AT_ONCE
            u = -normalize(randn(rng, length(z_star)))
            short(delta) = [i for i in eachindex(worst) if compared[i] < COMPARED && near((; delta), worst[i])]
            f = fold_along(p, ws, z_star, u, :extra; wanted=!isempty ∘ short)
            (f === nothing || f.lost === nothing) && continue
            for (i, w) in enumerate(worst)
                near(f, w) || continue
                append!(f.compared_with, w.worst_for)
                compared[i] += 1
            end
            push!(folds, f)
        end
    end
end

function main_fig4(community_file, searches_dir, out_dir)
    name = first(splitext(basename(community_file)))
    c = read_community(community_file)
    p, n, ws, z_star = c.p, length(c.x_star), scan_workspace(c.p), tracked(c.p, c.x_star)
    perturbations = [searched_perturbations(searches_dir, name); [u => :scan for u in eachcol(c.U)]]
    folds = Fold[f for f in (fold_along(p, ws, z_star, Vector(u), source) for (u, source) in perturbations) if f !== nothing]
    worst = mark_worst!(folds, n)
    compare_with_typical!(folds, worst, p, ws, z_star, c.info)
    for f in worst
        f.outcome, delta_return = return_after_fold(p, c.x_star, f.u, f.delta, f.after)
        f.hysteresis = f.outcome === :returned ? 1 - delta_return / f.delta : f.outcome === :not_returned ? 1.0 : NaN
    end

    mkpath(out_dir)
    out = joinpath(out_dir, name * ".tsv")
    blank(v) = v === nothing || v isa Float64 && isnan(v) ? "" : v
    open(out * ".tmp", "w") do io
        println(io, join(["source", "delta", "lost", "state", "evenness", "mean_change", "worst_for", "compared_with",
                          "outcome", "hysteresis"], '\t'))
        for f in folds
            println(io, join([f.source, f.delta, blank(f.lost), f.after.kind, sum(f.u)^2 / n, f.delta * sum(f.u) / n,
                              join(f.worst_for, ','), join(f.compared_with, ','), blank(f.outcome), blank(f.hysteresis)], '\t'))
        end
    end
    mv(out * ".tmp", out; force=true)
end

abspath(PROGRAM_FILE) == @__FILE__() && main_fig4(ARGS...)
