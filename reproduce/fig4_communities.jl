#!/usr/bin/env julia
# Fig. 4: writes the communities whose worst perturbations are searched, one JSON file each.
#
#   julia --project=. reproduce/fig4_communities.jl COMMUNITIES_DIR [MOST]      (MOST: only the first ones of each batch)
#
# They are communities of 20 species from the batches of Fig. 3 with sigma = 4, rho = 0 and mu = -6 or 6, listed in
# inputs/fig4_communities.tsv by the seed of the batch and the number of the pool they are assembled from.  The list
# holds the communities with a fold among their 128 random directions and, as a check, six that have none (three for each
# mu).  Of every batch it covers the pools up to the last one listed.  `search_name` and `search_number` only seed the
# random numbers of the search.

include(joinpath(@__DIR__, "saturating_communities.jl"))

function main_fig4_communities(out_dir, most=typemax(Int))
    batches = Dict((b.mu, b.seed) => b for b in saturating_batches() if (b.sigma, b.rho, b.richness) == (4, 0, 20))
    written = Dict{Any,Int}()
    for (mu, seed, pool, name, number) in eachrow(readdlm(joinpath(@__DIR__, "..", "inputs", "fig4_communities.tsv"), '\t'; skipstart=1))
        (written[mu, seed] = get(written, (mu, seed), 0) + 1) <= most || continue
        c = saturating_community(batches[mu, seed], pool)
        c === nothing && error("no community of 20 species is assembled from pool $pool (mu = $mu, seed $seed)")
        info = Dict{String,Any}("search_name" => name, "search_number" => number)
        write_community(joinpath(out_dir, "mu$(mu)_seed$(seed)_pool$(pool).json"), Community(c.p, c.x_star, c.U, info))
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && main_fig4_communities(ARGS[1], parse.(Int, ARGS[2:end])...)
