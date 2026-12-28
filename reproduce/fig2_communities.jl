#!/usr/bin/env julia
# The random communities of Fig. 2b,c: 50 for every number of species from 4 to 20, each with 128 stress directions,
# to be scanned at every HOI strength alpha.
#
#   julia --project=. reproduce/fig2_communities.jl OUT_DIR

include(joinpath(@__DIR__, "..", "models", "all.jl"))

function main(out_dir; richness=4:20, n_communities=50, seed=3000014)
    rng = MersenneTwister(seed)
    for n in richness, id in 1:n_communities
        p = random_hoi_community(rng, n)
        U = random_directions(rng, n, N_DIRECTIONS)
        name = "n$(lpad(n, 2, '0'))_$(lpad(id, 2, '0')).json"
        write_community(joinpath(out_dir, name), Community(p, ones(n), U, Dict{String,Any}("alphas" => ALPHA_GRID)))
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS...)
