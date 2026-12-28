#!/usr/bin/env julia
# The communities of the saturating model in the Supplementary count of attractors: at each of the 19 combinations of
# interaction statistics of Fig. 3b-d and each richness from 4 to 10, the first 29.
#
#   julia --project=. reproduce/si_attractors_communities.jl OUT_DIR

include(joinpath(@__DIR__, "saturating_communities.jl"))

function main(out_dir; most=29)
    seen = Set()
    for b in saturating_batches()
        statistics = (b.sigma, b.mu, b.rho)
        b.richness <= 10 && !((statistics, b.richness) in seen) || continue
        push!(seen, (statistics, b.richness))
        for (i, c) in enumerate(saturating_communities(b; most))
            name = "s$(b.sigma)_m$(b.mu)_r$(b.rho)_n$(lpad(b.richness, 2, '0'))_$(lpad(i, 2, '0')).json"
            info = Dict{String,Any}("sigma" => b.sigma, "mu" => b.mu, "rho" => b.rho)
            write_community(joinpath(out_dir, name), Community(c.p, c.x_star, c.U, info))
        end
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS...)
