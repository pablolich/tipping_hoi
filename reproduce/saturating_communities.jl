# The communities of the saturating model in Figs 3, 4 and 5b, in the batches listed in inputs/fig3_batches.tsv.
#
# A batch gives the interaction heterogeneity sigma, mean mu and correlation rho of the species pool, its number of
# species, and how many communities of the given richness are taken from it.  The pool size was chosen, from 20 pools
# per combination, so that on average as many species survive as the richness asks for.

include(joinpath(@__DIR__, "..", "models", "all.jl"))
using DelimitedFiles

function saturating_batches()
    rows = readdlm(joinpath(@__DIR__, "..", "inputs", "fig3_batches.tsv"), '\t'; skipstart=1)
    return [(sigma=r[1], mu=r[2], rho=r[3], richness=Int(r[4]), pool=Int(r[5]), seed=Int(r[6]), communities=Int(r[7]))
            for r in eachrow(rows)]
end

"The community assembled from pool number `attempt` of a batch and its stress directions, or `nothing`."
function saturating_community(b, attempt)
    rng = MersenneTwister(b.seed * 1_000_003 + attempt)
    p, x_star = draw(Zenari2026, rng, b.richness; b.pool, b.mu, b.sigma, b.rho)
    x_star === nothing && return nothing
    U = -random_directions(rng, b.richness, N_DIRECTIONS)         # drawn as directions of mortality
    return (; p, x_star, U, attempt)
end

"The communities of a batch, in order."
saturating_communities(b; most=b.communities) =
    Iterators.take(Iterators.filter(!isnothing, (saturating_community(b, i) for i in 1:200_000)), most)
