#!/usr/bin/env julia
# Makes inputs/letten_2019_draws_n10.tsv: the draws of the consumer-resource model of Letten & Stouffer 2019 with
# logistic resources in which all 10 species coexist.  They are so rare that the search was split into random streams.
#
#   julia --project=. inputs/make/letten_2019_draws.jl STREAM DRAWS
#
# prints `stream, number of the draw` for every draw kept among the first DRAWS of MersenneTwister(STREAM).  The paper
# searched the streams 10011, 10021, ..., 14281, about 35,000 draws of each and 15,060,808 in all, and kept 54; the
# table holds the first 50.

include(joinpath(@__DIR__, "..", "..", "models", "all.jl"))

function search_stream(stream, draws)
    n, supply = 10, "logistic"
    rng, screen = MersenneTwister(stream), LettenScreen(n ÷ 2)
    for number in 1:draws
        p = draw(Letten2019, rng, n; supply)
        has_stable_coexistence(screen, p) && coexistence(p) !== nothing && println(stream, '\t', number)
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && search_stream(parse.(Int, ARGS)...)
