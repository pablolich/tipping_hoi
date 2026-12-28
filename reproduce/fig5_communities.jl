#!/usr/bin/env julia
# The communities of the models of Fig. 5b, each with 128 stress directions.
#
#   julia --project=. reproduce/fig5_communities.jl VARIANT RICHNESS OUT_DIR
#
# RICHNESS is 4 or 10.  Without arguments, prints the variants.

include(joinpath(@__DIR__, "saturating_communities.jl"))

input(name) = joinpath(@__DIR__, "..", "inputs", name)
input_table(name) = eachrow(readdlm(input(name), '\t'; skipstart=1))

# Every source below is a list of candidates.  A candidate is a function that returns a community, its equilibrium (or
# `nothing` if it is rejected) and the random stream for its stress directions, or the directions themselves.
# Candidates are taken in order until the number of communities is reached.

"One draw after another from a single random stream, which also gives the directions."
draws(draw_one, seed) = (rng = MersenneTwister(seed); Iterators.repeated(() -> (draw_one(rng)..., rng)))

function gao_2016(n)
    rng = MersenneTwister(1 + n)
    return (() -> (gao_community(from_nested(Matrix{Float64}, net["A"]))..., rng)
            for net in read_json(input("gao_2016_subnetworks.json"))[string(n)])
end

lever_2023(n) = (() -> (lever_2023_community(web)..., MersenneTwister(1_000_000 + 10_000n + web["web"]))
                 for web in read_json(input("lever_2023_webs.json"))[string(n)])

marsland_2019(n) = (() -> (rng = MersenneTwister(1_000_000n + i); (draw(Marsland2019, rng, n)..., rng)) for i in 1:10_000)

# 50 communities for every row of the table with the regime (Q1, Q2 or Q3; see models/gibbs_2024.jl).  A combination of
# mu, sigma and p can be in several rows, whose communities are then further draws of the same combination.
function gibbs_2024(n, regime)
    combinations = [(id, row[2:4]) for (id, row) in enumerate(input_table("gibbs_2024_parameters.tsv")) if row[1] == regime]
    return (() -> (gibbs_replicate(n, regime, id, values, replicate)..., MersenneTwister(1 + replicate))
            for (id, values) in combinations for replicate in 1:50)
end

function gibbs_replicate(n, regime, id, (mu, sigma, p), replicate)
    kept = 0
    for attempt in 1:2000
        rng = MersenneTwister(12345 + 1_000_000id + 10_000n + attempt)
        community, x_star = draw_gibbs_2024(rng, n; regime, mu, sigma, p)
        x_star === nothing && continue
        (kept += 1) == replicate && return community, x_star
    end
    return nothing, nothing
end

function letten_2019(n, supply)
    n == 10 && return letten_2019_found(n, supply)
    screen = LettenScreen(supply == "logistic" ? n ÷ 2 : n)
    rng, rng_directions = MersenneTwister(1 + 1000n), MersenneTwister(2 + 1000n)
    return Iterators.repeated() do
        p = draw(Letten2019, rng, n; supply)
        (p, has_stable_coexistence(screen, p) ? coexistence(p) : nothing, rng_directions)
    end
end

# At 10 species 54 of 15 million draws were kept (inputs/make/letten_2019_draws.jl); these are the first 50.
function letten_2019_found(n, supply)
    streams = Dict{Int,MersenneTwister}()
    return map(input_table("letten_2019_draws_n10.tsv")) do (seed, number)
        function ()
            rng = MersenneTwister(Int(seed))
            foreach(_ -> draw(Letten2019, rng, n; supply), 1:number-1)
            p = draw(Letten2019, rng, n; supply)
            (p, coexistence(p), get!(() -> MersenneTwister(Int(seed) + 1), streams, Int(seed)))
        end
    end
end

# The saturating model at the baseline of Fig. 3b-d.
function zenari_2026(n)
    baseline = filter(b -> (b.sigma, b.mu, b.rho, b.richness) == (4, 0, 0, n), saturating_batches())
    return (() -> (c.p, c.x_star, c.U) for b in baseline for c in saturating_communities(b))
end

# Variant => (number of communities, candidates at richness n)
const VARIANTS = [
    "aguade_gorgorio_2024"       => (50, n -> draws(rng -> draw(AguadeGorgorio2024, rng, n), 1)),
    "gao_2016"                   => (50, gao_2016),
    "gibbs_2024_Q1"              => (650, n -> gibbs_2024(n, "Q1")),
    "gibbs_2024_Q2"              => (950, n -> gibbs_2024(n, "Q2")),
    "gibbs_2024_Q3"              => (900, n -> gibbs_2024(n, "Q3")),
    "hatton_2024"                => (50, n -> draws(rng -> draw(Hatton2024, rng, n), 1 + n)),
    "karatayev_2023_FMI"         => (120, n -> draws(rng -> draw(Karatayev2023, rng, n; feedback="FMI"), 1)),
    "karatayev_2023_RMI"         => (120, n -> draws(rng -> draw(Karatayev2023, rng, n; feedback="RMI"), 1)),
    "letten_2019_logistic"       => (50, n -> letten_2019(n, "logistic")),
    "letten_2019_chemostat"      => (50, n -> letten_2019(n, "chemostat")),
    "lever_2014"                 => (50, n -> draws(rng -> draw(Lever2014, rng, n), 1)),
    "lever_2023"                 => (50, lever_2023),
    "marsland_2019"              => (50, marsland_2019),
    "mougi_2024"                 => (50, n -> draws(rng -> draw(Mougi2024, rng, n), 1)),
    "qian_2020_h20"              => (50, n -> draws(rng -> draw(Qian2020, rng, n; h=20.0), 1 + n)),
    "qian_2020_h100"             => (50, n -> draws(rng -> draw(Qian2020, rng, n; h=100.0), 1 + n)),
    "qian_2020_h500"             => (50, n -> draws(rng -> draw(Qian2020, rng, n; h=500.0), 1 + n)),
    "zenari_2026"                => (800, zenari_2026),
]

function main(variant, richness, out_dir; most=typemax(Int))
    n = parse(Int, richness)
    number, candidates = Dict(VARIANTS)[variant]
    kept = 0
    for candidate in candidates(n)
        p, x_star, source = candidate()
        x_star === nothing && continue
        U = source isa Matrix ? source : random_directions(source, length(x_star), N_DIRECTIONS; on=stressed(p))
        kept += 1
        write_community(joinpath(out_dir, "$(lpad(kept, 3, '0')).json"),
                        Community(p, x_star, U, Dict{String,Any}("variant" => variant, "richness" => n)))
        kept == min(number, most) && break
    end
    kept == min(number, most) || error("only $kept of $number communities of $variant at $n species")
    println("$variant, $n species: $kept communities")
end

abspath(PROGRAM_FILE) == @__FILE__() && (isempty(ARGS) ? foreach(println ∘ first, VARIANTS) : main(ARGS...))
