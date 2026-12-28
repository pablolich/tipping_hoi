# Tests of the models and of the pipeline on cases with a known answer.
#
#   julia --project=. tests/runtests.jl                                                               (about 3 minutes)

using Test

const ROOT = joinpath(@__DIR__, "..")
include(joinpath(ROOT, "pipeline", "boundary_scan.jl"))
include(joinpath(ROOT, "pipeline", "state_after_fold.jl"))
include(joinpath(ROOT, "pipeline", "return_after_fold.jl"))
module AlphaEff
include(joinpath(@__DIR__, "..", "pipeline", "alpha_eff.jl"))
end

const EXAMPLES = read_json(joinpath(ROOT, "inputs", "si_tipping_points.json"))["examples"]
const FOLDS = split.(readlines(joinpath(ROOT, "source_data", "si_tipping_points_folds.tsv"))[2:end], '\t')

@testset "all" begin

@testset "one species: dx/dt = x (r + x - x^2)" begin
    p = HOIModel([0.1], fill(1.0, 1, 1), fill(-1.0, 1, 1, 1))
    x_star, fold = [(1 + sqrt(1.4)) / 2], 0.35                          # the fold is at r = -1/4, the state there 1/2
    down, up = scan_community(p, x_star, [-1.0 1.0]; largest=10.0)
    @test down.flag === :fold
    @test down.delta_c ≈ fold atol = 1e-6
    @test down.x_boundary ≈ [0.5] atol = 1e-3
    @test up.flag === :success
    after = state_after_fold(p, down.x_boundary, [-fold * (1 + RELEASE)])
    @test after.kind === :rest && after.x == [0.0]
    outcome, delta = return_after_fold(p, x_star, [-1.0], fold, after)
    @test outcome === :returned
    @test delta ≈ 0.1 atol = 1e-3                                       # the species can grow again once r > 0
end

@testset "pairwise interactions: boundaries in closed form" begin
    p = HOIModel([1.0, 1.0], [-1.0 -0.5; -0.5 -1.0], zeros(2, 2, 2))
    boundary = only(scan_community(p, [2 / 3, 2 / 3], reshape([-1.0, 0.0], :, 1)))
    @test boundary.flag === :negative
    @test boundary.delta_c ≈ 0.5 atol = 1e-6                            # species 1 is lost where r_1 = r_2 / 2
end

@testset "example $k: $(e["info"]["variant"])" for (k, e) in enumerate(EXAMPLES)
    c = community_from_dict(e)
    p, x, z = c.p, c.x_star, tracked(c.p, c.x_star)
    @test maximum(abs, per_capita_rates(p, x)) < 1e-9
    @test is_stable(p, x)

    # The polynomial system and the per-capita rates describe the same dynamics near the equilibrium.
    G = cleared_system(p)
    J = jacobian(G, z, zeros(length(z)))
    @test maximum(real, eigvals(community_scale(p, z) .* J)) ≈ leading_eigenvalue(p, x) rtol = 1e-6

    boundary = only(scan_community(p, x, c.U))
    x_fold, dr = abundances(p, boundary.x_boundary), boundary.delta_c .* c.U[:, 1]
    @test boundary.flag === :fold
    @test boundary.delta_c ≈ parse(Float64, FOLDS[k][4]) rtol = 1e-6
    @test maximum(abs, per_capita_rates(p, x_fold, dr)) < 1e-6
    @test abs(leading_eigenvalue(p, x_fold, dr)) < 1e-3 * abs(leading_eigenvalue(p, x))
end

@testset "cycle after a fold (example 25)" begin
    c = community_from_dict(EXAMPLES[25])
    boundary = only(scan_community(c.p, c.x_star, c.U))
    after = state_after_fold(c.p, boundary.x_boundary, boundary.delta_c * (1 + RELEASE) .* c.U[:, 1])
    @test after.kind === :cycle
    @test after.period ≈ parse(Float64, FOLDS[25][7]) rtol = 1e-4
end

# These two models have no folds, so they are not among the examples.
@testset "consumer-resource models" begin
    for supply in ("logistic", "chemostat")
        p = draw(Letten2019, MersenneTwister(1), 4; supply)
        x, dr = rand(MersenneTwister(2), n_variables(p)), zeros(n_variables(p))
        @test evaluate(cleared_system(p), x, dr) ≈ row_scale(p, x) .* per_capita_rates(p, x, dr)
    end
    rng, p, x_star = MersenneTwister(1), nothing, nothing
    while x_star === nothing
        p, x_star = draw(Marsland2019, rng, 4)
    end
    x, dr, rates, J = rand(MersenneTwister(2), 4), zeros(4), zeros(4), zeros(4, 4)
    HomotopyContinuation.ModelKit.evaluate_and_jacobian!(rates, J, cleared_system(p), x, dr)
    @test rates ≈ per_capita_rates(p, x, dr)
    @test community_scale(p, x) .* J ≈ community_matrix(p, x)
end

@testset "nonlinearity" begin
    p = AlphaEff.random_hoi_community(MersenneTwister(1), 4)
    directions = [Dict("flag" => "fold", "x_preboundary" => 2 .* rand(MersenneTwister(k), 4)) for k in 1:20]
    measure(alpha) = AlphaEff.alpha_eff(AlphaEff.at_alpha(p, alpha), ones(4), directions)
    @test measure(0.0) < 1e-12
    @test 0 < measure(0.5) < measure(1.0) < 1
    @test AlphaEff.alpha_taylor(AlphaEff.at_alpha(p, 0.0), ones(4)) < 1e-12
    @test AlphaEff.alpha_taylor(AlphaEff.at_alpha(p, 1.0), ones(4)) ≈ 1 / 3
end

end
