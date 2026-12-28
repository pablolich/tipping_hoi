#!/usr/bin/env julia
# Supplementary figure with examples of tipping points: the bifurcation diagrams of 28 communities of the models of
# Fig. 5b (inputs/si_tipping_points.json), each stressed along one direction that ends at a fold.  Takes about 10 minutes.
#
#   julia --project=. reproduce/si_tipping_points.jl [OUT_DIR [EXAMPLE ...]]     (OUT_DIR: source_data; EXAMPLE: 1 ... 28)
#
# si_tipping_points         the abundances x_1, x_2, ... (blank for species that the community lacks) along each `curve`:
#   before    the equilibrium with every species, followed from zero stress past its folds
#   after     the equilibrium reached after the fold, followed to lower and to higher stress
#   cycle     the lowest and the highest abundances on the cycle reached after the fold
#                           `stress` is relative to the fold; `state` is stable, unstable or invadable (an absent
#                           species could grow)
# si_tipping_points_folds   for every example, the stress at the fold, the species lost, the period of the cycle, and the
#                           stress at which the state before the fold is restored, relative to the fold

include(joinpath(@__DIR__, "..", "pipeline", "boundary_scan.jl"))
include(joinpath(@__DIR__, "..", "pipeline", "state_after_fold.jl"))
include(joinpath(@__DIR__, "..", "pipeline", "return_after_fold.jl"))

const LARGEST_DRAWN = 1.5                                             # stresses are drawn up to this times the fold
const ARC_STEP      = 0.02                                            # in log abundance and relative stress
const CYCLE_STEP    = 0.02                                            # in relative stress

"""
Follow the equilibrium x, in which the species S are present, from the stress delta along u by pseudo-arclength
continuation in the log abundances, first in the direction of `toward` (+1 or -1).  It is followed through folds, up to
zero stress, the largest stress drawn, or the point where a species reaches zero.
"""
function follow_equilibrium(p, x, S, u, delta, delta_fold, toward)
    smallest = 1e-6 * maximum(x)
    state(z) = (y = zeros(eltype(z), length(x)); y[S] = exp.(z[1:end-1]); y)
    residual(z) = per_capita_rates(p, state(z), z[end] * delta_fold .* u)[S]
    tangent_at(J) = nullspace(J; atol=1e-12)[:, end]

    z = [log.(x[S]); delta / delta_fold]
    tangent = tangent_at(ForwardDiff.jacobian(residual, z))
    tangent *= toward * sign(tangent[end])
    points, step = [z], ARC_STEP
    while length(points) < 20_000 && step > 1e-8
        guess, converged = z + step .* tangent, false
        J = ForwardDiff.jacobian(residual, guess)
        for _ in 1:8
            correction = [J; tangent'] \ [residual(guess); dot(tangent, guess - z) - step]
            guess -= correction
            J = ForwardDiff.jacobian(residual, guess)
            converged = maximum(abs, correction) < 1e-10
            converged && break
        end
        next = converged ? tangent_at(J) : tangent
        next *= sign(dot(next, tangent))
        if !converged || dot(next, tangent) < 0.98                    # the curve turns too much within one step
            step /= 2
            continue
        end
        z, tangent, step = guess, next, min(1.5step, ARC_STEP)
        push!(points, z)
        0 <= z[end] <= LARGEST_DRAWN && minimum(state(z)[S]) > smallest || break
    end
    return [(z[end], state(z)) for z in points if 0 <= z[end] <= LARGEST_DRAWN]
end

function kind_of_equilibrium(p, x, dr)
    is_stable_within(p, x, dr) || return "unstable"
    return is_attractor(p, x, dr) ? "stable" : "invadable"
end

"The lowest and highest abundances on the cycle through the state of `s`, under the stress dr."
function range_of_cycle(p, s, dr)
    present = findall(>(0), s.x)
    log_rates(y) = (x = zeros(eltype(y), length(s.x)); x[present] = exp.(y); per_capita_rates(p, x, dr)[present])
    states = integrate_logs(log_rates, log.(s.x[present]), s.period, Inf; sample=s.period / 500)
    lowest, highest = zero(s.x), zero(s.x)
    lowest[present], highest[present] = exp.(reduce((a, b) -> min.(a, b), states)), exp.(reduce((a, b) -> max.(a, b), states))
    return lowest, highest
end

"The cycle reached after the fold, followed in steps down and up in stress for as long as the community stays on one."
function follow_cycle(p, after, u, delta_fold)
    found = [(1 + RELEASE, range_of_cycle(p, after, delta_fold * (1 + RELEASE) .* u)...)]
    for direction in (-1, 1)
        s, relative = after, 1.0
        while 0 <= (relative += direction * CYCLE_STEP) <= LARGEST_DRAWN
            dr = relative * delta_fold .* u
            s = find_attractor(p, introduce(p, s.x, dr, false), dr)
            s.kind === :cycle || break
            push!(found, (relative, range_of_cycle(p, s, dr)...))
        end
    end
    return sort(found; by=first)
end

function example(c::Community)
    p, x_star, u = c.p, c.x_star, c.U[:, 1]
    boundary = only(scan_community(p, x_star, c.U))
    boundary.flag === :fold || error("the first boundary is not a fold: $(boundary.flag)")
    delta_fold = boundary.delta_c
    after = state_after_fold(p, abundances(p, boundary.x_boundary), delta_fold * (1 + RELEASE) .* u)

    everyone = collect(eachindex(x_star))
    rows = [("before", d, kind_of_equilibrium(p, x, d * delta_fold .* u), x)
            for (d, x) in follow_equilibrium(p, x_star, everyone, u, 0.0, delta_fold, 1)]
    if after.kind === :rest
        S = findall(>(0), after.x)
        curves = isempty(S) ? [[(d, zero(x_star)) for d in range(0, LARGEST_DRAWN; length=200)]] :
                 [follow_equilibrium(p, after.x, S, u, delta_fold * (1 + RELEASE), delta_fold, toward) for toward in (-1, 1)]
        for curve in curves, (d, x) in curve
            push!(rows, ("after", d, kind_of_equilibrium(p, x, d * delta_fold .* u), x))
        end
    elseif after.kind === :cycle
        for (d, lowest, highest) in follow_cycle(p, after, u, delta_fold), (name, x) in (("lowest", lowest), ("highest", highest))
            push!(rows, ("cycle", d, name, x))
        end
    end
    outcome, delta_return = return_after_fold(p, x_star, u, delta_fold, after)
    lost = after.kind === :rest || after.kind === :cycle ? findall(after.x .<= ABSENT_BELOW) : Int[]
    return rows, [delta_fold, string(after.kind), join(lost, ','), after.period, string(outcome), delta_return / delta_fold]
end

function main_tipping_points(out_dir="source_data", examples...)
    stored = read_json(joinpath(@__DIR__, "..", "inputs", "si_tipping_points.json"))["examples"]
    most_species = maximum(length(e["x_star"]) for e in stored)
    mkpath(out_dir)
    open(joinpath(out_dir, "si_tipping_points.tsv"), "w") do curves
        open(joinpath(out_dir, "si_tipping_points_folds.tsv"), "w") do folds
            println(curves, join(["example"; "curve"; "stress"; "state"; ["x_$i" for i in 1:most_species]], '\t'))
            println(folds, "example\tvariant\toutcome\tdelta_fold\tafter\tspecies_lost\tperiod\treturn\treturn_stress")
            for k in (isempty(examples) ? eachindex(stored) : parse.(Int, examples))
                c = community_from_dict(stored[k])
                rows, at_fold = example(c)
                blank = fill("", most_species - length(c.x_star))
                for (curve, stress, state, x) in rows
                    println(curves, join([k; curve; round(stress; digits=6); state; round.(x; sigdigits=7); blank], '\t'))
                end
                println(folds, join([k; c.info["variant"]; c.info["outcome"]; at_fold], '\t'))
                foreach(flush, (curves, folds))
                println("example $k of $(length(stored))")
            end
        end
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && main_tipping_points(ARGS...)
