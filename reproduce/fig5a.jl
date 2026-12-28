#!/usr/bin/env julia
# Fig. 5a: bifurcation diagram of a plant-pollinator community of Lever et al. (2014), 10 plants and 10 pollinators,
# against the driver of pollinator decline d_A, which lowers the growth rate of every pollinator.
#
#   julia --project=. reproduce/fig5a.jl [OUT_DIR]                                     (OUT_DIR: source_data by default)
#
# As in Lever et al., every species also receives a small constant immigration, so that a collapsed species can return.
# Tables: fig5a (abundance of every pollinator on the stable and unstable branches, and where numerical integration ends
# as d_A rises and then falls) and fig5a_thresholds (delta_F, where the coexistence branch folds, and delta_R, where the
# collapsed branch does).

include(joinpath(@__DIR__, "..", "models", "all.jl"))

const N_SPECIES   = 20
const IMMIGRATION = 1e-4
const D_END       = 2.05                                                            # the end of the axis
const D_STEP      = 1 / 11                                                          # between integration endpoints
const N_POINTS    = 100                                                             # along each branch

pollinators(p) = N_SPECIES÷2+1:N_SPECIES
growth_change(p, d) = [i in pollinators(p) ? -d : zero(d) for i in 1:N_SPECIES]

"The equilibrium conditions x .* f(x) + immigration = 0 with denominators cleared, with d_A as their only parameter."
function equilibrium_system(p)
    @var x[1:N_SPECIES] d
    G = cleared_system(p)(x, growth_change(p, Expression(d)))
    return System(x .* G .+ IMMIGRATION .* row_scale(p, Expression.(x)); variables=x, parameters=[d])
end

"Where numerical integration from x0 ends at the driver d."
function endpoint(p, x0, d)
    rhs! = make_rhs(p, growth_change(p, d))
    with_immigration!(dx, x, _, t) = (rhs!(dx, x, nothing, t); dx .+= IMMIGRATION; nothing)
    x, settled = integrate_to_steady(with_immigration!, x0)
    settled || error("no steady state at d_A = $d")
    return x
end

"Follow the equilibrium x from d_from towards d_to; returns the driver at which its branch ends (d_to if it does not)."
function branch_end(F, x, d_from, d_to)
    result = track(Tracker(ParameterHomotopy(F, [d_from], [d_to])), x, 1.0, 0.0)
    t = is_success(result) ? 0.0 : real(result.t)
    return t * d_from + (1 - t) * d_to
end

"The equilibrium on the branch of x at each of the given drivers."
function along(F, x, d_from, ds)
    states = Vector{Vector{Float64}}()
    for d in ds
        if d != d_from
            result = track(Tracker(ParameterHomotopy(F, [d_from], [d])), x, 1.0, 0.0)
            is_success(result) || error("the branch was lost at d_A = $d")
            x = real.(solution(result))
        end
        push!(states, x)
        d_from = d
    end
    return states
end

function main_fig5a(out_dir="source_data")
    p, _ = draw(Lever2014, MersenneTwister(1), N_SPECIES)
    F = equilibrium_system(p)

    x0 = endpoint(p, ones(N_SPECIES), 0.0)
    delta_F = branch_end(F, x0, 0.0, D_END)

    # Integration: up in steps of 2/11 from coexistence, then down through the points in between from the collapsed state
    up = 0:2D_STEP:D_END
    down = reverse(D_STEP:2D_STEP:last(up))
    x = x0
    risen = [x = endpoint(p, x, d) for d in up]
    collapsed = last(risen)
    fallen = [x = endpoint(p, x, d) for d in down]
    delta_R = branch_end(F, collapsed, last(up), 0.0)

    # Close to the fold the two branches are x_F + v sqrt(delta_F - d) (stable) and x_F - v sqrt(delta_F - d) (unstable).
    # With the stable states x_1 and x_2 at distances e and e/4 from the fold, the unstable one at the distance e is
    # 4 x_2 - 3 x_1, which Newton's method then corrects.
    e = 1e-3 * delta_F
    x_1, x_2 = along(F, x0, 0.0, [delta_F - e, delta_F - e / 4])
    twin = newton(F, 4x_2 - 3x_1, [delta_F - e])
    is_success(twin) || error("no unstable equilibrium next to the fold")

    stable = range(0, delta_F - e; length=N_POINTS)
    unstable = range(delta_F - e, delta_R + 1e-3; length=N_POINTS)
    returning = range(delta_R + 1e-3, D_END; length=N_POINTS)
    branches = [("stable", stable, along(F, x0, 0.0, stable)),
                ("unstable", unstable, along(F, real.(solution(twin)), delta_F - e, unstable)),
                ("collapsed", returning, reverse(along(F, collapsed, last(up), reverse(returning)))),
                ("integration, d_A rising", up, risen), ("integration, d_A falling", down, fallen)]

    mkpath(out_dir)
    open(joinpath(out_dir, "fig5a.tsv"), "w") do io
        println(io, "state\td_A\t", join(("pollinator_$k" for k in 1:N_SPECIES÷2), '\t'))
        for (name, ds, states) in branches, (d, x) in zip(ds, states)
            println(io, join([name; d; x[pollinators(p)]], '\t'))
        end
    end
    open(joinpath(out_dir, "fig5a_thresholds.tsv"), "w") do io
        println(io, "delta_F\tdelta_R\n", delta_F, '\t', delta_R)
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && main_fig5a(ARGS...)
