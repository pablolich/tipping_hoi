#!/usr/bin/env julia
# The first boundary of every community of a folder, along each of its stress directions.
#
#   julia --project=. pipeline/boundary_scan.jl COMMUNITIES_DIR OUT_DIR [i/N]        (i/N: only the i-th of N parts)
#
# Writes OUT_DIR/<community>.json with one entry per value of alpha (only one, with alpha = null, for the models that
# have no alpha) and per direction:
#   flag            negative (transcritical), fold, unstable (Hopf), success (no boundary up to the largest stress),
#                   unstable_at_start, tracker_failure or row_scale_invalid (not followed)
#   delta_c         stress at the boundary
#   x_preboundary   state at the fraction `state_before` of delta_c, if there is a boundary
#   x_boundary      state at the boundary, or at the largest stress       (both in the variables of the tracked system)
#   frequency       |Im| of the leading eigenvalue at an unstable boundary: positive at a Hopf bifurcation
# Communities already in OUT_DIR are skipped.

include(joinpath(@__DIR__, "..", "models", "all.jl"))
include(joinpath(@__DIR__, "..", "utils", "hc_tracker_utils.jl"))
include(joinpath(@__DIR__, "..", "utils", "boundary_event_utils.jl"))

# --- One direction, by homotopy continuation ---

function scan_workspace(p::CommunityModel)
    G = cleared_system(p)
    return ScanWorkspace(G, G isa System ? CompiledSystem(G) : G, n_variables(p);
                         scale=z -> community_scale(p, z))
end

"The equilibrium at the stress dr, below its first boundary, followed from z0 at no stress."
function follow_to!(ws::ScanWorkspace, z0, dr)
    iszero(dr) && return collect(Float64, z0)
    flag, _, z = find_event(zero(dr), dr, z0, ws)
    flag === :success || error("the equilibrium meets a boundary ($flag) before the stress asked for")
    return z
end

"""
The first boundary along u.  On the way to the largest stress the tracker takes long steps and can step over a boundary
that is soon followed by another one.  The equilibrium is therefore followed again up to just before the boundary found;
if this meets an earlier one, that is taken instead, and so on.
"""
function scan_direction(ws::ScanWorkspace, z0, u; largest=LARGEST_STRESS)
    unresolved(flag) = (; flag, delta_c=NaN, x_preboundary=nothing, x_boundary=nothing)
    target = largest .* u
    try
        flag, t, x_boundary = find_event(zero(target), target, z0, ws)
        flag === :success && return (; flag, delta_c=norm(target), x_preboundary=nothing, x_boundary)
        while flag in (:negative, :fold, :unstable)
            dr = (1 - real(t)) .* target
            target = STATE_BEFORE .* dr
            earlier, t, x = find_event(zero(target), target, z0, ws)
            earlier === :success && return (; flag, delta_c=norm(dr), x_preboundary=x, x_boundary)
            flag, x_boundary = earlier, x
        end
        return unresolved(flag)
    catch err
        err isa RowScaleError || rethrow()
        reset_tracker_options!(ws.tracker)
        return unresolved(:row_scale_invalid)
    end
end

# --- One direction, in closed form: pairwise interactions only ---

"""
Without HOIs the equilibrium moves on a straight line, x(s) = x0 - s A^-1 u, and cannot fold.  The first zero abundance
follows from the line, and the first loss of stability from the leading eigenvalue at LINEAR_CHECKS points before it,
refined by LINEAR_BISECTIONS halvings of the interval.
"""
function scan_direction_linear(A, A_lu, x0, u; largest=LARGEST_STRESS)
    slope = -(A_lu \ u)
    x_at(s) = x0 .+ s .* slope
    lambda_at(s) = maximum(real, eigvals(x_at(s) .* A))
    unstable(s) = lambda_at(s) > LAMBDA_TOL

    s_extinct = minimum((ZERO_ABUNDANCE - x0[i]) / slope[i] for i in eachindex(x0) if slope[i] < 0; init=Inf)
    s_extinct > largest && (s_extinct = Inf)

    s_unstable = Inf
    s_limit = min(largest, s_extinct)
    for k in 1:LINEAR_CHECKS
        unstable(s_limit * (k / LINEAR_CHECKS)) || continue
        lo, s_unstable = s_limit * ((k - 1) / LINEAR_CHECKS), s_limit * (k / LINEAR_CHECKS)
        for _ in 1:LINEAR_BISECTIONS
            mid = (lo + s_unstable) / 2
            unstable(mid) ? (s_unstable = mid) : (lo = mid)
        end
        break
    end

    flag, s = isfinite(s_extinct) && s_extinct <= s_unstable ? (:negative, s_extinct) :
              isfinite(s_unstable) ? (:unstable, s_unstable) : (:success, largest)
    x_preboundary = flag === :success ? nothing : x_at(STATE_BEFORE * s)
    return (; flag, delta_c=s, x_preboundary, x_boundary=x_at(s))
end

# --- A community ---

function scan_community(p::CommunityModel, x_star, U; largest=LARGEST_STRESS)
    z0 = tracked(p, x_star)
    linear = p isa HOIModel && iszero(p.B)
    ws = linear ? nothing : scan_workspace(p)
    A_lu = linear ? lu(p.A) : nothing
    return map(axes(U, 2)) do k
        u = U[:, k]
        res = linear ? scan_direction_linear(p.A, A_lu, z0, u; largest) : scan_direction(ws, z0, u; largest)
        frequency = res.flag === :unstable ? leading_frequency(p, abundances(p, res.x_boundary), res.delta_c .* u) : nothing
        (; direction=k, res..., delta_c=isfinite(res.delta_c) ? res.delta_c : nothing, frequency)
    end
end

function scan_all_alphas(c::Community)
    haskey(c.info, "alphas") || return [(alpha=nothing, directions=scan_community(c.p, c.x_star, c.U))]
    return [(alpha=a, directions=scan_community(at_alpha(c.p, a), c.x_star, c.U)) for a in c.info["alphas"]]
end

function main(communities_dir, out_dir, part="1/1")
    files = community_files(communities_dir, part)
    for (i, file) in enumerate(files)
        out = joinpath(out_dir, basename(file))
        isfile(out) && continue
        println("[$i/$(length(files))] ", basename(file))
        write_json(out, Dict("largest_stress" => LARGEST_STRESS, "scans" => scan_all_alphas(read_community(file))))
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS...)
