# Restoring the state before a fold (Supplementary Sec. 1.4).  Needs pipeline/boundary_scan.jl and state_after_fold.jl.
#
# The stress is lowered along the same direction, starting from the attractor reached after the fold.  While the
# community sits on a stable equilibrium that no absent species can invade, that equilibrium is followed.  Where it ends,
# loses stability or can be invaded, the stress is lowered by a small amount, every absent species that can grow is
# introduced at a small abundance, and the attractor reached from there is found.  If the community does not settle on an
# equilibrium, the stress is lowered again by the same amount, and so on, until the community is back at the equilibrium
# with every species that it had before the fold, or no stress is left.

const LOWER_BY      = 2e-3        # of the stress at the fold: how far the stress is lowered at once
const INTRODUCED_AT = 1e-6        # abundance at which a species is introduced
const SAME          = 1e-6        # relative distance below which two equilibria are the same

"""
The stress at which the community x_star returns after the fold at delta_fold along u: `(outcome, delta_return)` with the
outcome :returned, :not_returned (still elsewhere at zero stress) or :cut (after `longest_seconds` of computer time).
"""
function return_after_fold(p::CommunityModel, x_star, u, delta_fold, after::Attractor; longest_seconds=RETURN_SECONDS)
    ws, z_star, started = scan_workspace(p), tracked(p, x_star), time()
    function is_back(x, delta)
        all(>(0), x) || return false
        before = delta == 0 ? x_star : abundances(p, follow_to!(ws, z_star, delta .* u))
        return maximum(abs.(x .- before)) <= SAME * (1 + maximum(before))
    end

    x, delta, at_rest = after.x, delta_fold * (1 + RELEASE), after.kind === :rest
    while time() - started < longest_seconds
        if at_rest
            x, delta = follow_down(p, x, u, delta, delta_fold)
            delta_leave = delta
            delta == 0 && return is_back(x, 0.0) ? (:returned, 0.0) : (:not_returned, 0.0)
        elseif delta == 0
            return (:not_returned, 0.0)
        end
        delta = max(delta - LOWER_BY * delta_fold, 0.0)
        at_rest || (delta_leave = delta)
        next = find_attractor(p, introduce(p, x, delta .* u, at_rest), delta .* u)
        x, at_rest = next.x, next.kind === :rest
        at_rest && is_back(x, delta) && return (:returned, delta_leave)
    end
    return (:cut, delta)
end

"Follow the attractor x down from the stress delta, to zero stress or to where it stops being an attractor."
function follow_down(p, x, u, delta, delta_fold)
    step, smallest, largest = delta_fold / 200, 1e-7 * delta_fold, delta_fold / 50
    while delta > 0
        next = max(delta - step, 0.0)
        y = equilibrium_next_to(p, x, next .* u; nearby=0.2 * (1 + maximum(x)))
        if y !== nothing && is_attractor(p, y, next .* u)
            x, delta, step = y, next, min(1.5 * step, largest)
        elseif step > smallest
            step /= 2
        else
            break
        end
    end
    return x, delta
end

"The state from which the community goes on under the stress dr: every absent species that can grow is introduced."
function introduce(p, x, dr, at_rest)
    y = at_rest ? equilibrium_next_to(p, x, dr; nearby=0.2 * (1 + maximum(x))) : nothing      # the equilibrium moves along
    y = y !== nothing && is_stable_within(p, y, dr) ? y : copy(x)
    y[(y.<=ABSENT_BELOW).&(per_capita_rates(p, y, dr).>INVADES_ABOVE)] .= INTRODUCED_AT
    return y
end
