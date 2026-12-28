# Where a community goes after a fold (Supplementary Sec. 1.3): the alternative attractor, an equilibrium or a cycle.
#
#   state_after_fold(p, x_fold, dr)    x_fold: the last stable state before the fold; dr: the stress just past it
#
# The community is integrated from x_fold.  If it settles on an attractor at rest, that is the answer.  If not, it is
# integrated again in log abundances and checked at times 1000, 2000, 4000, ..., for a state at rest and for a cycle.

using LinearAlgebra
using OrdinaryDiffEq: AutoVern7, Vern9, Rodas5P, ODEProblem, ContinuousCallback, DiscreteCallback, CallbackSet, terminate!

const NEARBY       = 1e-3        # an equilibrium or cycle is next to a state within this x max(1, largest abundance)
const MOVED        = 1e-6        # a state has left x_fold if it differs by more than this x max(1, largest abundance)
const LOG_ERR      = 1e-9        # integration error in log abundances
const CYCLE_ERR    = 1e-12       # the same while a cycle is recorded and located
const RECORDS      = 17          # recorded states of a possible cycle
const REPEATS      = 1e-8        # recorded states repeat if they differ by less than this per unit of time between them
const NEARLY       = 1e-5        # ... and nearly repeat below this
const SHOOTING_ERR = 1e-9        # error at which a cycle is located (log abundances)

const FIRST_CHECK        = 1_000.0
const LAST_CHECK_DIFFER  = 16_000.0          # if the recorded states still differ
const LAST_CHECK_CYCLE   = 64_000.0          # if they (nearly) repeat, but no stable cycle is found
const LAST_CHECK_REST    = 1_024_000.0       # if nothing oscillates

"""
The attractor a community reaches.  `kind` is :rest, :cycle, :invadable (at rest, but an absent species could grow) or
:undetermined, with the last state in x for the last two.  `present` tells which species are in it.
"""
const Attractor = @NamedTuple{kind::Symbol, x::Vector{Float64}, present::BitVector, period::Float64}
attractor(kind, x; present=x .> ABSENT_BELOW, period=NaN) = Attractor((kind, x, present, period))
species_lost(s::Attractor) = s.kind === :undetermined ? nothing : count(!, s.present)

state_after_fold(p::CommunityModel, x_fold, dr) = find_attractor(p, x_fold, dr; after_fold=true)

"""
The attractor reached from x0 under the stress dr.  Species that are 0 in x0 stay absent.  Just after a fold,
- the community lingers where the equilibrium was, so a state at x0 itself does not count;
- every species is present in x0, so one that could invade is still there and grows by itself: the integration goes on.
"""
function find_attractor(p::CommunityModel, x0, dr; after_fold=false)
    scale = max(1.0, maximum(x0))
    counts(kind, x) = after_fold ? kind === :rest && maximum(abs.(x .- x0)) > MOVED * scale : kind in (:rest, :invadable)
    x, settled = integrate_to_steady(make_rhs(p, dr), x0; solver=AutoVern7(Rodas5P()), maxiters=30_000)
    if settled
        kind, equilibrium = kind_of_rest(p, x, dr, scale)
        counts(kind, x) && return attractor(kind, kind === :rest ? equilibrium : x)
    end
    return follow_in_logs(p, x0, dr, scale, counts)
end

"What the state x at rest is: next to an attractor (:rest), an equilibrium that is :unstable or :invadable, or :none."
function kind_of_rest(p, x, dr, scale)
    equilibrium = equilibrium_next_to(p, x, dr; nearby=NEARBY * scale)
    equilibrium === nothing && return :none, x
    is_stable_within(p, equilibrium, dr) || return :unstable, equilibrium
    return is_attractor(p, equilibrium, dr) ? :rest : :invadable, equilibrium
end

# --- Checks at longer and longer times, in log abundances y = log(x): dy/dt = f(exp(y)) ---

function follow_in_logs(p, x0, dr, scale, counts)
    alive = x0 .> 0
    any(alive) || return attractor(:undetermined, x0)
    abundance(y) = (x = zeros(eltype(y), length(x0)); x[alive] = exp.(y); x)
    log_rates(y) = per_capita_rates(p, abundance(y), dr)[alive]
    y, time, check = log.(x0[alive]), 0.0, FIRST_CHECK
    longest_step = Inf                                             # shortened after a push off an unstable equilibrium
    while true
        window = min(check / 2, 2_000.0)
        y = integrate_logs(log_rates, y, check - window - time, longest_step)
        y === nothing && return attractor(:undetermined, x0)
        states = integrate_logs(log_rates, y, window, longest_step; sample=0.05)
        states === nothing && return attractor(:undetermined, x0)
        y, time = states[end], check
        x = abundance(y)

        pushed = false
        if maximum(abs, x .* per_capita_rates(p, x, dr)) < SETTLED
            kind, equilibrium = kind_of_rest(p, x, dr, scale)
            counts(kind, x) && return attractor(kind, kind === :rest ? equilibrium : x)
            if kind === :unstable                    # nothing disturbs a state on an unstable equilibrium: push it off
                pushed = true
                y .+= log1p.([isodd(i) ? -1e-6 : 1e-6 for i in eachindex(y)])
                present = equilibrium .> 0
                frequency = abs(imag(argmax(real, eigvals(community_matrix(p, equilibrium, dr)[present, present]))))
                longest_step = min(longest_step, frequency > 0 ? 0.2 / frequency : 1.0)
            else
                longest_step = Inf
            end
        end

        last_check = LAST_CHECK_REST
        if !pushed
            cycle = find_cycle(log_rates, states, scale)
            if cycle.found === :stable                 # a species of the cycle can be rare in the recorded state
                x = abundance(cycle.y)
                return attractor(:cycle, x; present=x .> 0, cycle.period)
            end
            cycle.found === :differ && (last_check = LAST_CHECK_DIFFER)
            cycle.found in (:nearly, :unstable, :stable) && (last_check = LAST_CHECK_CYCLE)
        end
        check >= last_check && return attractor(:undetermined, x)
        check *= 2
    end
end

"""
Integrate from the log abundances y for the time `duration`.  Returns the final state or, with `sample`, the states at
that interval; `nothing` if the integration fails.
"""
function integrate_logs(log_rates, y, duration, longest_step; sample=nothing)
    duration > 0 || return y
    rates!(dy, y, _, _) = (dy .= log_rates(y); nothing)
    save = sample === nothing ? (; save_everystep=false, save_start=false) : (; saveat=range(0, duration; step=sample))
    sol = try
        OrdinaryDiffEq.solve(ODEProblem(rates!, y, (0.0, duration)), AutoVern7(Rodas5P()); reltol=LOG_ERR,
                             abstol=LOG_ERR, dtmax=min(longest_step, duration), maxiters=50_000_000, verbose=false, save...)
    catch
        return nothing
    end
    successful_retcode(sol) && all(isfinite, sol.u[end]) || return nothing
    return sample === nothing ? sol.u[end] : sol.u
end

# --- Cycles ---

"""
Is the community on a stable cycle?  `states` are the log abundances sampled up to now.  The state is recorded each
time the species that varies most rises through its mid level; seen only at these moments, a cycle does not change.
Returns `found`:
  :none      no species oscillates            :differ, :nearly   the recorded states do not repeat, or only nearly
  :unstable  they repeat, but next to them there is no cycle that is stable and cannot be invaded
  :stable    there is one, returned with its period and its log abundances y (-Inf for the absent species)
"""
function find_cycle(log_rates, states, scale)
    result(found; y=Float64[], period=NaN) = (; found, y, period)
    highest, lowest = exp.(reduce((a, b) -> max.(a, b), states)), exp.(reduce((a, b) -> min.(a, b), states))
    swing, marker = findmax(highest .- lowest)
    swing > 1e-6 || return result(:none)
    level = log((highest[marker] + lowest[marker]) / 2)
    times, records, peaks = record_states(log_rates, states[end], marker, level, 0.1 * (length(states) - 1))
    length(records) < 2 && return result(:none)

    first_state = exp.(records[1])
    found, slowest_change, peak = :differ, Inf, fill(-Inf, length(first_state))
    for j in 2:length(records)
        peak = max.(peak, peaks[j-1])
        period = times[j] - times[1]
        change = maximum(abs.(exp.(records[j]) .- first_state)) / period
        slowest_change = min(slowest_change, change)
        change <= REPEATS || continue
        present = findall(>(log(ABSENT_BELOW)), peak)
        marker in present || continue
        found = :unstable
        cycle = locate_cycle(log_rates, records[1], present, marker, level, period, NEARBY * scale)
        cycle !== nothing && all(<(1), abs.(cycle.multipliers)) && all(<(INVADES_ABOVE), cycle.growth) || continue
        return result(:stable; cycle.y, cycle.period)
    end
    found === :differ && slowest_change <= NEARLY && return result(:nearly)
    return result(found)
end

"""
Follow the community from the log abundances y0 for at most `duration`, and record the state each time the species
`marker` rises through `level`.  Returns the times, the states, and the peak of every species between two records.
"""
function record_states(log_rates, y0, marker, level, duration)
    times, records, peaks = Float64[], Vector{Float64}[], Vector{Float64}[]
    peak = fill(-Inf, length(y0))
    rates!(dy, y, _, _) = (dy .= log_rates(y); nothing)
    follow_peak = DiscreteCallback((y, t, _) -> (peak .= max.(peak, y); false), identity; save_positions=(false, false))
    function record!(integrator)
        isempty(times) || push!(peaks, max.(peak, integrator.u))
        push!(times, integrator.t)
        push!(records, copy(integrator.u))
        peak .= integrator.u
        length(times) >= RECORDS && terminate!(integrator)
    end
    crossing = ContinuousCallback((y, _, _) -> y[marker] - level, record!, nothing; abstol=1e-13, reltol=0.0,
                                  save_positions=(false, false))
    sol = OrdinaryDiffEq.solve(ODEProblem(rates!, copy(y0), (0.0, duration)), Vern9();
                               callback=CallbackSet(crossing, follow_peak), reltol=CYCLE_ERR, abstol=CYCLE_ERR,
                               save_everystep=false, save_start=false, maxiters=20_000_000, verbose=false)
    return successful_retcode(sol) ? (times, records, peaks) : (Float64[], Vector{Float64}[], Vector{Float64}[])
end

"""
The cycle next to a recorded state, by the shooting method: Newton's method adjusts the log abundances v of the species
present (with the marker species at `level`) and the period until v returns to itself.  Returns `nothing` if there is
none within `nearby`; otherwise the state, the period, the Floquet multipliers other than the trivial one, and the
per-capita growth rates of the absent species, averaged over the cycle.
"""
function locate_cycle(log_rates, record, present, marker, level, period, nearby)
    absent = setdiff(eachindex(record), present)
    m, at_marker = length(present), findfirst(==(marker), present)
    everyone(v) = (y = fill(eltype(v)(-Inf), length(record)); y[present] = v; y)
    rates(v) = log_rates(everyone(v))
    distance(v) = maximum(abs.(exp.(v) .- exp.(record[present])))

    # One period: the state, its derivative with respect to the start (the monodromy matrix), and the integral of the
    # growth rates of the absent species.
    function with_derivative!(du, u, _, _)
        v = u[1:m]
        f = rates(v)
        du[1:m] = f[present]
        du[m+1:m+m^2] = ForwardDiff.jacobian(w -> rates(w)[present], v) * reshape(u[m+1:m+m^2], m, m)
        du[m+m^2+1:end] = f[absent]
        return nothing
    end
    function one_period(v, P)
        start = [v; vec(Matrix(1.0I, m, m)); zeros(length(absent))]
        sol = try
            OrdinaryDiffEq.solve(ODEProblem(with_derivative!, start, (0.0, P)), Vern9(); reltol=CYCLE_ERR,
                                 abstol=CYCLE_ERR, save_everystep=false, save_start=false, maxiters=2_000_000, verbose=false)
        catch
            return nothing
        end
        successful_retcode(sol) && all(isfinite, sol.u[end]) || return nothing
        u = sol.u[end]
        return (v=u[1:m], M=reshape(u[m+1:m+m^2], m, m), growth=u[m+m^2+1:end])
    end

    v, P, errors, full_steps = record[present], period, Float64[], Bool[]
    for _ in 1:15
        after = one_period(v, P)
        after === nothing && return nothing
        residual = [after.v .- v; v[at_marker] - level]
        push!(errors, maximum(abs, residual))
        if errors[end] <= SHOOTING_ERR
            multipliers = other_multipliers(after.M, rates(v)[present])
            distance(v) <= nearby && multipliers !== nothing || return nothing
            return (y=everyone(v), period=P, multipliers, growth=after.growth ./ P)
        end
        length(errors) > 2 && errors[end] > errors[end-2] / 2 && all(full_steps[end-1:end]) && return nothing      # stalled
        J = [after.M-I rates(after.v)[present]; zeros(1, m + 1)]
        J[end, at_marker] = 1
        F = lu(J; check=false)
        issuccess(F) || return nothing
        step = F \ residual
        all(isfinite, step) || return nothing
        damping = min(1.0, 2 / maximum(abs, step[1:m]), 0.2P / abs(step[end]))
        push!(full_steps, damping == 1)
        v -= damping .* step[1:m]
        P -= damping * step[end]
        distance(v) <= 10 * nearby || return nothing
    end
    return nothing
end

# The trivial multiplier is the one whose eigenvector lies along the flow.  It equals 1 on a cycle.
function other_multipliers(M, flow)
    values, vectors = eigen(M)
    along(k) = abs(dot(vectors[:, k], flow)) / norm(vectors[:, k])
    trivial = argmax(along, eachindex(values))
    abs(values[trivial] - 1) <= 1e-4 || return nothing
    return values[eachindex(values).!=trivial]
end
