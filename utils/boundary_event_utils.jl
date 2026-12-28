# The first boundary met by the coexistence equilibrium along one stress direction.
#
# The stress is p(t) = t p_start + (1 - t) p_target, with t running from 1 (no stress) to 0 (the largest stress).
# find_event follows the equilibrium in t and stops at the first of
#   :negative           an abundance reaches zero
#   :unstable           the leading eigenvalue of the community matrix becomes positive
#   :fold               the equilibrium ends (the tracker cannot continue)
#   :success            none of these up to the largest stress
# and two flags for directions that could not be followed at all
#   :unstable_at_start  the equilibrium is unstable before any stress
#   :tracker_failure    the tracker fails before its first step
#
# The tracker chooses its steps from the curvature of the path, so three things can be missed between two steps, and
# each has its own check below: an instability that begins and ends within a step (window test), an instability in the
# step that ends at an extinction (crossing re-walk), and a step that jumps to another branch (retake).
#
# Needs utils/hc_tracker_utils.jl.

@inline function parameters_at_t!(p_eval, t, p_start, p_target)
    tt = real(t)
    omt = 1 - tt
    @inbounds @simd for i in eachindex(p_eval, p_start, p_target)
        p_eval[i] = tt * p_start[i] + omt * p_target[i]
    end
    return p_eval
end

# --- Refining the point where an abundance or an eigenvalue crosses its threshold ---

# Smaller steps for retracking an interval of length Δt.
@inline function set_refinement_options!(tracker, Δt)
    Δt == 0.0 && return tracker
    tracker.options.max_step_size = Δt / 2
    tracker.options.max_steps = max(1, Int(ceil(1 / Δt)))
    tracker.options.min_step_size = Δt * 1e-48
    return tracker
end

@inline function reset_tracker_options!(tracker)
    tracker.options.max_step_size = Inf
    tracker.options.max_steps = MAX_STEPS_PT
    tracker.options.min_step_size = 1e-48
    return tracker
end

# Rejected steps that find_zero retries per call.  A rejected step leaves x and t where they were and cuts the step
# size, so the next step is the retry.
const FIND_ZERO_MAX_REJECTIONS = 32

# Refine t where x[i] crosses zero by retracking on shorter and shorter intervals, until |x[i]| <= tol or the tracker
# can no longer move.  `retried` counts the rejected steps that were retried.
function find_zero(tracker, x_current, i, t_end, t_previous, tol;
                   retried::Base.RefValue{Int}=Ref(0))
    init!(tracker, x_current, t_end, t_previous)
    keep_tracking = true

    direction = real(x_current[i]) < 0 ? -1 : 1

    Δt = abs(t_previous - t_end)
    if Δt == 0.0
        t_end = tracker.state.t
        keep_tracking = false
    end
    set_refinement_options!(tracker, Δt)

    rejections = 0
    while keep_tracking
        t_previous = tracker.state.t
        HomotopyContinuation.step!(tracker)

        Δt = abs(t_previous - tracker.state.t)
        if Δt == 0.0
            if tracker.state.last_step_failed && rejections < FIND_ZERO_MAX_REJECTIONS &&
               tracker.state.t′ != tracker.state.t
                rejections += 1
                retried[] += 1
                continue
            end
            t_end = tracker.state.t
            keep_tracking = false
        end

        x_current .= solution(tracker)
        xᵢ = x_current[i]
        if abs(real(xᵢ)) ≤ tol
            t_end = tracker.state.t
            keep_tracking = false
        elseif direction * real(xᵢ) < -tol
            t_end = find_zero(tracker, x_current, i, tracker.state.t, t_previous, tol;
                              retried=retried)
            keep_tracking = false
        end
    end

    return t_end
end

# The same for the leading eigenvalue crossing λ_tol.
function find_stability(tracker, ws, x_current, p_start, p_target, t_end, t_previous, λ_tol)
    init!(tracker, x_current, t_end, t_previous)
    keep_tracking = true

    parameters_at_t!(ws.p_eval, t_end, p_start, p_target)
    λ_shift = lambda_max_equilibrium_hc!(ws, x_current, ws.p_eval) - λ_tol
    direction = λ_shift < 0 ? -1 : 1

    Δt = abs(t_previous - t_end)
    if Δt == 0.0
        t_end = tracker.state.t
        keep_tracking = false
    end
    set_refinement_options!(tracker, Δt)

    while keep_tracking
        t_previous = tracker.state.t
        HomotopyContinuation.step!(tracker)

        Δt = abs(t_previous - tracker.state.t)
        if Δt == 0.0
            t_end = tracker.state.t
            keep_tracking = false
        end

        x_current .= solution(tracker)
        parameters_at_t!(ws.p_eval, tracker.state.t, p_start, p_target)
        λ_shift = lambda_max_equilibrium_hc!(ws, x_current, ws.p_eval) - λ_tol
        if abs(λ_shift) ≤ λ_tol
            t_end = tracker.state.t
            keep_tracking = false
        elseif direction * λ_shift < -λ_tol
            t_end = find_stability(tracker, ws, x_current, p_start, p_target, tracker.state.t, t_previous, λ_tol)
            keep_tracking = false
        end
    end

    return t_end
end

# Set the species that vanished at a zero crossing to exactly 0.  A small negative abundance left in place would turn
# that species' self-regulation into a spurious positive eigenvalue.
@inline function zero_vanished!(x::AbstractVector{<:Real}, tol)
    @inbounds for i in eachindex(x)
        x[i] <= tol && (x[i] = 0.0)
    end
    return x
end

# --- Window test: an instability that begins and ends within one tracker step ---
#
# On every step whose two ends are stable, the slope of the leading eigenvalue along the path is evaluated at both
# ends.  If it rises at the start and falls at the end, it has a maximum in between, which is estimated with the cubic
# through the two values and the two slopes.  If that estimate comes close enough to zero, the step is walked again in
# short steps on a second tracker, and the first unstable point found is refined.

const WINDOW_SLOPE_EPS = 1e-6
const WINDOW_SUBSTEPS  = 8

# Slope of the leading eigenvalue along the path per unit 1 - t, at the point (x, t) where it equals λ.  tx¹[i, 2] is
# dx_i/dt, held by the tracker's predictor.  The probe distance ε is shortened where the tangent is long.
function lambda_slope(λ_at, x, tx¹, t, λ, x_probe; ε_max=WINDOW_SLOPE_EPS)
    norm_x = 0.0
    norm_v = 0.0
    @inbounds for i in eachindex(x)
        norm_x = max(norm_x, abs(x[i]))
        norm_v = max(norm_v, abs(real(tx¹[i, 2])))
    end
    isfinite(norm_v) || return NaN
    ε = ε_max * min(1.0, max(1.0, norm_x) / norm_v)
    ε > 0 || return NaN
    @inbounds for i in eachindex(x)
        x_probe[i] = x[i] - ε * real(tx¹[i, 2])
    end
    return (λ_at(x_probe, t - ε) - λ) / ε
end

# Maximum over τ in [0, 1] of the cubic through the values λ_a, λ_b and the slopes m_a, m_b at the ends of a step of
# length h:
#     H(τ) = (2τ³ − 3τ² + 1) λ_a + (τ³ − 2τ² + τ) h m_a + (−2τ³ + 3τ²) λ_b + (τ³ − τ²) h m_b
function hermite_max(λ_a, λ_b, m_a, m_b, h)
    d_a = h * m_a
    d_b = h * m_b
    c1 = d_a
    c2 = 3 * (λ_b - λ_a) - 2 * d_a - d_b
    c3 = 2 * (λ_a - λ_b) + d_a + d_b
    H(τ) = ((c3 * τ + c2) * τ + c1) * τ + λ_a

    # roots of H′(τ) = 3 c3 τ² + 2 c2 τ + c1; a root that does not exist stays NaN
    a, b, c = 3 * c3, 2 * c2, c1
    τ₁ = τ₂ = NaN
    if a == 0
        b == 0 || (τ₁ = -c / b)
    else
        disc = b^2 - 4 * a * c
        if disc ≥ 0
            q = -(b + copysign(sqrt(disc), b)) / 2
            τ₁ = q / a
            q == 0 || (τ₂ = c / q)
        end
    end

    H_max = float(max(λ_a, λ_b))
    for τ in (τ₁, τ₂)
        if 0 < τ < 1 && H(τ) > H_max
            H_max = H(τ)
        end
    end
    return H_max
end

# Whether the estimated maximum calls for walking the step again.  The cubic is an estimate and not a bound, so the
# level asked for is below λ_tol by the smaller of the two end margins.
window_trigger(H_max, λ_a, λ_b, λ_tol) = H_max ≥ λ_tol - min(abs(λ_a), abs(λ_b))

# Walk one step again, from (x_from, t_from) to t_to, on the second tracker `aux`, evaluating the leading eigenvalue at
# every short step.  Returns (t, x) at the onset of the instability if one is found with every species present, and
# `nothing` otherwise.
function find_window_onset(aux, ws, x_from, t_from, t_to, p_start, p_target, tol, λ_tol)
    reset_tracker_options!(aux)
    aux.options.max_step_size = abs(t_from - t_to) / WINDOW_SUBSTEPS
    init!(aux, x_from, t_from, t_to) || return nothing

    x_sub = Vector{Float64}(undef, length(x_from))
    while is_tracking(aux.state.code)
        t_sub_previous = aux.state.t
        HomotopyContinuation.step!(aux)
        aux.state.t == t_sub_previous && continue      # rejected step: nothing new to test

        x_sub .= real.(aux.state.x)
        any(xᵢ -> xᵢ ≤ tol, x_sub) && return nothing

        parameters_at_t!(ws.p_eval, aux.state.t, p_start, p_target)
        λ_sub = lambda_max_equilibrium_hc!(ws, x_sub, ws.p_eval)
        if λ_sub ≥ λ_tol
            t_onset = aux.state.t
            if abs(λ_sub - λ_tol) > λ_tol
                t_onset = find_stability(aux, ws, copy(x_sub), p_start, p_target,
                                         aux.state.t, t_sub_previous, λ_tol)
            end
            x_onset = copy(real.(aux.state.x))
            return all(xᵢ -> xᵢ > tol, x_onset) ? (t_onset, x_onset) : nothing
        end
    end
    return nothing
end

# A second tracker over the same homotopy.  The type assertion only saves compilation time.
auxiliary_tracker(tracker) =
    Tracker(tracker.homotopy; options=tracker.options)::typeof(tracker)

# --- Retake: a step that ends on another branch ---
#
# A zero crossing is refined by walking back from the far end of the step that found it.  If that step jumped to
# another branch of equilibria, the walk follows the wrong branch.  A refinement is therefore trusted only when it is
# clean: every negative species reached zero without a rejected step, and no other species is negative at the crossing.
# Otherwise the step is taken again from its near end with steps RETAKE_SUBSTEPS times shorter (once per direction).

const RETAKE_SUBSTEPS = 64

# Refine the crossing of every species that is negative at the far end (t_cur, x_snap); the one met first along the
# direction wins, and the tracker is left on its refined state.  Returns (t_end, clean).
function refine_crossing(tracker, x_snap, neg_indices, t_cur, t_previous, tol)
    retried = Ref(0)
    best_i = neg_indices[1]
    t_end = find_zero(tracker, copy(x_snap), best_i, t_cur, t_previous, tol; retried=retried)
    clean = abs(real(tracker.state.x[best_i])) <= tol
    for i in neg_indices[2:end]
        t_i = find_zero(tracker, copy(x_snap), i, t_cur, t_previous, tol; retried=retried)
        clean &= abs(real(tracker.state.x[i])) <= tol
        if real(t_i) > real(t_end)
            t_end = t_i
            best_i = i
        end
    end
    clean &= retried[] == 0
    if best_i !== neg_indices[end]
        find_zero(tracker, copy(x_snap), best_i, t_cur, t_previous, tol)
    end
    clean &= all(xᵢ -> real(xᵢ) >= -tol, tracker.state.x)
    return t_end, clean
end

# --- The search ---

"""
    find_event(p_start, p_target, x_start, ws) -> (event, t, x)

Follow the equilibrium from x_start at the stress p_start towards p_target, and return the first boundary, the value of
t at which it is met and the state there.
"""
function find_event(p_start, p_target, x_start, ws; tol=ZERO_ABUNDANCE, λ_tol=LAMBDA_TOL)
    start_parameters!(ws.tracker, p_start)
    target_parameters!(ws.tracker, p_target)
    init!(ws.tracker, x_start, 1.0, 0.0)
    x_current = Vector{Float64}(undef, length(x_start))

    λ_at = (x, t) -> begin
        parameters_at_t!(ws.p_eval, t, p_start, p_target)
        lambda_max_equilibrium_hc!(ws, x, ws.p_eval)
    end

    λ_previous = λ_at(x_start, ws.tracker.state.t)
    if λ_previous ≥ λ_tol
        reset_tracker_options!(ws.tracker)
        return :unstable_at_start, ws.tracker.state.t, copy(x_start)
    end

    # slope and state at the previous accepted step, for the window test
    x_probe = similar(x_current)
    x_previous = collect(Float64, x_start)
    m_previous = lambda_slope(λ_at, x_start, ws.tracker.predictor.tx¹,
                              real(ws.tracker.state.t), λ_previous, x_probe)
    aux = nothing                       # the second tracker, built when first needed

    t_previous = Complex(0.0)
    t_end = Complex(0.0)
    event = :still_tracking
    x_found = nothing                   # the state to return, when it is not the one the main tracker ends on

    # for the retake: the start of each step, the tracker's own options, and the far end of the retaken step
    x_near = collect(Float64, x_start)
    main_max_step_size = ws.tracker.options.max_step_size
    main_max_steps     = ws.tracker.options.max_steps
    main_min_step_size = ws.tracker.options.min_step_size
    retaken = false
    retake_capped = false
    t_retake_end = ws.tracker.state.t

    while event === :still_tracking
        t_previous = ws.tracker.state.t
        x_near .= real.(ws.tracker.state.x)
        HomotopyContinuation.step!(ws.tracker)
        if retake_capped && real(ws.tracker.state.t) <= real(t_retake_end)
            ws.tracker.options.max_step_size = main_max_step_size
            retake_capped = false
        end
        x_current .= real.(ws.tracker.state.x)

        # 1. the equilibrium ends
        if !is_tracking(ws.tracker.state.code) && !is_success(ws.tracker.state.code)
            t_end = ws.tracker.state.t
            event = real(t_end) == 1.0 ? :tracker_failure : :fold
            break
        end

        # 2. an abundance reaches zero
        if any(xᵢ -> abs(xᵢ) ≤ tol, x_current)
            event = :negative
            t_end = ws.tracker.state.t
        else
            neg_indices = findall(xᵢ -> xᵢ < -tol, x_current)
            if !isempty(neg_indices)
                event = :negative
                t_cur = ws.tracker.state.t
                x_snap = copy(x_current)
                t_end, clean = refine_crossing(ws.tracker, x_snap, neg_indices, t_cur, t_previous, tol)
                if !clean && !retaken
                    retaken = true
                    ws.tracker.options.max_steps     = main_max_steps
                    ws.tracker.options.min_step_size = main_min_step_size
                    ws.tracker.options.max_step_size = abs(t_cur - t_previous) / RETAKE_SUBSTEPS
                    if init!(ws.tracker, x_near, t_previous, 0.0)
                        retake_capped = true
                        t_retake_end = t_cur
                        event = :still_tracking
                        continue
                    end
                    t_end, clean = refine_crossing(ws.tracker, x_snap, neg_indices, t_cur, t_previous, tol)
                end
            end
        end

        if event === :negative
            # Was stability lost before the crossing, within the same step?  First, look at the surviving species at
            # the crossing: if they are unstable there, the instability came first.
            x_zero = zero_vanished!(copy(real.(ws.tracker.state.x)), tol)
            if λ_at(x_zero, t_end) >= λ_tol
                x_cross = copy(real.(ws.tracker.state.x))
                t_onset = find_stability(ws.tracker, ws, x_zero, p_start, p_target, t_end, t_previous, λ_tol)
                if real(t_onset) > real(t_end) && all(xᵢ -> xᵢ > tol, real.(ws.tracker.state.x))
                    event = :unstable
                    t_end = t_onset
                else
                    x_found = x_cross
                end
            end
            # Second, walk the step again up to the crossing, for an instability that ended before it.
            if event === :negative
                aux === nothing && (aux = auxiliary_tracker(ws.tracker))
                onset = find_window_onset(aux, ws, x_previous, t_previous, t_end, p_start, p_target, tol, λ_tol)
                if onset !== nothing
                    event = :unstable
                    t_end, x_found = onset
                end
            end
            break
        end

        # 3. stability is lost
        λ_current = λ_at(x_current, ws.tracker.state.t)
        if (λ_previous ≤ λ_tol) && (λ_current ≥ λ_tol)
            event = :unstable
            t_end = abs(λ_current - λ_tol) ≤ λ_tol ? ws.tracker.state.t :
                find_stability(ws.tracker, ws, copy(x_current), p_start, p_target,
                               ws.tracker.state.t, t_previous, λ_tol)
            break
        end
        if ws.tracker.state.t != t_previous                 # an accepted step: window test
            m_current = lambda_slope(λ_at, x_current, ws.tracker.predictor.tx¹,
                                     real(ws.tracker.state.t), λ_current, x_probe)
            if m_previous > 0 && m_current < 0
                H_max = hermite_max(λ_previous, λ_current, m_previous, m_current,
                                    real(t_previous) - real(ws.tracker.state.t))
                if window_trigger(H_max, λ_previous, λ_current, λ_tol)
                    aux === nothing && (aux = auxiliary_tracker(ws.tracker))
                    onset = find_window_onset(aux, ws, x_previous, t_previous, ws.tracker.state.t,
                                              p_start, p_target, tol, λ_tol)
                    if onset !== nothing
                        event = :unstable
                        t_end, x_found = onset
                        break
                    end
                end
            end
            m_previous = m_current
            x_previous .= x_current
        end
        λ_previous = λ_current

        # 4. the largest stress is reached
        if is_success(ws.tracker.state.code)
            event = :success
            t_end = ws.tracker.state.t
        end
    end

    x_end = x_found === nothing ? copy(real.(ws.tracker.state.x)) : x_found
    init!(ws.tracker, x_start, 1.0, 0.0)
    reset_tracker_options!(ws.tracker)
    return event, t_end, x_end
end
