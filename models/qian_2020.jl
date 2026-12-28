# Communities with a mix of competition, mutualism and exploitation (Qian & Akçay 2020; Supplementary Sec. 4.5).
#
#   dx_i/dt = x_i ( 1 - x_i / K + sum_j C_ij x_j + sum_j gain_ij x_j / (h + x_j) - sum_j loss_ij x_j / (h + x_i) )
#
# gain holds the benefits from mutualists and from exploited species, loss the harm from exploiters.  The stress acts
# on the growth rates (1) of all species.

const QIAN_K = 100.0

struct Qian2020 <: CommunityModel
    n::Int
    h::Float64
    C::Matrix{Float64}
    gain::Matrix{Float64}
    loss::Matrix{Float64}
end

function rate_terms(p::Qian2020, x, dr)
    d = 1 .+ x ./ p.h                                             # factors divided by h, to keep them close to 1
    competition = p.C * x
    loss = p.loss * x
    return map(1:p.n) do i
        partners = findall(!iszero, @view p.gain[i, :])
        gains = [(p.gain[i, j] / p.h * x[j], [k + 1]) for (k, j) in enumerate(partners)]
        (1 + dr[i] - x[i] / QIAN_K + competition[i], [d[i]; d[partners]], [(-loss[i] / p.h, [1]); gains])
    end
end

# --- Assembly, species by species ---

# Probabilities of competition and mutualism in an interacting pair; the rest is exploitation.
const QIAN_MIXES = [(c / 10, m / 10) for c in 1:10 for m in 0:10-c]

"The community p with one more species, that interacts with every other with probability 0.5."
function with_new_species(rng, p::Qian2020, (competition, mutualism))
    n = p.n + 1
    q = Qian2020(n, p.h, zeros(n, n), zeros(n, n), zeros(n, n))
    for (new, old) in zip((q.C, q.gain, q.loss), (p.C, p.gain, p.loss))
        new[1:p.n, 1:p.n] = old
    end
    effect(scale) = abs(randn(rng)) * scale
    for j in 1:p.n
        rand(rng) <= 0.5 || continue
        kind = rand(rng)
        if kind >= 1 - mutualism
            q.gain[n, j], q.gain[j, n] = effect(0.5), effect(0.5)
        elseif kind <= competition
            q.C[n, j], q.C[j, n] = -effect(0.5 / QIAN_K), -effect(0.5 / QIAN_K)
        elseif rand(rng) <= 0.5
            q.gain[n, j], q.loss[j, n] = effect(0.5), effect(0.5)
        else
            q.loss[n, j], q.gain[j, n] = effect(0.5), effect(0.5)
        end
    end
    return q
end

function draw(::Type{Qian2020}, rng, n; h, extinct=0.01, most_equilibria=500, most_failures=1000)
    mix = rand(rng, QIAN_MIXES)
    p = Qian2020(1, h, zeros(1, 1), zeros(1, 1), zeros(1, 1))
    x = 10 .* rand(rng, 1)
    for equilibrium in 1:most_equilibria
        x, settled = integrate_to_steady(make_rhs(p), x; longest=5000, stop=1e-6)
        here = findall(>(extinct), x)
        isempty(here) && return p, nothing
        p, x = Qian2020(length(here), h, p.C[here, here], p.gain[here, here], p.loss[here, here]), x[here]
        if p.n == n && settled && equilibrium > 1
            x_star = coexistence_equilibrium(p, x; floor=extinct)
            x_star === nothing || return p, x_star
        end
        invaded = false
        for _ in 0:most_failures
            q = with_new_species(rng, p, mix)
            invaded = per_capita_rates(q, [x; 0.0])[end] > 0
            invaded && (p = q; break)
        end
        invaded || return p, nothing
        push!(x, 10 * rand(rng))
    end
    return p, nothing
end
