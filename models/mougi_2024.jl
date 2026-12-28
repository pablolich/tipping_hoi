# Food web with ecosystem engineers (Mougi 2024; Supplementary Sec. 4.5).
#
#   dx_i/dt = x_i ( r_i B_i - x_i + G_i ( sum_j e_ij a_ij x_j / D_i - sum_q a_qi x_q / D_q ) )
#   D_i = 1 + sum_j h_ij a_ij x_j,     B_i = sum_e (beta_ei x_e + E_e) / (x_e + E_e),     G_i likewise with gamma
# where e runs over the engineers that act on species i (B_i = G_i = 1 if there is none).  The stress acts on r.

struct Mougi2024 <: CommunityModel
    n::Int
    r::Vector{Float64}
    a::Matrix{Float64}
    e::Matrix{Float64}
    h::Matrix{Float64}
    E::Vector{Float64}
    acts::Matrix{Bool}                 # acts[e, i]: engineer e acts on species i
    beta::Matrix{Float64}
    gamma::Matrix{Float64}
end

function rate_terms(p::Mougi2024, x, dr)
    n = p.n
    D = 1 .+ (p.h .* p.a) * x
    gain = (p.e .* p.a) * x
    return map(1:n) do i
        engineers = findall(@view p.acts[:, i])
        predators = findall(>(0), @view p.a[:, i])
        # factors: the engineers' x_e + E_e, then D_i, then D_q for every predator q
        d = vcat([x[e] + p.E[e] for e in engineers], D[i], D[predators])
        k = length(engineers)
        eaten = [(-p.a[q, i] * x[q], k + 1 + l) for (l, q) in enumerate(predators)]
        trophic = [(gain[i], k + 1); eaten]
        r = p.r[i] + dr[i]
        k == 0 && return (r - x[i], d, [(t, [K]) for (t, K) in trophic])
        growth = [(r * (p.beta[e, i] * x[e] + p.E[e]), [l]) for (l, e) in enumerate(engineers)]
        feeding = [((p.gamma[e, i] * x[e] + p.E[e]) * t, [l, K]) for (l, e) in enumerate(engineers) for (t, K) in trophic]
        return (-x[i], d, [growth; feeding])
    end
end

function draw(::Type{Mougi2024}, rng, n)
    r = rand(rng, Uniform(0.2, 1.0), n)
    E = rand(rng, Uniform(0.0, 0.1), n)
    a, e, h = zeros(n, n), zeros(n, n), zeros(n, n)
    for i in 1:n, j in i+1:n                                      # one feeding link per pair, in a random direction
        rand(rng)                                                 # (whether the pair is linked: always, at connectance 1)
        predator, prey = rand(rng) < 0.5 ? (i, j) : (j, i)
        a[predator, prey] = rand(rng, Uniform(0.0, 0.01))
        e[predator, prey] = rand(rng, Uniform(0.1, 0.25))
        h[predator, prey] = rand(rng, Uniform(1.0, 10.0))
    end
    n_engineers, n_receivers =
        rand(rng, [(i, j) for i in 1:n for j in 1:n if 0.08 <= (i / n) * (j / n) <= 0.20])
    acts = falses(n, n)
    for engineer in sort(randperm(rng, n)[1:n_engineers])
        acts[engineer, randperm(rng, n)[1:n_receivers]] .= true
    end
    inhibits_growth = rand(rng, Uniform(0.1, 0.3))
    inhibits_feeding = rand(rng, Uniform(0.7, 0.9))
    effect(probability) = rand(rng) < probability ? rand(rng, Uniform(0.0, 1.0)) : rand(rng, Uniform(1.0, 2.0))
    beta, gamma = ones(n, n), ones(n, n)
    for engineer in 1:n, receiver in 1:n
        acts[engineer, receiver] || continue
        beta[engineer, receiver] = effect(inhibits_growth)
        gamma[engineer, receiver] = effect(inhibits_feeding)
    end
    p = Mougi2024(n, r, a, e, h, E, acts, beta, gamma)
    return p, coexistence_equilibrium(p, fill(0.5, n))
end
