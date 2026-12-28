# Consumers and resources with feeding or recruitment feedbacks (Karatayev et al. 2023; Supplementary Sec. 4.5).
#
# Resources N_i (the first nR species) and consumers C_k:
#   dN_i/dt = N_i ( r_i (1 - ((1 - a) N_i + a sum_j N_j) / K_i) - sum_k s_ik g_i delta_k C_k )
#   dC_k/dt = C_k ( delta_k b_k R_k sum_i s_ik g_i N_i - m - beta_k C_k )
# with, for the feeding feedback (FMI), g_i = 1 - f_i N_i / K_i and R_k = 1, and for the recruitment feedback (RMI),
# g_i = 1 and R_k = 1 - sum_i w_ik f_i N_i / K_i.
# The stress is added to the mortality m of the consumers.

struct Karatayev2023 <: CommunityModel
    n::Int
    nR::Int
    feedback::String                   # "FMI" or "RMI"
    r::Vector{Float64}
    K::Vector{Float64}
    f::Vector{Float64}
    delta::Vector{Float64}
    b::Vector{Float64}
    beta::Vector{Float64}
    m::Float64
    a::Float64
    s::Matrix{Float64}
    w::Matrix{Float64}
end

stressed(p::Karatayev2023) = p.nR+1:p.n

# The rates are polynomials: no factors and no fractions.
function rate_terms(p::Karatayev2023, x, dr)
    N, C = x[1:p.nR], x[p.nR+1:end]
    defended = p.f .* N ./ p.K
    eaten = p.feedback == "FMI" ? 1 .- defended : one.(N)
    recruited = p.feedback == "RMI" ? 1 .- p.w' * defended : one.(C)
    crowding = (1 - p.a) .* N .+ p.a * sum(N)
    resources = (p.r .+ dr[1:p.nR]) .* (1 .- crowding ./ p.K) .- eaten .* (p.s * (p.delta .* C))
    consumers = p.delta .* p.b .* recruited .* (p.s' * (eaten .* N)) .- (p.m .+ dr[p.nR+1:end]) .- p.beta .* C
    return [(rate, Float64[], ()) for rate in vcat(resources, consumers)]
end

function draw(::Type{Karatayev2023}, rng, n; feedback)
    nR = n ÷ 2
    nC = n - nR
    a = 0.025
    around(mean, spread, k) = round.([mean * (1 + spread * (2rand(rng) - 1)) for _ in 1:k]; digits=3)
    r, K = around(1.0, 0.15, nR), around(1.35, 0.15, nR)
    f = around(0.87 / (1 - a * (nR - 1)), 0.0495, nR)              # the factor 1 - a (nR - 1) of the paper, taken into f
    delta, b, beta = around(1.1, 0.15, nC), around(1.0, 0.15, nC), around(0.12, 0.15, nC)
    p = Karatayev2023(n, nR, feedback, r, K, f, delta, b, beta, 0.025, a,
                      karatayev_diets(rng, nR, nC), karatayev_recruitment_weights(rng, nR, nC))
    x = coexistence_equilibrium(p, vcat(fill(0.5, nR), fill(0.15, nC)))
    return p, x === nothing || any(<=(0.1), x[nR+1:end]) ? nothing : x
end

# Diet of every consumer (columns): half of the links present, log-normal preferences that sum to 1.
function karatayev_diets(rng, nR, nC; connectance=0.5)
    if nR == nC && connectance == 1 / nR                          # n = 4: one resource per consumer
        links = falses(nR, nC)
        for (k, i) in enumerate(randperm(rng, nR))
            links[i, k] = true
        end
    else
        accepted(L) = all(sum(L; dims=1) .> 0) && all(sum(L; dims=2) .> 0) && abs(sum(L) / length(L) - connectance) <= 0.05
        links = rand(rng, nR, nC) .< connectance
        while !accepted(links)
            links = rand(rng, nR, nC) .< connectance
        end
    end
    sd = sqrt(log(1 + 0.5^2))                                     # log-normal of mean 1 and standard deviation 0.5
    preference = links .* exp.(-sd^2 / 2 .+ sd .* randn(rng, nR, nC))
    return round.(preference ./ sum(preference; dims=1); digits=5)
end

# Weight of every resource in the recruitment of every consumer (columns): Dirichlet draws, kept if the largest weight
# is within 0.025 of 0.35 (of 0.5 with two resources, where it cannot be smaller).
function karatayev_recruitment_weights(rng, nR, nC)
    others = min(0.65, 1 - 1 / nR)                                # weight of all resources but the largest
    concentration = 1 / max(2.6^((0.743 - others) / 0.149) - 0.3, 1e-3)      # as in the code of the paper
    weights = zeros(nR, nC)
    kept = 0
    while true
        block = rand(rng, Gamma(concentration), 1000, nR)
        block ./= sum(block; dims=2)
        for row in eachrow(block)
            abs(1 - maximum(row) - others) < 0.025 || continue
            weights[:, kept += 1] = row
            kept == nC && return round.(weights; digits=5)
        end
    end
end
