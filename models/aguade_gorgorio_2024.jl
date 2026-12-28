# Facilitation, competition and Allee effects (Aguadé-Gorgorió et al. 2024; Supplementary Sec. 4.5).
#
#   dx_i/dt = x_i ( sum_j A_ij x_j / (gamma_j + x_j) - d_i - sum_j B_ij x_j )
#
# The stress is added to the death rates d_i, of all species.

struct AguadeGorgorio2024 <: CommunityModel
    n::Int
    A::Matrix{Float64}
    B::Matrix{Float64}
    d::Vector{Float64}
    gamma::Vector{Float64}
end

function rate_terms(p::AguadeGorgorio2024, x, dr)
    competition = p.B * x
    saturation = p.gamma .+ x
    return [(-(p.d[i] + dr[i]) - competition[i], saturation, [(p.A[i, j] * x[j], [j]) for j in 1:p.n]) for i in 1:p.n]
end

function draw(::Type{AguadeGorgorio2024}, rng, n)
    within(mean) = rand(rng, LogNormal(log(mean), log(1.1)), n)
    gamma, d, A_self, B_self = within(1.0), within(0.1), within(0.5), within(0.1)
    A_mean = rand(rng, Uniform(nextfloat(0.0), 0.5))
    B_mean = rand(rng, Uniform(nextfloat(0.0), 0.14))
    spread = log(rand(rng, Uniform(1.00001, 3.0001)))
    A = rand(rng, LogNormal(log(A_mean), spread), n, n)
    B = rand(rng, LogNormal(log(B_mean), spread), n, n)
    A[diagind(A)] = A_self
    B[diagind(B)] = B_self
    p = AguadeGorgorio2024(n, A, B, d, gamma)
    return p, coexistence_equilibrium(p, fill(0.5, n))
end
