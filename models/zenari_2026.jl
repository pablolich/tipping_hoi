# The saturating model of Figs 3 and 4 (Zenari et al. 2026; main-text Eq. 2).
#
#   dx_i/dt = x_i ( 1 - x_i + sum_j A_ij x_j / (1 + h x_j) ),   A_ii = 0
#
# With y = h x / (1 + h x) this is a GLV model with higher-order interactions (Methods), which is the system that is
# followed:
#   dy_i/dt = y_i ( (1 - y_i) (1 + sum_j A_ij y_j / h) - y_i / h ).
# The stress acts on the growth rates (the leading 1 of the first equation) of all species.

struct Zenari2026 <: CommunityModel
    n::Int
    A::Matrix{Float64}
    h::Float64
end

subset(p::Zenari2026, i) = Zenari2026(length(i), p.A[i, i], p.h)

tracked(p::Zenari2026, x) = p.h .* x ./ (1 .+ p.h .* x)
abundances(p::Zenari2026, y) = y ./ (p.h .* (1 .- y))

function per_capita_rates(p::Zenari2026, x, dr)
    present = max.(x, 0)
    return 1 .+ dr .- x .+ p.A * (present ./ (1 .+ p.h .* present))
end

function cleared_system(p::Zenari2026)
    @var y[1:p.n] dr[1:p.n]
    equations = [(1 - y[i]) * (1 + dr[i] + sum(p.A[i, j] * y[j] for j in 1:p.n) / p.h) - y[i] / p.h for i in 1:p.n]
    return System(expand.(equations); variables=y, parameters=dr)
end

community_scale(p::Zenari2026, y) = y

# --- Assembly (Methods) ---

"Interactions of a pool of N species: mean mu / N, standard deviation sigma / sqrt(N), correlation rho within a pair."
function pool_interactions(rng, N; mu, sigma, rho)
    A = zeros(N, N)
    for i in 1:N, j in i+1:N
        z1, z2 = randn(rng), randn(rng)
        A[i, j] = mu / N + sigma / sqrt(N) * z1
        A[j, i] = mu / N + sigma / sqrt(N) * (rho * z1 + sqrt(1 - rho^2) * z2)
    end
    return A
end

"""
One pool of `pool` species, integrated from random abundances until it settles.  The survivors are a community if there
are n of them, their equilibrium is stable and no other species of the pool can invade it.
"""
function draw(::Type{Zenari2026}, rng, n; pool, mu, sigma, rho, h=0.1)
    p = Zenari2026(pool, pool_interactions(rng, pool; mu, sigma, rho), h)
    x, settled = steady_state(p, rand(rng, pool))
    survivors = findall(>(0), x)
    community = subset(p, survivors)
    settled && length(survivors) == n && is_attractor(p, x) || return community, nothing
    return community, x[survivors]
end
