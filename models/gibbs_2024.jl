# Competitive communities with higher-order interactions (Gibbs et al. 2024; Supplementary Sec. 4.5).
#
#   dx_i/dt = x_i ( 1 - sum_j A_ij x_j - sum_jk B_ijk x_j x_k ),   B_ijk = 0 unless i, j and k are distinct
#
# This is the model of hoi.jl with interactions of the opposite sign.  A is drawn at random (A_ii = 1) and B is built
# so that x* = 1 is an equilibrium.  The stress acts on the growth rates of all species.

"One draw with pairwise interactions N(mu, sigma) and HOIs of the regime Q1, Q2 or Q3; p is used by Q3 only."
function draw_gibbs_2024(rng, n; regime, mu, sigma, p)
    A = randn(rng, n, n) .* sigma .+ mu
    A[diagind(A)] .= 1.0
    pairwise = [sum(A[i, j] for j in 1:n if j != i) for i in 1:n]
    B = zeros(n, n, n)                                            # last index: the affected species
    regime == "Q3" ? balance_every_pair!(B, rng, A, pairwise, p) : split_among_pairs!(B, rng, pairwise)
    community = HOIModel(ones(n), -A, -B)
    return community, is_stable(community, ones(n)) ? ones(n) : nothing
end

# Q1 and Q2: the HOIs on species i add up to minus its pairwise interactions, split among the pairs of other species
# with uniform Dirichlet weights.
function split_among_pairs!(B, rng, pairwise)
    n = length(pairwise)
    for i in 1:n
        pairs = [(j, k) for j in 1:n for k in j+1:n if j != i && k != i]
        weights = [-log(rand(rng)) for _ in pairs]
        weights ./= sum(weights)
        for ((j, k), w) in zip(pairs, weights)
            B[j, k, i] = B[k, j, i] = -w * pairwise[i] / 2
        end
    end
end

# Q3: the HOIs of species j on species i, summed over the third species, are -p A_ij + (1 - p) Y_ij, with Y random and
# shifted so that x* = 1 is an equilibrium.  They are split evenly among the third species.
function balance_every_pair!(B, rng, A, pairwise, p)
    n = length(pairwise)
    Y = rand(rng, n, n) ./ n
    for i in 1:n
        shift = -(pairwise[i] + sum(Y[i, j] for j in 1:n if j != i)) / (n - 1)
        for j in 1:n, k in 1:n
            allunique((i, j, k)) || continue
            effect = (-p * A[i, j] + (1 - p) * (Y[i, j] + shift)) / (2 * (n - 2))
            B[j, k, i] += effect
            B[k, j, i] += effect
        end
    end
end
