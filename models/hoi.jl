# The generalised Lotka-Volterra model with higher-order interactions (main-text Eq. 1), and the random communities of
# Fig. 2.
#
#   dx_i/dt = x_i ( r_i + sum_j A_ij x_j + sum_jk B[j,k,i] x_j x_k )
#
# The last index of B is the species that is affected.

struct HOIModel <: CommunityModel
    r::Vector{Float64}
    A::Matrix{Float64}
    B::Array{Float64,3}
end

n_variables(p::HOIModel) = length(p.r)
community_scale(p::HOIModel, x) = x

function per_capita_rates(p::HOIModel, x::AbstractVector{T}, dr::AbstractVector) where {T}
    n = length(x)
    f = Vector{T}(undef, n)
    @inbounds for i in 1:n
        linear = zero(T)
        for j in 1:n
            linear += p.A[i, j] * x[j]
        end
        quadratic = zero(T)
        for j in 1:n, k in 1:n
            quadratic += p.B[j, k, i] * x[j] * x[k]
        end
        f[i] = (p.r[i] + dr[i]) + linear + quadratic
    end
    return f
end

# The part of the polynomial system that does not depend on the stress.
function hoi_polynomials(p::HOIModel, x)
    n = n_variables(p)
    A, B = p.A, p.B
    return map(1:n) do i
        lin  = sum(A[i, j] * x[j] for j in 1:n)
        diag = sum(B[j, j, i] * x[j]^2 for j in 1:n)
        offd = n >= 2 ? sum((B[j, k, i] + B[k, j, i]) * x[j] * x[k] for j in 1:n for k in j+1:n) : 0
        (lin, diag, offd)
    end
end

function cleared_system(p::HOIModel)
    n = n_variables(p)
    @var x[1:n] dr[1:n]
    eqs = [(p.r[i] + dr[i]) + lin + diag + offd for (i, (lin, diag, offd)) in enumerate(hoi_polynomials(p, x))]
    return System(eqs; variables=x, parameters=dr)
end

"The model at HOI strength alpha: pairwise interactions weighted by 1 - alpha and HOIs by alpha."
at_alpha(p::HOIModel, alpha) = HOIModel(p.r, (1 - alpha) .* p.A, alpha .* p.B)

# --- Random communities (Methods; Supplementary Sec. 2.4) ---

"""
A random community with coexistence equilibrium x* = 1 and the community matrix (1 + alpha) A at every alpha.

1. A0: off-diagonal entries N(0, 1/n), diagonal such that every row sums to 0.
2. A = A0 / d - I, with d the largest eigenvalue of the symmetric part of A0, so that every row of A sums to -1.
3. B: entries B[j,k,i] with j != k have mean 0 and standard deviation 1/(n d), or 1/(sqrt(2) n d) for the two entries
   equal to one another that affect one of the two species that interact (i = j or i = k).
4. The entries B[j,j,i] are then set so that sum_k (B[j,k,i] + B[k,j,i]) = 2 A[i,j], which gives the equilibrium
   x* = 1 (with r = 1) and the community matrix above.
"""
function random_hoi_community(rng::AbstractRNG, n::Int)
    A0 = randn(rng, n, n) / sqrt(n)
    for i in 1:n
        A0[i, i] = 0.0
        A0[i, i] = -sum(@view A0[i, :])
    end
    d = eigmax(Symmetric((A0 + A0') / 2))
    A = A0 / d - I

    B0 = zeros(n, n, n)
    sd = 1 / n
    for i in 1:n, j in i+1:n, k in j+1:n
        z = randn(rng, 3)
        B0[j, k, i] = sd * z[1]; B0[i, k, j] = sd * z[2]; B0[i, j, k] = sd * z[3]
        z = randn(rng, 3)
        B0[k, j, i] = sd * z[1]; B0[k, i, j] = sd * z[2]; B0[j, i, k] = sd * z[3]
    end
    for i in 1:n, j in i+1:n
        z1, _ = randn(rng), randn(rng)          # the second draw would fill B[i,i,j], which step 4 sets
        B0[i, j, i] = B0[j, i, i] = sd / sqrt(2.0) * z1
        z1, _ = randn(rng), randn(rng)
        B0[i, j, j] = B0[j, i, j] = sd / sqrt(2.0) * z1
    end
    B = B0 / d
    for i in 1:n, j in 1:n
        B[j, j, i] = A[i, j] - sum((B[j, k, i] + B[k, j, i]) / 2 for k in 1:n if k != j)
    end
    return HOIModel(ones(n), A, B)
end
