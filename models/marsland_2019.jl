# Consumers and resources with leakage (Marsland et al. 2019; Supplementary Sec. 4.5).
#
#   dx_i/dt = x_i ( (1 - l) sum_a c_ia R_a - m_i ),
#   dR_a/dt = kappa_a - R_a - R_a sum_j c_ja x_j + l sum_b D_ab R_b sum_j c_jb x_j
#
# Only the consumers x are species.  The resources are at their equilibrium given x, the solution R*(x) of
#   ( I + (I - l D) diag(c' x) ) R = kappa.
# The stress acts on the maintenance costs m of the consumers.

struct Marsland2019 <: CommunityModel
    n::Int
    c::Matrix{Float64}
    D::Matrix{Float64}
    l::Float64
    kappa::Vector{Float64}
    m::Vector{Float64}
end

subset(p::Marsland2019, i) = Marsland2019(length(i), p.c[i, :], p.D, p.l, p.kappa, p.m[i])
returned(p::Marsland2019) = I - p.l .* p.D                        # net loss of resource a per unit of b taken up
resource_matrix(p::Marsland2019, x) = lu(I + returned(p) .* transpose(transpose(p.c) * x))

per_capita_rates(p::Marsland2019, x, dr) = (1 - p.l) .* (p.c * (resource_matrix(p, x) \ p.kappa)) .- p.m .+ dr
community_scale(p::Marsland2019, x) = x

# --- The rates as a system for the path tracker: values, Jacobian and Taylor coefficients along a path ---

const ModelKit = HomotopyContinuation.ModelKit

struct MarslandSystem <: ModelKit.AbstractSystem
    p::Marsland2019
    x::Vector{ModelKit.Variable}
    dr::Vector{ModelKit.Variable}
end

function cleared_system(p::Marsland2019)
    @var x[1:p.n] dr[1:p.n]
    return MarslandSystem(p, x, dr)
end

Base.size(F::MarslandSystem) = (F.p.n, F.p.n)
ModelKit.variables(F::MarslandSystem) = F.x
ModelKit.parameters(F::MarslandSystem) = F.dr

ModelKit.evaluate!(u, F::MarslandSystem, x, dr) = (u .= per_capita_rates(F.p, x, dr))

function ModelKit.evaluate_and_jacobian!(u, U, F::MarslandSystem, x, dr)
    p = F.p
    M = resource_matrix(p, x)
    R = M \ p.kappa
    u === nothing || (u .= (1 - p.l) .* (p.c * R) .- p.m .+ dr)
    U .= -(1 - p.l) .* (p.c * (M \ (returned(p) * (R .* transpose(p.c)))))
    return nothing
end

# With x = x0 + x1 t + ..., the resources R = R0 + R1 t + ... follow from the coefficients of every power of t in their
# linear equations.  tx and tdr hold the coefficients in rows; a TaylorVector{N} holds N of them, and any further rows
# of its data belong to other orders.
coefficients(v::ModelKit.TaylorVector{N}) where {N} = v.data[1:N, :]
coefficients(v) = transpose(v)

function ModelKit.taylor!(u::AbstractVector, ::Val{K}, F::MarslandSystem, tx, tdr=nothing; options...) where {K}
    p = F.p
    X = coefficients(tx)
    M = resource_matrix(p, X[1, :])
    uptake(k) = k < size(X, 1) ? transpose(p.c) * X[k+1, :] : zeros(eltype(X), size(p.c, 2))
    R = [M \ p.kappa]
    for k in 1:K
        push!(R, -(M \ (returned(p) * sum(uptake(j) .* R[k-j+1] for j in 1:k))))
    end
    u .= (1 - p.l) .* (p.c * R[K+1])
    K == 0 && (u .-= p.m)
    if tdr !== nothing && K < size(coefficients(tdr), 1)
        u .+= coefficients(tdr)[K+1, :]
    end
    return u
end

# --- Assembly ---

const MARSLAND_PASSAGES = [5.0:5.0:500.0; 600.0:100.0:1500.0; 2500.0:1000.0:11500.0]

function consumer_resource_rhs(p::Marsland2019)
    back = returned(p)
    return function rhs!(du, u, _, _)
        x, R = u[1:p.n], u[p.n+1:end]
        du[1:p.n] .= x .* ((1 - p.l) .* (p.c * R) .- p.m)
        du[p.n+1:end] .= p.kappa .- R .- back * (R .* (transpose(p.c) * x))
        return nothing
    end
end

"One draw of n surviving consumers (of n resources x 4, as many seeded consumers and a pool twice as large)."
function draw(::Type{Marsland2019}, rng, n; extinct=1e-6)
    M = 4n
    c = 0.01 / M .+ (rand(rng, 2M, M) .< 10 / M)
    D = zeros(M, M)
    for b in 1:M
        D[:, b] = rand(rng, Dirichlet(fill(1 / (0.2 * M), M)))
    end
    m = 1 .+ 0.1 .* randn(rng, 2M)
    kappa = [10.0 * M; zeros(M - 1)]
    p = subset(Marsland2019(2M, c, D, 0.8, kappa, m), sort(randperm(rng, 2M)[1:M]))
    all(isfinite, D) || return p, nothing

    x, R, time = ones(M), kappa, 0.0
    for passage in MARSLAND_PASSAGES
        state, _ = integrate_to_steady(consumer_resource_rhs(p), [x; R]; longest=passage - time, solver=Rodas5P())
        x, R, time = state[1:p.n], state[p.n+1:end], passage
        here = findall(>=(extinct), x)
        p, x = subset(p, here), x[here]
        p.n < n && return p, nothing
    end
    return p, p.n == n ? coexistence_equilibrium(p, x) : nothing
end
