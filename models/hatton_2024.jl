# Sublinear growth (Hatton et al. 2024; Supplementary Sec. 4.5).
#
#   dx_i/dt = x_i ( r (x_i / B0)^(-1/4) [x_i > B0] - z - sum_j A_ij x_j )
#
# A species that falls to B0 = 1 stops growing, and counts as extinct.  The tracked variables are
# w_i = (x_i / B0)^(1/4) - 1, which are 0 at B0 and make the rates polynomials once multiplied by 1 + w_i:
#   G_i = r + (1 + w_i) ( dr_i - z - sum_j A_ij B0 (1 + w_j)^4 ).
# The stress acts on the death rate z of every species.

struct Hatton2024 <: CommunityModel
    n::Int
    A::Matrix{Float64}
    r::Float64
    z::Float64
    B0::Float64
end

growth(p::Hatton2024, x_i) = x_i > p.B0 ? p.r * (x_i / p.B0)^(-1 / 4) : zero(x_i)
per_capita_rates(p::Hatton2024, x, dr) = growth.(Ref(p), x) .- p.z .+ dr .- p.A * x

tracked(p::Hatton2024, x) = (x ./ p.B0) .^ (1 / 4) .- 1
abundances(p::Hatton2024, w) = p.B0 .* (1 .+ w) .^ 4
community_scale(p::Hatton2024, w) = fill(1 / 4, p.n)              # dw/dt = G / 4

function cleared_system(p::Hatton2024)
    @var w[1:p.n] dr[1:p.n]
    x = p.B0 .* (1 .+ w) .^ 4
    return System(p.r .+ (1 .+ w) .* (dr .- p.z .- p.A * x); variables=w, parameters=dr)
end

function draw(::Type{Hatton2024}, rng, n; r=1.0, z=0.1, B0=1.0, typical=100.0)
    mean = (r * typical^(-1 / 4) - z) / ((n - 1) * typical)       # with it, x_i = typical is the equilibrium of equals
    A = zeros(n, n)
    for i in 1:n, j in 1:n
        i == j || (A[i, j] = mean * randexp(rng))
    end
    p = Hatton2024(n, A, r, z, B0)
    x_star = coexistence_equilibrium(p, fill(typical, n); floor=B0, lost_below=B0, longest=1e6)
    x_star === nothing || foreach(_ -> rand(rng, n), 1:20)    # moves the random numbers to where the directions of the paper start
    return p, x_star
end
