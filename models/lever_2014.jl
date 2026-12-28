# Plant-pollinator mutualism (Lever et al. 2014; Supplementary Sec. 4.5).
#
#   dx_i/dt = x_i ( r_i - sum_j C_ij x_j + m_i / (1 + h_i m_i) ),   m_i = sum_j G_ij x_j
#
# The first n/2 species are plants, the others pollinators.  Competition C acts within each group and mutualism G
# between the groups.  The stress acts on the growth rates of the pollinators.

struct Lever2014 <: CommunityModel
    n::Int
    r::Vector{Float64}
    C::Matrix{Float64}
    G::Matrix{Float64}
    h::Vector{Float64}
end

stressed(p::Lever2014) = p.n÷2+1:p.n

function rate_terms(p::Lever2014, x, dr)
    m = p.G * x
    competition = p.C * x
    return [(p.r[i] + dr[i] - competition[i], [1 + p.h[i] * m[i]], [(m[i], [1])]) for i in 1:p.n]
end

function draw(::Type{Lever2014}, rng, n)
    s = n ÷ 2                                                     # number of plants, and of pollinators
    r = rand(rng, Uniform(0.05, 0.35), n)
    h = rand(rng, Uniform(0.15, 0.30), n)
    within() = rand(rng, Uniform(0.01, 0.05), s, s)
    CP, CA = within(), within()
    for C in (CP, CA), i in 1:s
        C[i, i] = rand(rng, Uniform(0.8, 1.1))
    end
    GP, GA = zeros(s, s), zeros(s, s)                             # effects on the plants and on the pollinators
    for i in 1:s, k in 1:s
        GP[i, k] = rand(rng, Uniform(0.8, 1.2)) / sqrt(s)         # s: number of partners
        GA[k, i] = rand(rng, Uniform(0.8, 1.2)) / sqrt(s)
    end
    none = zeros(s, s)
    p = Lever2014(n, r, [CP none; none CA], [none GP; GA none], h)
    return p, coexistence_equilibrium(p, ones(n))
end
