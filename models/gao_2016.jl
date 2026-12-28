# Mutualism with Allee effects and immigration (Gao et al. 2016; Supplementary Sec. 4.5).
#
#   dx_i/dt = B + x_i (1 - x_i / K) (x_i / C - 1) + sum_j A_ij x_i x_j / (D + E x_i + H x_j)
#
# A holds sub-networks of the mutualistic networks of the original study (inputs/gao_2016_subnetworks.json).  The
# stress acts on the per-capita growth rate of every species.

struct Gao2016 <: CommunityModel
    n::Int
    A::Matrix{Float64}
    B::Float64
    C::Float64
    K::Float64
    D::Float64
    E::Float64
    H::Float64
end

Gao2016(A) = Gao2016(size(A, 1), A, 0.1, 1.0, 5.0, 5.0, 0.9, 0.1)

function rate_terms(p::Gao2016, x, dr)
    return map(1:p.n) do i
        partners = findall(!iszero, @view p.A[i, :])
        d = [x[i]; [1 + (p.E * x[i] + p.H * x[j]) / p.D for j in partners]]
        mutualism = [(p.A[i, j] / p.D * x[j], [l + 1]) for (l, j) in enumerate(partners)]
        ((1 - x[i] / p.K) * (x[i] / p.C - 1) + dr[i], d, [(p.B * one(x[i]), [1]); mutualism])
    end
end

"The community on the network A in its upper state, in which every species is above the Allee threshold C."
function gao_community(A)
    p = Gao2016(A)
    return p, coexistence_equilibrium(p, fill(p.K, p.n); floor=p.C)
end
