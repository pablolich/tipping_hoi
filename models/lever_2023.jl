# Food webs with a saturating functional response (Lever et al. 2023; Supplementary Sec. 4.5).
#
#   dx_i/dt = x_i ( r_i + sum_j C_ij x_j + sum_j gain_ij x_j / D_i - sum_l loss_il x_l / D_l ),  D_l = 1 + sum_j H_lj x_j
#
# The stress acts on the growth rates r of all species.

struct Lever2023 <: CommunityModel
    n::Int
    r::Vector{Float64}
    C::Matrix{Float64}
    gain::Matrix{Float64}
    loss::Matrix{Float64}
    H::Matrix{Float64}
end

function rate_terms(p::Lever2023, x, dr)
    D = 1 .+ p.H * x
    gain = p.gain * x
    competition = p.C * x
    return map(1:p.n) do i
        predators = findall(!iszero, @view p.loss[i, :])
        eaten = [(-p.loss[i, l] * x[l], [k + 1]) for (k, l) in enumerate(predators)]
        (p.r[i] + dr[i] + competition[i], [D[i]; D[predators]], [(gain[i], [1]); eaten])
    end
end

"""
The community of a web generated with the code of the original study (inputs/lever_2023_webs.json), in the notation of
the supplement.  The half-saturation x0 of every consumer makes x_star an equilibrium.
"""
function lever_2023_community(web)
    r, J, psi, x_star = (Float64.(web[key]) for key in ("r", "J", "psi", "x_star"))
    n = length(r)
    theta, returned = zeros(n, n), ones(n, n)                     # preferences of consumers (rows) for their prey
    for link in web["links"]
        i, k = link["consumer"], link["prey"]
        theta[i, k] = link["theta"]
        returned[i, k] = (1 - link["epsilon"]) * link["phi"]
    end
    eats = vec(any(theta .> 0; dims=2))
    x0 = [eats[i] ? 1 / psi[i] - sum(theta[i, :] .* x_star) : 1.0 for i in 1:n]
    H = theta ./ x0
    gain = J .* H
    return Lever2023(n, r, from_nested(Matrix{Float64}, web["C"]), gain, transpose(gain ./ returned), H), x_star
end
