# Consumers and essential resources (Letten & Stouffer 2019; Supplementary Sec. 4.5).
#
#   dN_i/dt = N_i ( sum_j mu R_j / (k_ij + R_j) - m )
#   dR_j/dt = supply_j(R_j) - sum_i Q_ij mu R_j / (k_ij + R_j) N_i
# with logistic resources, supply_j = r R_j (1 - R_j), which count as species and are stressed like the consumers, or
# with resources in a chemostat, supply_j = d (1 - R_j), which are neither.

struct Letten2019 <: CommunityModel
    n::Int                             # variables: consumers, then resources
    nC::Int
    supply::String                     # "logistic" or "chemostat"
    k::Matrix{Float64}
    Q::Matrix{Float64}
    mu::Float64
    m::Float64
    r::Float64
    d::Float64
end

Letten2019(k, Q, supply) = Letten2019(sum(size(k)), size(k, 1), supply, k, Q, 0.1, 0.03, 100.0, 50.0)

species(p::Letten2019) = p.supply == "logistic" ? (1:p.n) : (1:p.nC)
stressed(p::Letten2019) = species(p)

function rate_terms(p::Letten2019, x, dr)
    N, R = x[1:p.nC], x[p.nC+1:end]
    consumers = map(1:p.nC) do i
        (dr[i] - p.m, p.k[i, :] .+ R, [(p.mu * R[j], [j]) for j in eachindex(R)])
    end
    resources = map(eachindex(R)) do j
        d = p.k[:, j] .+ R[j]
        eaten = [(-p.Q[i, j] * p.mu * N[i], [i]) for i in 1:p.nC]
        p.supply == "logistic" ? (p.r * (1 - R[j]) + dr[p.nC+j], d, eaten) :
                                 (-p.d, [d; R[j]], [eaten; (p.d * one(R[j]), [p.nC + 1])])
    end
    return [consumers; resources]
end

# n counts the species: consumers and resources (as many of each) with logistic resources, consumers in a chemostat.
function draw(::Type{Letten2019}, rng, n; supply)
    nC = supply == "logistic" ? n ÷ 2 : n
    k = 0.01 .+ (5.0 - 0.01) .* rand(rng, nC, nC)
    Q = nC == 2 ? k[:, 2:-1:1] : reduce(vcat, [k[i, randperm(rng, nC)]' for i in 1:nC])
    return Letten2019(k, Q, supply)
end

"The coexistence equilibrium reached from the initial state of the original study, if no species is lost on the way."
coexistence(p::Letten2019) =
    coexistence_equilibrium(p, vcat(fill(10.0, p.nC), ones(p.n - p.nC)); floor=ABSENT_BELOW, longest=1e7,
                            solver=Rodas5P(), lost_below=1e-9, can_be_lost=species(p))

# --- Screening: most draws have no stable equilibrium with every species ---

# At such an equilibrium the resources R solve sum_j mu R_j / (k_ij + R_j) = m for every consumer i.  All solutions are
# found once for a complex k, and followed from there to the k of every draw.
struct LettenScreen
    equations::System
    k0::Vector{ComplexF64}
    R0::Vector{Vector{ComplexF64}}
end

function LettenScreen(nC; mu=0.1, m=0.03)
    @var R[1:nC] k[1:nC, 1:nC]
    consumers = [mu * sum(R[j] * prod(Expression[k[i, l] + R[l] for l in 1:nC if l != j]) for j in 1:nC) -
                 m * prod(k[i, l] + R[l] for l in 1:nC) for i in 1:nC]
    equations = System(consumers; variables=R, parameters=vec(k))
    k0 = randn(MersenneTwister(12345), ComplexF64, nC^2)
    return LettenScreen(equations, k0, solutions(solve(equations; target_parameters=k0, show_progress=false)))
end

function has_stable_coexistence(screen::LettenScreen, p::Letten2019)
    found = solve(screen.equations, screen.R0; start_parameters=screen.k0, target_parameters=vec(p.k),
                  show_progress=false)
    return any(real_solutions(found)) do R
        all(0 .< R .< 1) || return false
        uptake = [p.Q[i, j] * p.mu * R[j] / (p.k[i, j] + R[j]) for j in eachindex(R), i in 1:p.nC]
        N = uptake \ (p.supply == "logistic" ? p.r .* R .* (1 .- R) : p.d .* (1 .- R))
        return all(>(ABSENT_BELOW), N) && is_stable(p, [N; R])
    end
end
