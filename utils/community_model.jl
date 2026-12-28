# The common interface of the models, and what is shared by all of them: the polynomial system that is followed along a
# stress, integration to a steady state, stability, stress directions, and reading and writing communities.
#
# A model is a struct P <: CommunityModel that holds the parameters of one community.  Its dynamics are
#   dx/dt = x .* f(x),  with the per-capita growth rates f under the stress dr.
# The stress dr is added to the growth rates, except in the two models whose files say that it is added to a mortality
# (the directions of stress are drawn uniformly on the sphere, so the sign does not matter).
# In most models f_i is a polynomial plus fractions, and the model gives these with one method,
#   rate_terms(p, x, dr)   for every species i, (polynomial, factors d, fractions), which stands for
#                          f_i = polynomial + sum of numerator / prod(d[K]) over the fractions (numerator, K)
# From it follow the rates themselves, the polynomial system G = P .* f followed by the scan, with the positive factors
# P_i = prod(d), and the community matrix at an equilibrium, diag(x ./ P) J_G.  A model may define these directly
# instead (per_capita_rates, cleared_system and community_scale).  It may also define
#   tracked(p, x), abundances(p, z)   change of variables between abundances and the variables of G (default: none)
#   stressed(p)                       the entries of dr that the stress acts on                     (default: all)

using LinearAlgebra
using Random
using JSON3
using ForwardDiff
using OrdinaryDiffEq: Tsit5, Rodas5P, ODEProblem, DiscreteCallback, terminate!
using SciMLBase: successful_retcode
import OrdinaryDiffEq
using HomotopyContinuation

abstract type CommunityModel end

n_variables(p::CommunityModel) = p.n
tracked(p::CommunityModel, x) = x
abundances(p::CommunityModel, z) = z
stressed(p::CommunityModel) = 1:n_variables(p)

# --- Per-capita growth rates, and the same with their denominators cleared ---

per_capita_rates(p::CommunityModel, x) = per_capita_rates(p, x, zeros(length(x)))

per_capita_rates(p::CommunityModel, x, dr) =
    [polynomial + sum(numerator / prod(d[K]) for (numerator, K) in fractions; init=zero(eltype(x)))
     for (polynomial, d, fractions) in rate_terms(p, x, dr)]

function cleared_system(p::CommunityModel)
    n = n_variables(p)
    @var x[1:n] dr[1:n]
    equations = map(rate_terms(p, Expression.(x), Expression.(dr))) do (polynomial, d, fractions)
        polynomial * prod(d) + sum(numerator * prod(d[setdiff(eachindex(d), K)]) for (numerator, K) in fractions; init=0)
    end
    return System(equations; variables=x, parameters=dr)
end

row_scale(p::CommunityModel, x) = [prod(d) for (_, d, _) in rate_terms(p, x, zeros(length(x)))]

"The vector s such that diag(s) J_G is the community matrix at the equilibrium z."
community_scale(p::CommunityModel, z) = z ./ check_row_scale(row_scale(p, z))

"""
Thrown when a factor P is not positive and finite: the tracked state has left the region where G and f have the same
zeros.  The scan then records the direction as "row_scale_invalid".
"""
struct RowScaleError <: Exception
    index::Int
    value::Float64
end

Base.showerror(io::IO, e::RowScaleError) =
    print(io, "RowScaleError: P[", e.index, "] = ", e.value, " is not positive and finite")

function check_row_scale(P)
    i = findfirst(v -> !(isfinite(v) && v > 0), P)
    i === nothing || throw(RowScaleError(i, P[i]))
    return P
end

# --- Communities on disk: one JSON file each ---

"A community: its model with parameters, the coexistence equilibrium x_star and the stress directions (columns of U)."
struct Community{P<:CommunityModel}
    p::P
    x_star::Vector{Float64}
    U::Matrix{Float64}
    info::Dict{String,Any}
end

nested(M::AbstractMatrix) = [collect(@view M[i, :]) for i in axes(M, 1)]
nested(T::AbstractArray{<:Any,3}) = [[T[i, j, :] for j in axes(T, 2)] for i in axes(T, 1)]
nested(x) = x

from_nested(::Type{T}, v) where {T} = convert(T, v)
from_nested(::Type{String}, v) = String(v)
from_nested(::Type{Vector{T}}, v) where {T} = T[x for x in v]
from_nested(::Type{Matrix{T}}, v) where {T} =
    isempty(v) ? zeros(T, 0, 0) : T[v[i][j] for i in eachindex(v), j in eachindex(v[1])]
from_nested(::Type{Array{T,3}}, v) where {T} =
    T[v[i][j][k] for i in eachindex(v), j in eachindex(v[1]), k in eachindex(v[1][1])]

# The fields that define a model; a model with derived fields lists the others here and has a constructor from them.
stored_fields(::Type{P}) where {P<:CommunityModel} = fieldnames(P)

parameters_dict(p::P) where {P<:CommunityModel} =
    Dict(String(f) => nested(getfield(p, f)) for f in stored_fields(P))
model_from_dict(::Type{P}, d) where {P<:CommunityModel} =
    P((from_nested(fieldtype(P, f), d[String(f)]) for f in stored_fields(P))...)

function write_json(path, payload)
    mkpath(dirname(path))
    open(io -> JSON3.write(io, payload), path * ".tmp", "w")
    mv(path * ".tmp", path; force=true)
end
read_json(path) = JSON3.read(read(path, String), Dict{String,Any})

write_community(path, c::Community) =
    write_json(path, Dict("model" => string(nameof(typeof(c.p))), "parameters" => parameters_dict(c.p),
                          "x_star" => c.x_star, "U" => nested(c.U), "info" => c.info))

read_community(path) = community_from_dict(read_json(path))

function community_from_dict(d)
    P = getfield(@__MODULE__, Symbol(d["model"]))
    return Community(model_from_dict(P, d["parameters"]), Float64.(d["x_star"]),
                     from_nested(Matrix{Float64}, d["U"]), Dict{String,Any}(d["info"]))
end

"The community files of a folder, in order; with part = \"i/N\", every N-th of them from the i-th, to share out the work."
function community_files(dir, part="1/1")
    i, N = parse.(Int, split(part, '/'))
    return sort(filter(f -> endswith(f, ".json"), readdir(dir; join=true)))[i:N:end]
end

# --- Stress directions ---

"n_dirs unit vectors, uniformly distributed over the entries that the stress acts on."
function random_directions(rng::AbstractRNG, n::Int, n_dirs::Int; on=1:n)
    U = zeros(n, n_dirs)
    for k in 1:n_dirs
        v = randn(rng, length(on))
        U[on, k] .= v ./ norm(v)
    end
    return U
end

# --- Dynamics ---

"dx/dt = x .* f(x), in place."
function make_rhs(p::CommunityModel, dr=zeros(n_variables(p)))
    function rhs!(dx, x, _, _)
        dx .= x .* per_capita_rates(p, x, dr)
        return nothing
    end
    return rhs!
end

"""
Integrate dx/dt = rhs! from x0 until every |dx/dt| is below `stop`, or for the time `longest`.
Returns the final state (negative round-off set to 0) and whether it is settled.  The integration also stops, and the
state is not settled, once one of the variables `can_be_lost` falls below `lost_below`.
"""
function integrate_to_steady(rhs!, x0; longest=LONGEST, stop=STOP_BELOW, solver=Tsit5(), lost_below=-Inf,
                             can_be_lost=eachindex(x0), maxiters=10_000_000)
    dx = similar(x0)
    lost(x) = any(i -> x[i] < lost_below, can_be_lost)
    near_steady(x, t) = (rhs!(dx, x, nothing, t); maximum(abs, dx) < stop)
    callback = DiscreteCallback((x, t, _) -> lost(x) || near_steady(x, t), terminate!; save_positions=(false, false))
    sol = OrdinaryDiffEq.solve(ODEProblem(rhs!, x0, (0.0, Float64(longest))), solver; callback=callback,
                               reltol=REL_ERR, abstol=ABS_ERR, save_everystep=false, save_start=false,
                               maxiters=maxiters, verbose=false)
    successful_retcode(sol) || return (x=fill(NaN, length(x0)), settled=false)
    x = max.(sol.u[end], 0.0)
    rhs!(dx, x, nothing, 0.0)
    return (x=x, settled=all(isfinite, x) && maximum(abs, dx) < max(stop, SETTLED) && !lost(sol.u[end]))
end

"""
The equilibrium next to the state x, by Newton's method on the per-capita growth rates of the species present in x, or
`nothing` if there is none within the distance `nearby`.
"""
function equilibrium_next_to(p::CommunityModel, x, dr=zeros(length(x)); nearby=NEWTON_DISTANCE * norm(x))
    present = findall(>(ABSENT_BELOW), x)
    embed(v) = (z = zeros(eltype(v), length(x)); z[present] = v; z)
    isempty(present) && return embed(Float64[])
    rates(v) = per_capita_rates(p, embed(v), dr)[present]
    v = x[present]
    for _ in 1:50
        J = lu(ForwardDiff.jacobian(rates, v); check=false)
        issuccess(J) || return nothing
        step = J \ rates(v)
        v -= step
        all(isfinite, v) || return nothing
        norm(step) <= 1e-10 * norm(v) || continue
        return all(>(0), v) && norm(v - x[present]) <= nearby ? embed(v) : nothing
    end
    return nothing
end

"""
The state reached from x0 under the stress dr, and whether it is settled.  The final state of the integration is
replaced by the equilibrium next to it.  Where there is one the state is settled, also if the error of the integrator
keeps |dx/dt| above `SETTLED`, as it can at large abundances.
"""
function steady_state(p::CommunityModel, x0, dr=zeros(length(x0)); options...)
    x, settled = integrate_to_steady(make_rhs(p, dr), x0; options...)
    all(isfinite, x) || return (x=x, settled=false)
    equilibrium = equilibrium_next_to(p, x, dr)
    return equilibrium === nothing ? (x=x, settled=settled) : (x=equilibrium, settled=true)
end

"""
The stable coexistence equilibrium reached from x0, or `nothing` if the dynamics do not settle, if an abundance is not
above `floor`, or if the equilibrium is not stable.  The options are those of `integrate_to_steady`.
"""
function coexistence_equilibrium(p::CommunityModel, x0; floor=1e-2, options...)
    x, settled = steady_state(p, x0; options...)
    settled && all(>(floor), x) || return nothing
    return is_stable(p, x) ? x : nothing
end

"The community matrix diag(x) df/dx at an equilibrium x under the stress dr."
community_matrix(p::CommunityModel, x, dr=zeros(length(x))) =
    Diagonal(x) * ForwardDiff.jacobian(y -> per_capita_rates(p, y, dr), x)

"Real part of the leading eigenvalue of the community matrix, and |Im| of that eigenvalue."
leading_eigenvalue(p::CommunityModel, x, dr=zeros(length(x))) = maximum(real, eigvals(community_matrix(p, x, dr)))
leading_frequency(p::CommunityModel, x, dr) = abs(imag(argmax(real, eigvals(community_matrix(p, x, dr)))))

is_stable(p::CommunityModel, x) = leading_eigenvalue(p, x) < -LAMBDA_TOL

"Is the equilibrium x under the stress dr stable within the species present in it?"
function is_stable_within(p::CommunityModel, x, dr)
    present = x .> 0
    return !any(present) || maximum(real, eigvals(community_matrix(p, x, dr)[present, present])) < -LAMBDA_TOL
end

"""
Is the equilibrium x under the stress dr, in which some species may be absent, an attractor?  It has to be stable within
the species present, and no absent species may be able to grow.
"""
is_attractor(p::CommunityModel, x, dr=zeros(length(x))) =
    all(<(INVADES_ABOVE), per_capita_rates(p, x, dr)[x.<=0]) && is_stable_within(p, x, dr)
