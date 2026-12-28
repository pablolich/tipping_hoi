# The path tracker of one community and the leading eigenvalue of its community matrix.
# Needs HomotopyContinuation, LinearAlgebra and utils/settings.jl.

"""
The tracker, the compiled system and the buffers used to follow one community.

At an equilibrium z of the tracked system G the community matrix is diag(scale(z)) J_G.
"""
mutable struct ScanWorkspace{TTracker,TCompiled}
    tracker::TTracker
    compiled_system::TCompiled
    p_eval::Vector{Float64}
    f_eval::Vector{Float64}
    jac_f::Matrix{Float64}
    jac_comm::Matrix{Float64}
    scale::Function
end

# `system` is the system to track and `compiled` the form in which its Jacobian is evaluated.
function ScanWorkspace(system, compiled, n::Int; scale::Function)
    H = ParameterHomotopy(system, zeros(n), zeros(n))
    tracker = Tracker(H; options=TrackerOptions(max_steps=MAX_STEPS_PT))
    return ScanWorkspace(tracker, compiled, zeros(Float64, n),
                         Vector{Float64}(undef, n), Matrix{Float64}(undef, n, n),
                         Matrix{Float64}(undef, n, n), scale)
end

"Leading eigenvalue (real part) of the community matrix at the equilibrium z under the stress dr."
function lambda_max_equilibrium_hc!(ws::ScanWorkspace, z::AbstractVector{<:Real}, dr::AbstractVector{<:Real})
    evaluate_and_jacobian!(ws.f_eval, ws.jac_f, ws.compiled_system, z, dr)
    mul!(ws.jac_comm, Diagonal(ws.scale(z)), ws.jac_f)
    return maximum(real, eigvals!(ws.jac_comm))
end
