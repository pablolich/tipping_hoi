#!/usr/bin/env julia
# Fig. 1e, dots: the boundaries of the community of Fig. 1 found numerically along 64 directions, evenly spaced in angle.
#
#   julia --project=. reproduce/fig1e_points.jl [OUT_DIR]                              (OUT_DIR: source_data by default)

include(joinpath(@__DIR__, "..", "pipeline", "boundary_scan.jl"))

function main_fig1e(out_dir="source_data"; n_directions=64, largest=8.0)
    c = read_json(joinpath(@__DIR__, "..", "inputs", "fig1_community.json"))
    A = from_nested(Matrix{Float64}, c["A"])
    B = permutedims(from_nested(Array{Float64,3}, c["B"]), (2, 3, 1))              # the affected species comes last
    r0, x0 = Float64.(c["r0"]), Float64.(c["x0"])
    p = at_alpha(HOIModel(r0, A, B), c["alpha"])
    U = stack([cos(2pi * m / n_directions), sin(2pi * m / n_directions)] for m in 0:n_directions-1)
    kinds = Dict(:negative => "transcritical", :fold => "fold", :unstable => "hopf")
    mkpath(out_dir)
    open(joinpath(out_dir, "fig1e_points.tsv"), "w") do io
        println(io, "kind\tstress\tr1\tr2")
        for d in scan_community(p, x0, U; largest)
            haskey(kinds, d.flag) && println(io, join([kinds[d.flag]; d.delta_c; r0 .+ d.delta_c .* U[:, d.direction]], '\t'))
        end
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && main_fig1e(ARGS...)
