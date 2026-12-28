#!/usr/bin/env julia
# Fig. 2c, white markers: the fold probability of the community of Fig. 1 (alpha = 0.5; 128 directions evenly spaced in
# angle) and of the community of Fig. 2a (alpha = 1; 128 directions evenly spread over the sphere).
#
#   julia --project=. reproduce/fig2c_markers.jl [OUT_DIR]                             (OUT_DIR: source_data by default)

include(joinpath(@__DIR__, "..", "pipeline", "boundary_scan.jl"))

function illustrated_community(file, alpha)
    c = read_json(joinpath(@__DIR__, "..", "inputs", file))
    B = permutedims(from_nested(Array{Float64,3}, c["B"]), (2, 3, 1))              # the affected species comes last
    return at_alpha(HOIModel(Float64.(c["r0"]), from_nested(Matrix{Float64}, c["A"]), B), alpha), Float64.(c["x0"])
end

circle(n) = stack([cos(2pi * m / n), sin(2pi * m / n)] for m in 0:n-1)

"n directions evenly spread over the sphere (Fibonacci lattice)."
function sphere(n)
    return stack(1:n) do m
        z, angle = 1 - (2m - 1) / n, pi * (1 + sqrt(5)) * (m - 0.5)
        [sqrt(1 - z^2) * cos(angle), sqrt(1 - z^2) * sin(angle), z]
    end
end

function main_fig2c(out_dir="source_data")
    mkpath(out_dir)
    open(joinpath(out_dir, "fig2c_markers.tsv"), "w") do io
        println(io, "community\talpha\tfold_probability")
        for (name, file, alpha, U) in (("Fig. 1", "fig1_community.json", 0.5, circle(N_DIRECTIONS)),
                                       ("Fig. 2a", "fig2a_community.json", 1.0, sphere(N_DIRECTIONS)))
            p, x0 = illustrated_community(file, alpha)
            directions = scan_community(p, x0, U)
            println(io, join([name, alpha, count(d -> d.flag === :fold, directions) / N_DIRECTIONS], '\t'))
        end
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && main_fig2c(ARGS...)
