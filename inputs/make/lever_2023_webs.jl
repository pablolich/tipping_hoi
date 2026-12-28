#!/usr/bin/env julia
# Makes inputs/lever_2023_webs.json from the webs drawn by inputs/make/lever_2023_webs.m: the first 50 webs of 4 and of
# 10 species that are connected and have a stable equilibrium with every species.
#
#   julia --project=. inputs/make/lever_2023_webs.jl WEBS_DIR OUT.json [NUMBER]

include(joinpath(@__DIR__, "..", "..", "models", "all.jl"))

const LEAST_STABLE = -1e-4                                              # leading eigenvalue of the community matrix

number(v) = v === nothing ? 0.0 : Float64(v)                            # MATLAB's NaN: a rate that a species lacks

"The parameters that `lever_2023_community` needs, from those of the original code."
function parameters_of(web)
    n = length(web["RT"])
    R, K, J, total = (number.(web[key]) for key in ("Ri", "Ki", "Jk", "totFeedRate"))
    links = web["INT_list_t_REL"]
    first(links) isa AbstractVector || (links = [links])                # a single link is written as one row
    return Dict("web" => web["web"], "r" => web["RT"], "x_star" => web["Neq_target"], "J" => J,
                "psi" => [total[i] > 0 ? total[i] / J[i] : 0.0 for i in 1:n],
                "C" => [[R[i] > 0 ? web["kappa"][i][j] * (R[i] / K[i]) : 0.0 for j in 1:n] for i in 1:n],
                "links" => [Dict("prey" => Int(l[1]), "consumer" => Int(l[2]), "theta" => l[3], "epsilon" => l[4],
                                 "phi" => l[5]) for l in links])
end

function is_connected(web)
    reached, n = Set(1), length(web["r"])
    for _ in 1:n, l in web["links"]
        l["prey"] in reached && push!(reached, l["consumer"])
        l["consumer"] in reached && push!(reached, l["prey"])
    end
    return length(reached) == n
end

function selected_webs(dir, n, most)
    kept = Dict{String,Any}[]
    for file in sort(filter(startswith("web_$(n)_"), readdir(dir)))
        web = parameters_of(read_json(joinpath(dir, file)))
        is_connected(web) || continue
        leading_eigenvalue(lever_2023_community(web)...) <= LEAST_STABLE && push!(kept, web)
        length(kept) == most && break
    end
    return kept
end

make_webs(dir, out, most="50") =
    write_json(out, Dict(string(n) => selected_webs(dir, n, parse(Int, most)) for n in (4, 10)))

abspath(PROGRAM_FILE) == @__FILE__() && make_webs(ARGS...)
