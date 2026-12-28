# All the models of the paper.

include(joinpath(@__DIR__, "..", "utils", "settings.jl"))
include(joinpath(@__DIR__, "..", "utils", "community_model.jl"))

using Distributions

include(joinpath(@__DIR__, "hoi.jl"))
include(joinpath(@__DIR__, "gibbs_2024.jl"))
include(joinpath(@__DIR__, "lever_2014.jl"))
include(joinpath(@__DIR__, "aguade_gorgorio_2024.jl"))
include(joinpath(@__DIR__, "karatayev_2023.jl"))
include(joinpath(@__DIR__, "mougi_2024.jl"))
include(joinpath(@__DIR__, "gao_2016.jl"))
include(joinpath(@__DIR__, "letten_2019.jl"))
include(joinpath(@__DIR__, "lever_2023.jl"))
include(joinpath(@__DIR__, "qian_2020.jl"))
include(joinpath(@__DIR__, "hatton_2024.jl"))
include(joinpath(@__DIR__, "marsland_2019.jl"))
include(joinpath(@__DIR__, "zenari_2026.jl"))
