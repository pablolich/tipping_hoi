#!/usr/bin/env julia
# Fig. 3: assembles the communities of one batch of inputs/fig3_batches.tsv and finds their first boundary along 128
# stress directions.
#
#   julia --project=. reproduce/fig3_scan.jl BATCH OUT_DIR        with BATCH = 1 ... 1411 (minutes to hours each)
#
# Writes OUT_DIR/batch_<BATCH>.tsv, one line per community: the number of directions that end at each kind of boundary,
# the statistics of the interactions among the survivors, and the lowest abundance at every fold.

include(joinpath(@__DIR__, "saturating_communities.jl"))
include(joinpath(@__DIR__, "..", "pipeline", "boundary_scan.jl"))
using Statistics

const EXITS = [:negative, :fold, :unstable, :success, :unstable_at_start, :tracker_failure, :row_scale_invalid]

function interaction_statistics(A)
    n = size(A, 1)
    pairs = [(i, j) for i in 1:n for j in i+1:n]
    all_entries = [A[i, j] for i in 1:n for j in 1:n if i != j]
    return mean(all_entries), std(all_entries), cor([A[i, j] for (i, j) in pairs], [A[j, i] for (i, j) in pairs])
end

function main_fig3(number, out_dir; most=typemax(Int))
    batch = saturating_batches()[number]
    mkpath(out_dir)
    out = joinpath(out_dir, "batch_$(lpad(number, 4, '0')).tsv")
    open(out * ".tmp", "w") do io
        println(io, join([collect(string.(keys(batch)))[1:end-1]; "attempt"; string.(EXITS); "mean_A"; "sd_A"; "correlation_A";
                          "lowest_abundance_at_folds"], '\t'))
        for c in saturating_communities(batch; most=min(most, batch.communities))
            directions = scan_community(c.p, c.x_star, c.U)
            exits = [count(d -> d.flag === exit, directions) for exit in EXITS]
            lowest = [minimum(abundances(c.p, d.x_boundary)) for d in directions if d.flag === :fold]
            println(io, join([collect(batch)[1:end-1]; c.attempt; exits; collect(interaction_statistics(c.p.A));
                              join(lowest, ',')], '\t'))
            flush(io)
        end
    end
    mv(out * ".tmp", out; force=true)
end

abspath(PROGRAM_FILE) == @__FILE__() && main_fig3(parse(Int, ARGS[1]), ARGS[2])
