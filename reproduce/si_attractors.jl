#!/usr/bin/env julia
# Supplementary Sec. 1.5: every equilibrium of every subset of the species of a community, without stress and just past
# the first ten folds, and how many of them are attractors.  For the communities of up to 10 species of a folder: those
# of Fig. 2 (reproduce/fig2_communities.jl) or of the saturating model (reproduce/si_attractors_communities.jl).
#
#   julia --project=. reproduce/si_attractors.jl COMMUNITIES_DIR SCANS_DIR OUT_DIR [PART/PARTS]
#
# SCANS_DIR is the output of pipeline/boundary_scan.jl.  Writes OUT_DIR/<community>.tsv, one line per value of alpha and
# direction (0: no stress), with the number of attractors, the number with every species present, and the number of
# species sets of which not every solution was found.  PART/PARTS, such as 3/20, takes every 20th community.
#
# In both models the equilibrium conditions of k species are k quadratic equations.  For each k, one system with random
# complex coefficients is solved from scratch, and its solutions are then followed to the coefficients of every
# community, stress and set of k species (a parameter homotopy).  All are certified by interval arithmetic.

include(joinpath(@__DIR__, "..", "models", "all.jl"))

HomotopyContinuation.set_default_compile(:none)                         # compiling the large systems takes longer than solving

const MOST_FOLDS = 10
const RESTARTS   = 4                                                  # random systems tried when solutions are missing

# --- The equilibrium conditions of k species ---

pairs_of(k) = [(j, l) for j in 1:k for l in j:k]

"The equations of k species with their coefficients as parameters."
function equations(::Type{HOIModel}, k)
    @var x[1:k] r[1:k] a[1:k, 1:k] b[1:k, 1:k*(k+1)÷2]
    eqs = [r[i] + sum(a[i, j] * x[j] for j in 1:k) + sum(b[i, m] * x[j] * x[l] for (m, (j, l)) in enumerate(pairs_of(k)))
           for i in 1:k]
    return System(eqs; variables=x, parameters=[r; vec(a); vec(b)])
end

function equations(::Type{Zenari2026}, k)
    @var y[1:k] r[1:k] a[1:k, 1:k] c
    eqs = [(1 - y[i]) * (r[i] + sum(a[i, j] * y[j] for j in 1:k if j != i; init=0)) - c * y[i] for i in 1:k]
    return System(eqs; variables=y, parameters=[r; [a[i, j] for i in 1:k for j in 1:k if i != j]; c])
end

"The coefficients for the species set S under the stress dr."
function coefficients(p::HOIModel, S, dr)
    quadratic(i, j, l) = j == l ? p.B[j, j, i] : p.B[j, l, i] + p.B[l, j, i]
    return [p.r[S] + dr[S]; vec(p.A[S, S]); vec([quadratic(i, S[j], S[l]) for i in S, (j, l) in pairs_of(length(S))])]
end
coefficients(p::Zenari2026, S, dr) = [1 .+ dr[S]; [p.A[i, j] / p.h for i in S for j in S if i != j]; 1 / p.h]

n_solutions(::Type{HOIModel}, k) = 2^k
n_solutions(::Type{Zenari2026}, k) = 2^k - k                          # the others lie at infinity, because A_ii = 0
n_solutions(p::CommunityModel, k) = n_solutions(typeof(p), k)
# If A_ij = -A_ji, there is one solution at infinity for every odd set of species, because odd antisymmetric matrices are
# singular.
n_solutions(p::Zenari2026, k) = p.A == -p.A' ? 2^(k - 1) : n_solutions(Zenari2026, k)

is_admissible(::HOIModel, x) = all(>(0), x)
is_admissible(::Zenari2026, y) = all(v -> 0 < v < 1, y)

# --- Solving them ---

const RANDOM_SYSTEMS = Dict{Any,Any}()

"The equations of k species, and random complex coefficients with all their solutions."
function random_system(P, k, attempt)
    get!(RANDOM_SYSTEMS, (P, k, attempt)) do
        F, rng = equations(P, k), MersenneTwister(1000k + attempt)
        for _ in 1:5
            start = randn(rng, ComplexF64, length(parameters(F)))
            found = solutions(solve(F; target_parameters=start, show_progress=false, threading=false))
            length(found) == n_solutions(P, k) && return (; F, start, found)
        end
        error("solutions missing for $k species")
    end
end

"The solutions for each of the given coefficients."
follow(system, targets) =
    [solutions(result) for (result, _) in solve(system.F, system.found; start_parameters=system.start,
                                                target_parameters=targets, show_progress=false, threading=false)]

"Every equilibrium at which k species are present, and the number of species sets with solutions missing."
function equilibria(p::P, k, dr) where {P}
    sets = [findall(i -> isodd(m >> (i - 1)), 1:n_variables(p)) for m in 1:2^n_variables(p)-1 if count_ones(m) == k]
    targets = [coefficients(p, S, dr) for S in sets]
    system = random_system(P, k, 1)
    states, incomplete = Vector{Float64}[], 0
    for (S, target, found) in zip(sets, targets, follow(system, targets))
        attempt = 1
        certificates = certify(system.F, found, target; show_progress=false, threading=false)
        while ndistinct_certified(certificates) < n_solutions(p, k) && attempt < RESTARTS
            attempt += 1
            append!(found, only(follow(random_system(P, k, attempt), [target])))
            certificates = certify(system.F, found, target; show_progress=false, threading=false)
        end
        incomplete += ndistinct_certified(certificates) < n_solutions(p, k)
        for c in distinct_certificates(certificates)
            z = real.(solution_approximation(c))
            is_real(c) && is_admissible(p, z) || continue
            state = zeros(n_variables(p))
            state[S] = z
            push!(states, abundances(p, state))
        end
    end
    return states, incomplete
end

"Without HOIs the equations are linear: one equilibrium per species set."
function linear_equilibria(p::HOIModel, k, dr)
    n = n_variables(p)
    states = map(filter(m -> count_ones(m) == k, 1:2^n-1)) do m
        S = findall(i -> isodd(m >> (i - 1)), 1:n)
        x = zeros(n)
        x[S] = -p.A[S, S] \ (p.r[S] + dr[S])
        all(>(0), x[S]) ? x : nothing
    end
    return Vector{Float64}[x for x in states if x !== nothing], 0
end

"The number of attractors, of attractors with every species present, and of species sets with solutions missing."
function count_attractors(p, dr)
    linear = p isa HOIModel && all(iszero, p.B)
    n = n_variables(p)
    attractors, incomplete = Int(is_attractor(p, zeros(n), dr)), 0
    with_all = 0
    for k in 1:n
        states, missing_sets = linear ? linear_equilibria(p, k, dr) : equilibria(p, k, dr)
        found = count(x -> is_attractor(p, x, dr), states)
        attractors += found
        incomplete += missing_sets
        k == n && (with_all = found)
    end
    return attractors, with_all, incomplete
end

function main(communities_dir, scans_dir, out_dir, part="1/1")
    mkpath(out_dir)
    for file in community_files(communities_dir, part)
        c = read_community(file)
        out = joinpath(out_dir, splitext(basename(file))[1] * ".tsv")
        n_variables(c.p) <= 10 && !isfile(out) || continue
        open(out * ".tmp", "w") do io
            println(io, "alpha\tdirection\tattractors\twith_every_species\tincomplete_sets")
            for scan in read_json(joinpath(scans_dir, basename(file)))["scans"]
                p = scan["alpha"] === nothing ? c.p : at_alpha(c.p, scan["alpha"])
                folds = findall(d -> d["flag"] == "fold", scan["directions"])
                for k in [0; first(folds, MOST_FOLDS)]
                    delta = k == 0 ? 0.0 : scan["directions"][k]["delta_c"] * (1 + RELEASE)
                    dr = k == 0 ? zeros(n_variables(p)) : delta .* c.U[:, k]
                    println(io, join((something(scan["alpha"], ""), k, count_attractors(p, dr)...), '\t'))
                end
            end
        end
        mv(out * ".tmp", out; force=true)
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS...)
