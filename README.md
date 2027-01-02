# Tipping points are typical in ecosystems with higher-order interactions

Code that produces the data plotted in the figures of the paper and of its Supplementary Information.

It draws communities of interacting species from thirteen ecological models, follows the equilibrium with every species as
environmental stress changes the species' growth rates, and finds where and how this equilibrium is lost: by the gradual
extinction of a species (transcritical bifurcation), abruptly (fold), or through oscillations (Hopf bifurcation).

`source_data/` holds the plotted values of every panel as text tables; its own README explains their columns. The scripts here produce these tables from
scratch. The scripts that only draw the figures from the tables are not included.

## Contents

| Folder | |
|---|---|
| `settings.toml` | the numerical settings shared by the simulations; only the search of Fig. 4 has its own |
| `models/` | one file per model: its equations and how its communities are drawn |
| `pipeline/` | the methods: first boundary along a stress (`boundary_scan.jl`), state after a fold (`state_after_fold.jl`), return when the stress is lowered (`return_after_fold.jl`), search for the worst perturbations (`worst_perturbations.py`), nonlinearity (`alpha_eff.jl`) |
| `utils/` | what the pipeline and the models share: the interface of the models and the details of the numerical continuation |
| `reproduce/` | one or a few short scripts per figure |
| `inputs/` | parameters that are not drawn by the code: chosen communities, parameter combinations and lists of batches; `inputs/make/` has the code behind those of Gao 2016, Letten 2019 and Lever 2023 |
| `source_data/` | the plotted values |
| `tests/` | checks on cases with a known answer |

## Installation

Needs [Julia](https://julialang.org) (1.12 was used; 1.10 or later) and Python (3.14 was used; 3.11 or later), on Linux
(Red Hat Enterprise Linux 8.4 was used) or macOS. No special hardware. Installing takes 10–20 minutes, most of it Julia
compiling its packages once.

```bash
git clone https://github.com/pablolich/tipping_hoi && cd tipping_hoi
julia --project=. -e 'using Pkg; Pkg.instantiate()'
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

Run all commands from the root of the repository.

## Demo (2 minutes)

```bash
julia --project=. reproduce/fig2c_markers.jl demo
```

follows the equilibria of the two communities illustrated in Figs 1 and 2a along 128 directions of stress each, and
writes the share of directions that end at a fold, the white markers of Fig. 2c, to `demo/fig2c_markers.tsv`:

```
community	alpha	fold_probability
Fig. 1	0.5	0.265625
Fig. 2a	1.0	0.625
```

To test the installation further, `julia --project=. tests/runtests.jl` (about 3 minutes) compares every model's equations
with its rates of change, and follows 28 communities with known tipping points through the pipeline.

## Reproducing the figures

Scripts write their tables to `source_data/` unless another folder is given as last argument. Each script says at its
top what it computes and what is in its tables. Steps marked with a time in core-hours were run on a cluster, with one
job per community or batch; their output is at Zenodo (https://doi.org/10.5281/zenodo.19892156, version 2), except for
the searches of Fig. 4 (`out/fig4/searches`) and the scans of the saturating communities (`out/si/scans`). Communities
are independent of each other and all random numbers are seeded, so any of them can be recomputed alone. Writing the
communities takes minutes. `pipeline/boundary_scan.jl` skips communities already done and can share out the work: with
`3/50` as last argument it does the third of 50 parts.

To make the tables without the cluster steps, download the five `.zip` files of that record into this folder and unpack them:

```bash
for file in fig2 fig3 fig4 fig5 si_attractors; do unzip -q $file.zip; done
```

They fill `out/` with the files that the commands below would write. Then run only the lines with `*_tables.py`. The README of
the record says which results come from an earlier version of this code.

### Fig. 1, and the Supplementary figure on the three ways coexistence is lost

```bash
python reproduce/fig1.py                                     # fig1abcd, fig1b_cycle, fig1_thresholds, fig1e_edges, si_eigenvalues
julia --project=. reproduce/fig1e_points.jl                  # fig1e_points
```

### Fig. 2

```bash
python reproduce/fig2a.py                                    # fig2a_edges, fig2a_spokes, fig2a_curves
julia --project=. reproduce/fig2c_markers.jl                 # fig2c_markers
julia --project=. reproduce/fig2_communities.jl out/fig2/communities
julia --project=. pipeline/boundary_scan.jl out/fig2/communities out/fig2/scans      # 90 core-hours
python reproduce/fig2_tables.py out/fig2/scans               # fig2b, fig2c
```

### Fig. 3

```bash
for batch in $(seq 1411); do julia --project=. reproduce/fig3_scan.jl $batch out/fig3; done                    # 3,000 core-hours
python reproduce/fig3_tables.py out/fig3                     # fig3a, fig3b, fig3c, fig3d, fig3e
```

### Fig. 4

```bash
julia --project=. reproduce/fig4_communities.jl out/fig4/communities
for community in out/fig4/communities/*.json; do
  name=$(basename $community .json)
  for repeat in 0 1 2 3 4; do python pipeline/worst_perturbations.py $community $repeat out/fig4/searches/${name}_r$repeat.json; done
  julia --project=. reproduce/fig4_community.jl $community out/fig4/searches out/fig4/folds                    # 3,000 core-hours in all
done
python reproduce/fig4_tables.py out/fig4/folds               # fig4a, fig4b, fig4b_marginals, fig4c, fig4c_inset, fig4d_points, fig4d_medians
```

The search limits how long (in computer time) it follows a community after a fold, so on a slower computer it can take
slightly different paths. The perturbations it finds are all followed again without this limit.

### Fig. 5, and the Supplementary figure on two measures of nonlinearity

```bash
julia --project=. reproduce/fig5a.jl                         # fig5a, fig5a_thresholds
for variant in $(julia --project=. reproduce/fig5_communities.jl); do for n in 4 10; do                        # 25 core-hours
  [ $variant$n = letten_2019_chemostat10 ] && continue       # this variant is only run at 4 species
  julia --project=. reproduce/fig5_communities.jl $variant $n out/fig5/communities/${variant}_n$n
  julia --project=. pipeline/boundary_scan.jl out/fig5/communities/${variant}_n$n out/fig5/scans/${variant}_n$n
  julia --project=. pipeline/alpha_eff.jl out/fig5/communities/${variant}_n$n out/fig5/scans/${variant}_n$n out/fig5/alpha_eff/${variant}_n$n.tsv
done; done
python reproduce/fig5_tables.py out/fig5/alpha_eff           # fig5b, fig5c
```

### Other Supplementary figures

```bash
# Scaling of the spectral threshold
python reproduce/si_threshold.py                             # si_threshold, si_threshold_exceeded
# Boundaries at which a second equilibrium appears
python reproduce/si_critical_curve.py                        # si_critical_curve
# Examples of tipping points in the published models (10 minutes)
julia --project=. reproduce/si_tipping_points.jl             # si_tipping_points, si_tipping_points_folds
# Attractors before the stress and just past the fold, for the communities of Fig. 2 and of the saturating model
julia --project=. reproduce/si_attractors_communities.jl out/si/communities
julia --project=. pipeline/boundary_scan.jl out/si/communities out/si/scans
julia --project=. reproduce/si_attractors.jl out/fig2/communities out/fig2/scans out/si/attractors_hoi         # 350 core-hours in all
julia --project=. reproduce/si_attractors.jl out/si/communities out/si/scans out/si/attractors_saturating
python reproduce/si_attractors_tables.py out/si/attractors_hoi out/si/attractors_saturating
```

The remaining Supplementary figures are schematics.

## Running your own model

A model is a structure with the parameters of a community and one function with its per-capita growth rates; see the top
of `utils/community_model.jl`, and `models/qian_2020.jl` for a short example.

## Citation

If you use this code, please cite: Lechón-Alonso, P. et al. Tipping points are typical in ecosystems with higher-order
interactions. Preprint, https://doi.org/10.64898/2026.04.24.720639 (2026).

## Licence

MIT (`LICENSE`).
