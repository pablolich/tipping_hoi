# Columns of the tables

One table per panel, or part of a panel. Each is written by the script named in the main README.
In all tables `stress` (or `delta`) is the size of the change in growth rates, `n` and `richness` are numbers of species,
and `ci_low`, `ci_high` limit a 95 % interval from resampling communities. Kinds of boundary: `transcritical` (a species
goes extinct gradually), `fold`, `hopf`, `none` (no boundary up to the largest stress).

| Table | Columns |
|---|---|
| `fig1abcd` | abundances `x1`, `x2` of the equilibria of each panel against `stress`; `state`: stable, unstable, or `after` (a species is lost) |
| `fig1b_cycle` | lowest and highest abundances during the oscillations of panel b |
| `fig1_thresholds` | stress and abundances at the boundary of each panel, and at the `return` of panel c (the first computed point past them) |
| `fig1e_edges` | edges of the region of stable coexistence in the plane of the growth rates `r1`, `r2`; `line` numbers the pieces of a curve |
| `fig1e_points` | the boundaries found numerically along 64 directions |
| `fig2a_edges`, `fig2a_spokes` | first boundary along directions all around the unstressed growth rates, and along the 24 directions drawn, for each HOI strength `alpha` |
| `fig2a_curves` | transcritical and fold curves beyond the first boundary; `line` numbers the pieces |
| `fig2b` | share of directions that end at each kind of boundary, communities of 5 species |
| `fig2c` | mean `fold_probability` (share of directions that end at a fold) per class of richness |
| `fig2c_markers` | the same for the communities of Fig. 1 and Fig. 2a |
| `fig3a` | share of directions per kind of boundary against the correlation in the pool, and median correlation among the survivors |
| `fig3b`, `fig3c`, `fig3d` | mean fold probability against richness; `sigma`, `mu`, `rho`: interaction heterogeneity, mean and correlation in the pool and (medians) among the survivors |
| `fig3e` | median over folds of the lowest abundance at the fold, 20 species; `panel`: the panel with the same line; `nan`: no folds (drawn at 0) |
| `fig4a` | share of communities by the largest loss of species that a perturbation causes, and share of the folds along random directions by the species they remove (0.7 % of them, at `mu` = -6, remove none) |
| `fig4b` | species left against stress per species: median and quartiles over communities for the worst perturbations, median for typical ones |
| `fig4b_marginals` | share of worst and of typical perturbations per bin of stress; `worst_collapse_share`: the part of the worst ones that remove 10 or more species |
| `fig4c`, `fig4c_inset` | median evenness of the worst perturbations by the species they remove; share of them per bin of mean change in growth rate |
| `fig4d_points`, `fig4d_medians` | `hysteresis` of each fold (1 - stress at the return / stress at the fold; 1 if the community does not return before zero stress), and medians per class of extinctions |
| `fig5a` | abundance of the ten pollinators against the driver of decline `d_A`, for the stable, unstable and collapsed equilibria and for numerical integrations |
| `fig5a_thresholds` | `d_A` at the fold of the coexistence branch (`delta_F`) and at the return (`delta_R`) |
| `fig5b` | per model variant and richness, mean and standard deviation over communities of the nonlinearity `alpha_eff`, of its local counterpart `alpha_taylor` (Supplementary figure) and of the fold probability |
| `fig5c` | change of the mean fold probability from 4 to 10 species, and half the width of its 95 % interval |
| `si_eigenvalues` | eigenvalues of the community matrix `J` and of its factors `diag(x)` and `J_F` along the stable equilibria of Fig. 1a–c |
| `si_threshold` | spectral threshold `delta_A` of random matrices and its `bound` |
| `si_threshold_exceeded` | share of 20,000 matrices above the bound |
| `si_critical_curve` | per community (`panel`) and `alpha`, each `crossing` of the critical curve at the distance `eta` along one direction of the abundances, and the distance `eta_feas` at which a species reaches zero |
| `si_tipping_points` | bifurcation diagrams of 28 communities: abundances against stress relative to the fold; `curve`: before or after the fold, or the extremes of a cycle; `state`: stable, unstable or invadable (an absent species could grow) |
| `si_tipping_points_folds` | their folds: `outcome`, the group in the figure; `after`, the state after the fold; `species_lost`, their numbers; `return`, whether the state before the fold is restored when the stress is lowered, and at which stress relative to the fold |
| `si_attractors_hoi`, `si_attractors_saturating` | share of communities with two or more attractors, and with a further attractor with every species, without stress and just past the first ten folds of each community; `counts`: states of stress examined; `counts_incomplete`: those in which a solution may be missing |
