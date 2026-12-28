#!/usr/bin/env python3
"""Fig. 3: the plotted tables, from the output of reproduce/fig3_scan.jl for all batches.

    python reproduce/fig3_tables.py BATCHES_DIR [OUT_DIR]                            (OUT_DIR: source_data by default)

A point is a species pool (heterogeneity sigma, mean mu, correlation rho) and a species richness, with 800 communities.
"""
import csv
import glob
import os
import sys
from collections import defaultdict

import numpy as np
from common import FOLLOWED, bootstrap_mean, write_table

DIRECTIONS = 128
RICHNESS = range(4, 21)
SIGMA, MU, RHO = 4.0, 0.0, 0.0                                         # the baseline shared by b-d
RHO_C = 0.71                                                           # near the correlation at which richness has no effect
PANELS = {                                                             # one line per value; the others at the baseline
    "b": [(s, MU, RHO) for s in (1.0, 2.0, 3.2, 4.0, 5.0, 7.2, 10.0)],
    "c": [(SIGMA, m, RHO) for m in (-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0)],
    "d": [(SIGMA, MU, r) for r in (-1.0, -0.6, -0.3, 0.0, 0.3, RHO_C, 1.0)],
}
PANEL_A = (11.0, 0.0, 30)                                              # sigma, mu and richness of a


def read_points(batches_dir):
    """{(sigma, mu, rho, n): the communities of all batches with these values}"""
    points = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(batches_dir, "batch_*.tsv"))):
        with open(path) as f:
            for row in csv.DictReader(f, delimiter="\t"):
                row["lowest"] = [float(x) for x in row["lowest_abundance_at_folds"].split(",") if x]
                points[tuple(float(row[k]) for k in ("sigma", "mu", "rho", "richness"))].append(row)
    return points


def share(community, flag):
    return int(community[flag]) / DIRECTIONS


def survivors(communities, n):
    """Medians over communities of the heterogeneity, mean and correlation of the survivors' interactions, scaled as those
    of the pool: standard deviation times sqrt(n), mean times n."""
    return tuple(np.median([float(c[k]) for c in communities]) * scale
                 for k, scale in (("sd_A", np.sqrt(n)), ("mean_A", n), ("correlation_A", 1)))


def median_over_folds(communities, rng, resamples=2000):
    """The median of the lowest abundance over all folds, and its 95 % interval from resampling communities."""
    communities = [c["lowest"] for c in communities if c["lowest"]]
    if not communities:
        return np.nan, np.nan, np.nan
    values = np.concatenate(communities)
    owner = np.repeat(np.arange(len(communities)), [len(c) for c in communities])
    order = np.argsort(values)
    values, owner = values[order], owner[order]
    medians = []
    for _ in range(resamples):
        times_drawn = np.bincount(rng.integers(0, len(communities), len(communities)), minlength=len(communities))
        below = np.cumsum(times_drawn[owner].astype(float))
        medians.append(values[np.searchsorted(below, below[-1] / 2)])
    return np.median(values), *np.percentile(medians, [2.5, 97.5])


def main(batches_dir, out_dir="source_data"):
    points = read_points(batches_dir)
    sigma, mu, n = PANEL_A
    rows = []
    for rho in sorted(rho for s, m, rho, k in points if (s, m, k) == PANEL_A):
        communities = points[sigma, mu, rho, n]
        rows.append((rho, *(np.mean([share(c, flag) for c in communities]) for flag in FOLLOWED),
                     survivors(communities, n)[2], len(communities)))
    write_table(out_dir, "fig3a", ("rho_pool", *FOLLOWED.values(), "rho_survivors", "communities"), rows)

    rng = np.random.default_rng(20261207)
    columns = ("sigma_pool", "mu_pool", "rho_pool")
    abruptness = []
    for panel, lines in PANELS.items():
        rows = []
        for line in lines:
            for n in RICHNESS:
                communities = points.get((*line, n))
                if communities:
                    folds = bootstrap_mean([share(c, "fold") for c in communities], rng)
                    rows.append((*line, n, *folds, *survivors(communities, n), len(communities)))
            if points.get((*line, 20)):
                abruptness.append((panel, *line, *median_over_folds(points[(*line, 20)], rng)))
        write_table(out_dir, "fig3" + panel,
                    columns + ("richness", "fold_probability", "ci_low", "ci_high", "sigma_survivors", "mu_survivors",
                               "rho_survivors", "communities"), rows)
    write_table(out_dir, "fig3e", ("panel",) + columns + ("lowest_abundance", "ci_low", "ci_high"), abruptness)


if __name__ == "__main__":
    main(*sys.argv[1:])
