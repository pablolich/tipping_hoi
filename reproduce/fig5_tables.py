#!/usr/bin/env python3
"""Fig. 5b and c, and the Supplementary figure on two measures of nonlinearity: nonlinearity and fold probability of the
published models, and how the fold probability changes from 4 to 10 species.

    python reproduce/fig5_tables.py ALPHA_DIR [OUT_DIR]                              (OUT_DIR: source_data by default)

ALPHA_DIR holds VARIANT_nRICHNESS.tsv, the output of pipeline/alpha_eff.jl for every variant of fig5_communities.jl.

fig5b   mean and standard deviation over communities, per variant and richness (alpha_taylor, the local measure, is
        drawn in the Supplementary figure only)
fig5c   change of the mean fold probability, with its 95 % interval, for the variants with folds
"""
import json
import os
import sys

import numpy as np

from common import write_table


def read(path):
    """alpha_eff, alpha_taylor and fold probability of every community (rows)."""
    values = np.loadtxt(path, skiprows=1, ndmin=2)[:, 1:]
    if os.path.basename(path).startswith("gao_2016"):
        values = one_per_network(values, path)
    return values


def one_per_network(values, path):
    """Draws of the same species of the same network are one community: the average over its draws."""
    richness = os.path.splitext(path)[0].rsplit("_n", 1)[1]
    with open(os.path.join(os.path.dirname(__file__), "..", "inputs", "gao_2016_subnetworks.json")) as f:
        draws = [(d["network"], tuple(d["species"])) for d in json.load(f)[richness]]
    assert len(draws) == len(values), f"{path}: {len(values)} communities, {len(draws)} networks"
    return np.array([np.mean([v for v, d in zip(values, draws) if d == one], axis=0) for one in dict.fromkeys(draws)])


def main(alpha_dir, out_dir="source_data"):
    means = {}
    for name in sorted(os.listdir(alpha_dir)):
        variant, richness = os.path.splitext(name)[0].rsplit("_n", 1)
        values = read(os.path.join(alpha_dir, name))
        columns = [np.nanmean(values, axis=0), np.nanstd(values, axis=0)]
        means[variant, int(richness)] = (*np.transpose(columns).ravel(), len(values))
    write_table(out_dir, "fig5b", ["variant", "richness", "alpha_eff_mean", "alpha_eff_sd", "alpha_taylor_mean",
                                   "alpha_taylor_sd", "fold_probability_mean", "fold_probability_sd", "communities"],
                [(*key, *row) for key, row in means.items()])

    changes = []
    for variant in dict.fromkeys(v for v, _ in means):
        if (variant, 4) not in means or (variant, 10) not in means:
            continue
        (fold_4, sd_4, m_4), (fold_10, sd_10, m_10) = means[variant, 4][-3:], means[variant, 10][-3:]
        if fold_4 > 0 or fold_10 > 0:
            changes.append((variant, fold_10 - fold_4, 1.96 * np.sqrt(sd_4**2 / m_4 + sd_10**2 / m_10)))
    write_table(out_dir, "fig5c", ["variant", "change", "half_width"], sorted(changes, key=lambda row: row[1]))


if __name__ == "__main__":
    main(*sys.argv[1:])
