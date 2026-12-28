#!/usr/bin/env python3
"""Fig. 2b,c: the plotted tables, from the boundary scans of the communities of reproduce/fig2_communities.jl.  Panel b
is for communities of 5 species, panel c for the richness classes below.

    python reproduce/fig2_tables.py SCANS_DIR [OUT_DIR]                              (OUT_DIR: source_data by default)
"""
import glob
import os
import sys
from collections import defaultdict

import numpy as np
from common import bootstrap_mean, read_scan, write_table

RICHNESS_CLASSES = ((4, 8), (9, 12), (13, 16), (17, 20))


def main(scans_dir, out_dir="source_data"):
    shares = defaultdict(list)                                         # (n, alpha) -> one dictionary per community
    for path in sorted(glob.glob(os.path.join(scans_dir, "n*.json"))):
        n = int(os.path.basename(path)[1:3])
        for alpha, by_kind in read_scan(path).items():
            shares[n, alpha].append(by_kind)
    alphas = sorted({alpha for _, alpha in shares})

    kinds = ("fold", "hopf", "transcritical", "none")
    write_table(out_dir, "fig2b", ("alpha",) + kinds,
                [(alpha, *(np.mean([s[kind] for s in shares[5, alpha]]) for kind in kinds)) for alpha in alphas])

    rng = np.random.default_rng(20261123)
    write_table(out_dir, "fig2c", ("richness", "alpha", "fold_probability", "ci_low", "ci_high", "communities"),
                [(f"{low}-{high}", alpha, *bootstrap_mean(folds, rng), len(folds))
                 for low, high in RICHNESS_CLASSES for alpha in alphas
                 if (folds := [s["fold"] for n in range(low, high + 1) for s in shares[n, alpha]])])


if __name__ == "__main__":
    main(*sys.argv[1:])
