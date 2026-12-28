#!/usr/bin/env python3
"""Supplementary figures on other equilibria: share of communities with several attractors, without stress and just past
the fold.

    python reproduce/si_attractors_tables.py COUNTS_HOI_DIR COUNTS_SATURATING_DIR [OUT_DIR]     (source_data by default)

The two folders hold the output of reproduce/si_attractors.jl for the communities of Fig. 2 and of the saturating model.
Tables si_attractors_hoi (against alpha) and si_attractors_saturating (against sigma, mu and rho): among the communities,
without stress, or among those with a fold, just past the first ten folds, the share with two or more attractors and the
share with an attractor, other than the unstressed equilibrium, in which every species is present.
"""
import csv
import glob
import os
import re
import sys
from collections import defaultdict

from common import write_table

COLUMNS = ["stress", "communities", "two_or_more_attractors", "with_every_species", "counts", "counts_incomplete"]


def read(folder, setting):
    """{setting of a community or of its value of alpha: [the counts of one community]}"""
    counts = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(folder, "*.tsv"))):
        by_setting = defaultdict(list)
        with open(path) as f:
            for row in csv.DictReader(f, delimiter="\t"):
                by_setting[setting(os.path.basename(path), row)].append(
                    [int(row[c]) for c in ("direction", "attractors", "with_every_species", "incomplete_sets")])
        for key, rows in by_setting.items():
            counts[key].append(rows)
    return counts


def shares(communities):
    """The two rows of the table for the communities of one setting."""
    rows = []
    for stress, others in (("none", 1), ("past the fold", 0)):       # without stress, one of them is the equilibrium itself
        cases = [[c for c in rows if (c[0] == 0) == (stress == "none")] for rows in communities]
        cases = [c for c in cases if c]
        if not cases:
            continue
        several = sum(any(attractors >= 2 for _, attractors, _, _ in c) for c in cases)
        complete = sum(any(every > others for _, _, every, _ in c) for c in cases)
        rows.append((stress, len(cases), several / len(cases), complete / len(cases), sum(map(len, cases)),
                     sum(missing > 0 for c in cases for *_, missing in c)))
    return rows


def statistics(name, _):
    return tuple(float(v) for v in re.match(r"s(.+)_m(.+)_r(.+)_n\d+_\d+\.tsv", name).groups())


def main(hoi_dir, saturating_dir, out_dir="source_data"):
    hoi = read(hoi_dir, lambda _, row: float(row["alpha"]))
    write_table(out_dir, "si_attractors_hoi", ["alpha", *COLUMNS],
                [(alpha, *row) for alpha in sorted(hoi) for row in shares(hoi[alpha])])
    saturating = read(saturating_dir, statistics)
    write_table(out_dir, "si_attractors_saturating", ["sigma", "mu", "rho", *COLUMNS],
                [(*key, *row) for key in sorted(saturating) for row in shares(saturating[key])])


if __name__ == "__main__":
    main(*sys.argv[1:])
