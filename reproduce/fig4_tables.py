#!/usr/bin/env python3
"""Fig. 4: the plotted tables, from the output of reproduce/fig4_community.jl for all communities.

    python reproduce/fig4_tables.py FOLDS_DIR [OUT_DIR]                               (OUT_DIR: source_data by default)

A worst perturbation is, for k = 1 ... 20, the one with the smallest stress that removes at least k species of its
community (the same one can be the worst for several k).  Typical perturbations are compared with it if they fold at a
stress within a factor 1.25.  Only the communities with at least 10 typical perturbations for every worst one are kept.
Stresses are per species, delta / sqrt(20).
"""
import csv
import glob
import os
import sys
from collections import defaultdict

import numpy as np

from common import write_table

N = 20
COMPARED = 10
COLLAPSE = 10                                                          # species lost in a collapse, at least
STRESS = np.logspace(-2, 2, 400)
STRESS_BINS = np.logspace(-1, 2, 31)
MEAN_CHANGE_BINS = np.round(np.arange(-13, 14) * 0.2, 6)               # on the scale of symlog()
LOSS_BINS = ((1, 1), (2, 2), (3, 3), (4, 5), (6, 9), (10, 14), (15, 19), (20, 20))
FEWEST = 5                                                             # communities, or folds, behind a drawn median
RESAMPLES, SEED = 4000, 20261202


def symlog(x):
    return np.where(np.abs(x) <= 1, x, np.sign(x) * (1 + np.log10(np.maximum(np.abs(x), 1e-300))))


def inverse_symlog(t):
    return np.where(np.abs(t) <= 1, t, np.sign(t) * 10 ** (np.abs(t) - 1))


def read_community(path):
    """The folds of a community whose state after the fold is known."""
    folds = []
    with open(path) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["lost"] != "":
                folds.append(dict(
                    source=row["source"], stress=float(row["delta"]) / np.sqrt(N), lost=int(row["lost"]),
                    evenness=float(row["evenness"]), mean_change=float(row["mean_change"]),
                    worst_for=[int(k) for k in row["worst_for"].split(",") if k],
                    compared_with=[int(k) for k in row["compared_with"].split(",") if k],
                    outcome=row["outcome"], hysteresis=float(row["hysteresis"] or "nan")))
    return folds


def worst_of(folds):
    """{k: the worst perturbation for k}"""
    return dict(sorted((k, f) for f in folds for k in f["worst_for"]))


def is_kept(folds):
    n_compared = defaultdict(int)
    for f in folds:
        for k in f["compared_with"]:
            n_compared[k] += 1
    worst = worst_of(folds)
    return bool(worst) and all(n_compared[k] >= COMPARED for k in worst)


def histogram_of_losses(losses):
    """Shares of the losses of 1 ... N species; at a few folds no species is lost, so they can add up to less than 1."""
    return np.bincount(losses, minlength=N + 1)[1:] / len(losses)


def survivors(folds):
    """Species left at each value of STRESS: 20 minus the most species lost in a fold at that stress or below it."""
    folds = sorted(folds, key=lambda f: f["stress"])
    most = np.maximum.accumulate([0] + [f["lost"] for f in folds])
    return N - most[np.searchsorted([f["stress"] for f in folds], STRESS, side="right")]


def panel_a(kept):
    largest = histogram_of_losses([max(f["lost"] for f in worst_of(c).values()) for c in kept])
    typical = histogram_of_losses([f["lost"] for c in kept for f in c if f["source"] == "scan"])
    return [(k + 1, largest[k], typical[k]) for k in range(N)]


def panel_b(kept):
    worst = np.array([survivors(list(worst_of(c).values())) for c in kept])
    typical = np.array([survivors([f for f in c if f["compared_with"]]) for c in kept])
    low, median, high = np.percentile(worst, [25, 50, 75], axis=0)
    return list(zip(STRESS, median, low, high, np.median(typical, axis=0)))


def panel_b_marginals(kept):
    """Shares of the worst entries (community, k) per bin of stress, and of the typical perturbations compared with them,
    where each entry weighs the same; and the part of the worst entries that are collapses."""
    entries = [(c, k, f) for c in kept for k, f in worst_of(c).items()]
    worst, _ = np.histogram([f["stress"] for _, _, f in entries], STRESS_BINS)
    collapses, _ = np.histogram([f["stress"] for _, _, f in entries if f["lost"] >= COLLAPSE], STRESS_BINS)
    typical = np.zeros(len(STRESS_BINS) - 1)
    for c, k, _ in entries:
        stresses = [f["stress"] for f in c if k in f["compared_with"]]
        typical += np.histogram(stresses, STRESS_BINS)[0] / len(stresses)
    return list(zip(STRESS_BINS[:-1], STRESS_BINS[1:], worst / len(entries), typical / len(entries),
                    collapses / len(entries)))


def distinct_worst(community):
    return [f for f in community if f["worst_for"]]


def panel_c(kept):
    rows = []
    for lost in range(1, N + 1):
        evenness = [np.median(values) for c in kept
                    if (values := [f["evenness"] for f in distinct_worst(c) if f["lost"] == lost])]
        if len(evenness) >= FEWEST:
            evenness = np.array(evenness)
            draws = np.random.default_rng(SEED + lost).integers(0, len(evenness), (RESAMPLES, len(evenness)))
            low, high = np.percentile(np.median(evenness[draws], axis=1), [2.5, 97.5])
            rows.append((lost, np.median(evenness), low, high, len(evenness)))
    return rows


def panel_c_inset(kept):
    shares = []
    for c in kept:
        t = symlog(np.array([f["mean_change"] for f in distinct_worst(c)]))
        counts, _ = np.histogram(np.clip(t, MEAN_CHANGE_BINS[0] + 1e-9, MEAN_CHANGE_BINS[-1] - 1e-9), MEAN_CHANGE_BINS)
        shares.append(counts / counts.sum())
    edges = inverse_symlog(MEAN_CHANGE_BINS)
    return list(zip(edges[:-1], edges[1:], np.mean(shares, axis=0)))


def returned_folds(kept):
    return [f for c in kept for f in distinct_worst(c) if f["outcome"] in ("returned", "not_returned")]


def panel_d_points(kept):
    return [(f["lost"], f["hysteresis"], f["outcome"]) for f in returned_folds(kept)]


def panel_d_medians(kept):
    rows = []
    for low, high in LOSS_BINS:
        folds = [f for f in returned_folds(kept) if low <= f["lost"] <= high]
        if len(folds) >= FEWEST:
            rows.append((np.mean([f["lost"] for f in folds]), np.median([f["hysteresis"] for f in folds]), len(folds)))
    return rows


TABLES = {
    "fig4a": (("extinctions", "worst_share_of_communities", "typical_share_of_folds"), panel_a),
    "fig4b": (("stress_per_species", "worst_median", "worst_q25", "worst_q75", "typical_median"), panel_b),
    "fig4b_marginals": (("stress_from", "stress_to", "worst_share", "typical_share", "worst_collapse_share"), panel_b_marginals),
    "fig4c": (("extinctions", "evenness_median", "ci_low", "ci_high", "communities"), panel_c),
    "fig4c_inset": (("mean_change_from", "mean_change_to", "share"), panel_c_inset),
    "fig4d_points": (("extinctions", "hysteresis", "outcome"), panel_d_points),
    "fig4d_medians": (("mean_extinctions", "hysteresis_median", "folds"), panel_d_medians),
}


def main(folds_dir, out_dir="source_data"):
    kept = {}
    for mu in (-6, 6):
        communities = [read_community(p) for p in sorted(glob.glob(os.path.join(folds_dir, f"mu{mu}_*.tsv")))]
        kept[mu] = [c for c in communities if is_kept(c)]
        print(f"mu = {mu}: {len(communities)} communities, {len(kept[mu])} kept")
    for name, (columns, table) in TABLES.items():
        write_table(out_dir, name, ["mu", *columns], [(str(mu), *row) for mu, comms in kept.items() for row in table(comms)])


if __name__ == "__main__":
    main(*sys.argv[1:])
