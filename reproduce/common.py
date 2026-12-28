"""Used by the scripts that make the plotted tables."""
import json
import os

import numpy as np

FOLLOWED = {"negative": "transcritical", "fold": "fold", "unstable": "hopf", "success": "none"}


def write_table(out_dir, name, columns, rows):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name + ".tsv"), "w") as f:
        f.write("\t".join(columns) + "\n")
        for row in rows:
            f.write("\t".join(v if isinstance(v, str) else f"{v:.8g}" for v in row) + "\n")


def read_scan(path):
    """The output of pipeline/boundary_scan.jl for one community: {alpha: share of its directions per kind of boundary}.
    A direction that could not be followed stops the script: there should be none."""
    with open(path) as f:
        scans = json.load(f)["scans"]
    shares = {}
    for scan in scans:
        kinds = [FOLLOWED[d["flag"]] for d in scan["directions"]]
        shares[scan["alpha"]] = {kind: kinds.count(kind) / len(kinds) for kind in FOLLOWED.values()}
    return shares


def bootstrap_mean(values, rng, resamples=2000):
    """The mean of the values and its 95 % bootstrap interval."""
    values = np.asarray(values, float)
    means = values[rng.integers(0, len(values), size=(resamples, len(values)))].mean(axis=1)
    return values.mean(), *np.percentile(means, [2.5, 97.5])
