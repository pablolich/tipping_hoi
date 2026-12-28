#!/usr/bin/env python3
"""Supplementary appendix on the scaling of the spectral threshold: delta_A, the largest eigenvalue of the symmetric part
of the random matrix A0 with which the random communities are built (models/hoi.jl), against the number of species.

    python reproduce/si_threshold.py [OUT_DIR]                                       (OUT_DIR: source_data by default)

Tables: si_threshold (80 draws per number of species, with the bound sqrt(2) + sqrt(2 ln n)) and si_threshold_exceeded
(share of 20,000 other draws above the bound).
"""
import sys

import numpy as np

from common import write_table

RICHNESS = (4, 8, 16, 32)


def delta_A(rng, n):
    A0 = rng.normal(0, 1 / np.sqrt(n), size=(n, n))
    np.fill_diagonal(A0, 0)
    np.fill_diagonal(A0, -A0.sum(axis=1))
    return np.linalg.eigvalsh((A0 + A0.T) / 2).max()


def bound(n):
    return np.sqrt(2) + np.sqrt(2 * np.log(n))


def main(out_dir="source_data"):
    rng, rows = np.random.default_rng(2026), []
    for n in RICHNESS:
        for _ in range(80):
            rows.append((n, delta_A(rng, n), bound(n)))
            rng.normal(size=(n, n, n))                                # moves the random numbers to the next matrix of the paper
    write_table(out_dir, "si_threshold", ["richness", "delta_A", "bound"], rows)

    rng = np.random.default_rng(7)
    write_table(out_dir, "si_threshold_exceeded", ["richness", "share_above_bound"],
                [(n, np.mean([delta_A(rng, n) > bound(n) for _ in range(20_000)])) for n in RICHNESS])


if __name__ == "__main__":
    main(*sys.argv[1:])
