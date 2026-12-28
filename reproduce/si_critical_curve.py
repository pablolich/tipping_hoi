#!/usr/bin/env python3
"""Supplementary Sec. 2: where one direction d of the abundances, x = 1 + eta d, crosses the critical curve at every HOI
strength alpha, in two random communities of four species.

    python reproduce/si_critical_curve.py [OUT_DIR]                                  (OUT_DIR: source_data by default)

Table si_critical_curve: per community (a, one branch; b, several branches) and alpha, every eta at which the largest
real part of the eigenvalues of the community matrix changes sign, in increasing order (the first is eta_stab), and
eta_feas, at which the first abundance reaches zero.
"""
import sys

import numpy as np

from common import write_table

N = 4


def draw_community(rng):
    """A and B with x = 1 as the equilibrium at r = 1: the entries of A[i] and those of B[i] sum to -1."""
    A = rng.normal(0, 0.6, (N, N))
    np.fill_diagonal(A, 0)
    np.fill_diagonal(A, -1 - A.sum(axis=1))
    B = rng.normal(0, 0.6, (N, N, N))
    B = (B + B.transpose(0, 2, 1)) / 2
    for i in range(N):
        B[i] -= (1 + B[i].sum()) / N * np.eye(N)
    return A, B


def largest_real_part(A, B, x, alpha):
    J = (1 - alpha) * A + 2 * alpha * B @ x
    return np.linalg.eigvals(x[:, None] * J).real.max()


def scan(A, B, d, n_alpha, n_eta):
    """The largest real part over a grid of eta (rows) and alpha (columns)."""
    alphas = np.linspace(0.01, 1, n_alpha)
    etas = np.linspace(0, 1 / -d.min(), n_eta + 1)[:-1]
    return alphas, etas, np.array([[largest_real_part(A, B, 1 + eta * d, a) for a in alphas] for eta in etas])


def crossings(etas, column):
    """Where the largest real part, linear between the points of the grid, changes sign."""
    k = np.flatnonzero(np.diff(np.sign(column)) != 0)
    return etas[k] + (etas[k + 1] - etas[k]) * column[k] / (column[k] - column[k + 1])


def examples(seed=3):
    """The first community drawn with one branch, for part of the values of alpha, and the first with several."""
    rng, one, several = np.random.default_rng(seed), None, None
    while one is None or several is None:
        A, B = draw_community(rng)
        at_rest = np.ones(N)
        if any(largest_real_part(A, B, at_rest, a) >= 0 for a in np.linspace(0, 1, 41)):
            continue
        d = rng.normal(size=N)
        d /= np.linalg.norm(d)
        if d.min() >= 0:
            continue
        _, etas, values = scan(A, B, d, 60, 80)
        found = [crossings(etas, column) for column in values.T]
        number = np.array([len(c) for c in found])
        first = np.array([c[0] if len(c) else np.nan for c in found])
        jumps = np.nanmax(np.diff(first), initial=0) > 3 * etas[1]
        if one is None and number.max() == 1 and not jumps and 0.3 < np.mean(number > 0) < 1:
            one = A, B, d
        if several is None and number.max() >= 3 and np.sum(number > 0) > 10:
            several = A, B, d
    return one, several


def main(out_dir="source_data"):
    rows = []
    for panel, (A, B, d) in zip("ab", examples()):
        alphas, etas, values = scan(A, B, d, 120, 160)
        for alpha, column in zip(alphas, values.T):
            rows += [(panel, alpha, k, eta, 1 / -d.min()) for k, eta in enumerate(crossings(etas, column), 1)]
    write_table(out_dir, "si_critical_curve", ["panel", "alpha", "crossing", "eta", "eta_feas"], rows)


if __name__ == "__main__":
    main(*sys.argv[1:])
