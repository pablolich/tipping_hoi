#!/usr/bin/env python3
"""Fig. 1: a community of two species with HOIs, pushed from the growth rates r0 along four directions.

    python reproduce/fig1.py [OUT_DIR]                                               (OUT_DIR: source_data by default)

    dx_i/dt = x_i (r_i + (1 - alpha) sum_j A_ij x_j + alpha sum_jk B_ijk x_j x_k),        r = r0 + delta u

Writes fig1abcd.tsv (equilibria against stress), fig1b_cycle.tsv (range of the oscillations), fig1_thresholds.tsv (the
first computed point past each boundary; the points are 0.002 apart) and fig1e_edges.tsv (edges of the region of stable
coexistence).  The boundaries found numerically (dots in e) come from reproduce/fig1e_points.jl.  Also
si_eigenvalues.tsv, for the Supplementary figure on the three ways coexistence is lost: the eigenvalues of the community
matrix J = diag(x) J_F and of its two factors along the stable equilibrium.
"""
import json
import os
import sys

import contourpy
import numpy as np
from scipy.integrate import solve_ivp
from scipy.ndimage import label
from scipy.optimize import brentq

from common import write_table

with open(os.path.join(os.path.dirname(__file__), "..", "inputs", "fig1_community.json")) as f:
    C = json.load(f)
ALPHA, A, B, X0, R0 = C["alpha"], np.array(C["A"]), np.array(C["B"]), np.array(C["x0"]), np.array(C["r0"])
PANELS = {"a": 296.0, "b": 98.0, "c": 142.0, "d": 124.0}               # angle of u in the plane (r1, r2), in degrees
LARGEST_DRAWN = 2.5


def interactions(x):
    """(1 - alpha) A x + alpha B x x"""
    return (1 - ALPHA) * A @ x + ALPHA * B @ x @ x


def slope(x):
    """The derivative of interactions(x)."""
    return (1 - ALPHA) * A + ALPHA * (B + B.transpose(0, 2, 1)) @ x


def trace(x):
    return np.trace(np.diag(x) @ slope(x))                             # of the community matrix diag(x) slope(x)


def direction(degrees):
    return np.array([np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))])


# --- Equilibria along a direction ---

def branch(u, step=2e-3, length=8.0, largest=8.0):
    """The equilibrium from x0 at delta = 0 on, by pseudo-arclength continuation, which also follows it back past a
    fold: the arrays delta and x."""
    def derivative(z):
        return np.column_stack([slope(z[:2]), u])

    z = np.append(X0, 0.0)
    tangent = np.linalg.svd(derivative(z))[2][-1]
    tangent *= np.sign(tangent[2])
    points = [z]
    for _ in range(int(length / step)):
        z_new = z + step * tangent
        for _ in range(20):
            residual = np.append(R0 + z_new[2] * u + interactions(z_new[:2]), tangent @ (z_new - z) - step)
            correction = np.linalg.solve(np.vstack([derivative(z_new), tangent]), -residual)
            z_new = z_new + correction
            if np.abs(correction).max() < 1e-13:
                break
        new_tangent = np.linalg.svd(derivative(z_new))[2][-1]
        tangent, z = new_tangent * np.sign(new_tangent @ tangent), z_new
        points.append(z)
        if np.abs(z[:2]).max() > largest:
            break
    points = np.array(points)
    return points[:, 2], points[:, :2]


def first_boundary(delta, x):
    """Index and kind of the first boundary along a branch."""
    for k in range(1, len(delta)):
        if x[k].min() <= 0:
            return k, "transcritical"
        if delta[k] < delta[k - 1]:
            return k - 1, "fold"
        if trace(x[k]) >= 0 and np.linalg.det(slope(x[k])) > 0:
            return k, "hopf"
    return None, "none"


def species_2_alone(delta, u):
    """Equilibrium abundance of species 2 without species 1, and the growth rate of species 1 when rare."""
    r = R0 + delta * u
    roots = np.roots([ALPHA * B[1, 1, 1], (1 - ALPHA) * A[1, 1], r[1]])
    x = np.array([0.0, roots[np.isreal(roots) & (roots.real > 0)].real.item()])
    return x[1], r[0] + interactions(x)[0]


def oscillations(u, delta_hopf, x_hopf):
    """The range of the abundances on the cycle, for stresses from the Hopf bifurcation on."""
    rows, x = [(delta_hopf, x_hopf, x_hopf)], x_hopf * 1.002
    for delta in delta_hopf + 0.5 * np.linspace(0.15, 1, 26) ** 2:
        run = solve_ivp(lambda _, y: y * (R0 + delta * u + interactions(y)), (0, 4000), x, method="LSODA", rtol=1e-9,
                        atol=1e-12, dense_output=True)
        cycle = run.sol(np.linspace(3000, 4000, 30_000))
        rows.append((delta, cycle.min(axis=1), cycle.max(axis=1)))
        x = cycle[:, -1]
    return rows


# --- The region of stable coexistence in the plane of the growth rates ---

def region_edges(size=4.5, points=420):
    """The equilibria connected to x0 that are stable, found on a grid of abundances, and the edge of this region, split
    by what happens there and mapped to the growth rates."""
    grid = np.linspace(0, size, points)
    h = grid[1]
    x = np.stack(np.meshgrid(grid, grid), axis=-1)
    det = np.array([[np.linalg.det(slope(v)) for v in row] for row in x])
    tr = np.array([[trace(v) for v in row] for row in x])
    regions, _ = label((det > 0) & (tr < 0))
    connected = regions == regions[int(round(X0[1] / h)), int(round(X0[0] / h))]
    det_scale, trace_scale = np.median(np.abs(det[connected])), np.median(np.abs(tr[connected]))

    def kind(v):
        if v.min() < 1.5 * h:
            return "transcritical_1" if v[0] < 1.5 * h else "transcritical_2"
        if v.max() > size - 1.5 * h:
            return "edge of the grid"
        return "fold" if abs(np.linalg.det(slope(v))) / det_scale < abs(trace(v)) / trace_scale else "hopf"

    def onto_hopf(v, eps=1e-7):                                        # from the grid to trace = 0
        for _ in range(4):
            gradient = np.array([(trace(v + eps * e) - trace(v)) / eps for e in np.eye(2)])
            v = v - trace(v) * gradient / (gradient @ gradient)
        return v

    padded = np.pad(connected.astype(float), 1)
    axis = np.concatenate([[-h], grid, [size + h]])
    edges = []
    for line in contourpy.contour_generator(axis, axis, padded).lines(0.5):
        line = np.clip(line, 0, size)
        kinds = [kind(v) for v in line]
        rates = [-interactions(onto_hopf(v) if k == "hopf" else v) for v, k in zip(line, kinds)]
        start = 0
        for m in range(1, len(line) + 1):
            if m == len(line) or kinds[m] != kinds[start]:
                if kinds[start] != "edge of the grid" and m - start > 2:
                    edges.append((kinds[start], rates[max(start - 1, 0):m + 1]))
                start = m
    return edges


# --- Tables ---

def main(out_dir="source_data"):
    curves, thresholds, cycle, eigenvalues = [], [], [], []
    for panel, degrees in PANELS.items():
        u = direction(degrees)
        delta, x = branch(u)
        i, kind = first_boundary(delta, x)
        last = i if i is not None else np.searchsorted(delta, LARGEST_DRAWN)
        curves += [(panel, "stable", d, *v) for d, v in zip(delta[:last + 1], x[:last + 1])]
        curves += [(panel, "unstable", d, *v) for d, v in zip(delta[last:], x[last:]) if 0 <= d <= LARGEST_DRAWN]
        if i is None:
            continue
        thresholds.append((panel, kind, delta[i], *x[i]))
        for d, v in zip(delta[:i + 1], x[:i + 1]):
            for name, matrix in (("diag(x)", np.diag(v)), ("J_F", slope(v)), ("J", np.diag(v) @ slope(v))):
                values = sorted(np.linalg.eigvals(matrix), key=lambda z: (z.real, z.imag))
                eigenvalues.append((panel, name, d, *[part for z in values for part in (z.real, z.imag)]))
        if kind == "hopf":
            cycle = [(d, *low, *high) for d, low, high in oscillations(u, delta[i], x[i])]
            continue
        # Species 1 is lost at the transcritical bifurcation and after the fold; from there on, species 2 is alone.
        after = np.linspace(delta[i], LARGEST_DRAWN, 60)
        if kind == "fold":
            returns = brentq(lambda d: species_2_alone(d, u)[1], 0.0, delta[i])     # species 1 can grow again below this
            thresholds.append((panel, "return", returns, 0.0, species_2_alone(returns, u)[0]))
            after = np.linspace(returns, LARGEST_DRAWN, 60)
        else:
            after = after[after <= delta[i] + 0.4]
        curves += [(panel, "after", d, 0.0, species_2_alone(d, u)[0]) for d in after]

    write_table(out_dir, "fig1abcd", ["panel", "state", "stress", "x1", "x2"], curves)
    write_table(out_dir, "fig1b_cycle", ["stress", "x1_min", "x2_min", "x1_max", "x2_max"], cycle)
    write_table(out_dir, "fig1_thresholds", ["panel", "kind", "stress", "x1", "x2"], thresholds)
    write_table(out_dir, "fig1e_edges", ["kind", "line", "r1", "r2"],
                [(kind, str(n), *r) for n, (kind, rates) in enumerate(region_edges()) for r in rates])
    write_table(out_dir, "si_eigenvalues", ["panel", "matrix", "stress", "real_1", "imaginary_1", "real_2", "imaginary_2"],
                eigenvalues)


if __name__ == "__main__":
    main(*sys.argv[1:])
