#!/usr/bin/env python3
"""Fig. 2a: the region of coexistence of a community of three species, in the plane of the growth rates of species 1 and
2 (species 3 keeps its own), at four HOI strengths alpha.

    python reproduce/fig2a.py [OUT_DIR]                                              (OUT_DIR: source_data by default)

    dx_i/dt = x_i (r_i + (1 - alpha) sum_j A_ij x_j + alpha sum_jk B_ijk x_j x_k),        r = r0 + delta u

Writes fig2a_edges.tsv (edge of the region: the first boundary along directions all around r0), fig2a_spokes.tsv (24 of
these directions) and fig2a_curves.tsv (transcritical and fold curves outside the region).  The equilibrium is followed
along many directions at once by pseudo-arclength continuation.
"""
import json
import os
import sys

import contourpy
import numpy as np

from common import write_table

with open(os.path.join(os.path.dirname(__file__), "..", "inputs", "fig2a_community.json")) as f:
    C = json.load(f)
A, B, R0 = np.array(C["A"]), np.array(C["B"]), np.array(C["r0"])
B = 0.5 * (B + B.transpose(0, 2, 1))
N = len(R0)
ALPHAS = (0.0, 0.2, 0.6, 1.0)
WINDOW = (-6.9816, 10.6023, -6.8107, 13.3252)                          # drawn part of the plane, relative to r0: r1 from, to, r2 from, to
SPOKES = 24
TURNED = {1.0: 5.4495}                                                 # degrees by which the spokes are turned clockwise
KINDS = ("none", "transcritical", "fold", "hopf")
NONE, TRANSCRITICAL, FOLD, HOPF = range(4)


def leave_window(angles):
    """The stress at which each direction leaves the window."""
    c, s = np.cos(angles), np.sin(angles)
    with np.errstate(divide="ignore"):
        x = np.where(c > 0, WINDOW[1] / c, np.where(c < 0, WINDOW[0] / c, np.inf))
        y = np.where(s > 0, WINDOW[3] / s, np.where(s < 0, WINDOW[2] / s, np.inf))
    return np.minimum(x, y)


# --- Following the equilibrium along many directions ---

def slope(x, alpha):
    return (1 - alpha) * A + 2 * alpha * np.einsum("ijk,rk->rij", B, x)


def residual(x, delta, u, alpha):
    return R0 + delta[:, None] * u + (1 - alpha) * x @ A.T + alpha * np.einsum("ijk,rj,rk->ri", B, x, x)


def bordered(x, u, last_row, alpha):
    K = np.zeros((len(x), N + 1, N + 1))
    K[:, :N, :N], K[:, :N, N], K[:, N, :] = slope(x, alpha), u, last_row
    return K


def tangent(x, u, previous, alpha):
    t = np.linalg.solve(bordered(x, u, previous, alpha), np.eye(N + 1)[-1][None, :, None])[..., 0]
    return t / np.linalg.norm(t, axis=1, keepdims=True)


def leading_eigenvalue(x, alpha):
    values = np.linalg.eigvals(x[:, :, None] * slope(x, alpha))
    leading = values[np.arange(len(x)), values.real.argmax(axis=1)]
    return leading.real, np.abs(leading.imag)


def first_boundaries(alpha, angles, largest, step=0.004, stop_at=(TRANSCRITICAL, FOLD, HOPF), visited=None):
    """The first boundary (of the kinds in `stop_at`) along each direction up to the stress `largest`: kind and stress.
    If `visited` is a list, the directions, stresses and states of every step are added to it."""
    u = np.zeros((len(angles), N))
    u[:, 0], u[:, 1] = np.cos(angles), np.sin(angles)
    z = np.hstack([np.ones((len(u), N)), np.zeros((len(u), 1))])       # state and stress
    t = np.zeros_like(z)
    t[:, N] = 1
    t = tangent(z[:, :N], u, t, alpha)
    eigenvalue = leading_eigenvalue(z[:, :N], alpha)[0]
    kind, delta = np.full(len(u), NONE), np.array(largest, float)
    on = np.arange(len(u))
    while len(on):
        z0, t0, u0 = z[on], t[on], u[on]
        predicted = z0 + step * np.maximum(1, np.abs(z0[:, :N]).max(axis=1))[:, None] * t0
        z1 = predicted.copy()
        for _ in range(4):
            F = np.hstack([residual(z1[:, :N], z1[:, N], u0, alpha), np.sum(t0 * (z1 - predicted), axis=1)[:, None]])
            z1 -= np.linalg.solve(bordered(z1[:, :N], u0, t0, alpha), F[..., None])[..., 0]
        t1 = tangent(z1[:, :N], u0, t0, alpha)
        eigenvalue1, frequency = leading_eigenvalue(z1[:, :N], alpha)

        # where within this step (0 to 1) each kind of boundary is crossed
        crossed = np.full((4, len(on)), np.inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            crossed[NONE] = np.where(z1[:, N] >= largest[on], (largest[on] - z0[:, N]) / (z1[:, N] - z0[:, N]), np.inf)
            x0, x1 = z0[:, :N], z1[:, :N]
            crossed[TRANSCRITICAL] = np.where(x1 <= 0, x0 / (x0 - x1), np.inf).min(axis=1)
            crossed[FOLD] = np.where(t1[:, N] <= 0, t0[:, N] / (t0[:, N] - t1[:, N]), np.inf)
            crossed[HOPF] = np.where((eigenvalue1 >= 0) & (frequency > 1e-7) & (t1[:, N] > 0),
                                     eigenvalue[on] / (eigenvalue[on] - eigenvalue1), np.inf)
        for k in (TRANSCRITICAL, FOLD, HOPF):
            if k not in stop_at:
                crossed[k] = np.inf
        first = crossed.argmin(axis=0)
        where = crossed.min(axis=0)
        ends = np.isfinite(where)
        kind[on[ends]] = first[ends]
        delta[on[ends]] = np.where(first[ends] == NONE, largest[on[ends]],
                                   z0[ends, N] + where[ends] * (z1[ends, N] - z0[ends, N]))
        if visited is not None:
            visited.append((on, z1[:, N].copy(), z1[:, :N].copy()))
        z[on], t[on], eigenvalue[on] = z1, t1, eigenvalue1
        on = on[~ends]
    return kind, delta


# --- What is drawn ---

def points(angles, delta):
    return np.stack([delta * np.cos(angles), delta * np.sin(angles)], axis=1)


def edge(alpha, directions=720, rounds=10):
    """The first boundary all around r0, with more directions where neighbours differ in kind or lie far apart."""
    angles = 2 * np.pi * (np.arange(directions) + 0.5) / directions
    kind, delta = first_boundaries(alpha, angles, leave_window(angles))
    for _ in range(rounds):
        gap = np.mod(np.roll(angles, -1) - angles, 2 * np.pi)
        P = points(angles, delta)
        far = np.hypot(*(np.roll(P, -1, axis=0) - P).T) > 0.02 * (WINDOW[1] - WINDOW[0])
        split = ((kind != np.roll(kind, -1)) | far) & (gap > 2 * np.pi / directions / 4096)
        if not split.any():
            break
        new = np.mod(angles[split] + 0.5 * gap[split], 2 * np.pi)
        new_kind, new_delta = first_boundaries(alpha, new, leave_window(new))
        angles, kind, delta = (np.concatenate(p) for p in ((angles, new), (kind, new_kind), (delta, new_delta)))
        order = np.argsort(angles)
        angles, kind, delta = angles[order], kind[order], delta[order]
    return angles, kind, delta


def curves(alpha, directions=720, per_direction=140):
    """Transcritical and fold curves of the equilibrium followed from r0 past extinctions and losses of stability, up to
    the first fold along each direction: [(kind, points)]."""
    angles = 2 * np.pi * (np.arange(directions) + 0.5) / directions
    visited = []
    kind, end = first_boundaries(alpha, angles, leave_window(angles), step=0.01, stop_at=(FOLD,), visited=visited)
    path = [[(0.0, np.ones(N))] for _ in angles]
    for on, deltas, states in visited:
        for q, d, x in zip(on, deltas, states):
            if path[q][-1][0] < d <= end[q] + 1e-12:
                path[q].append((d, x))
    fraction = np.linspace(0, 1, per_direction)
    x = np.array([[np.interp(fraction * end[q], [d for d, _ in path[q]], [v[s] for _, v in path[q]]) for s in range(N)]
                  for q in range(directions)])                         # direction, species, position along the direction

    def closed(a):
        return np.concatenate([a, a[:1]])

    plane = closed(fraction[None, :, None] * points(angles, end)[:, None, :])
    lines = []
    for s in range(N):
        contours = contourpy.contour_generator(plane[..., 0], plane[..., 1], closed(x[:, s, :]))
        lines += [("transcritical", line) for line in contours.lines(0.0) if len(line) > 1]
    if alpha > 0:
        P = closed(np.where((kind == FOLD)[:, None], points(angles, end), np.nan))
        breaks = ~(np.hypot(*np.diff(P, axis=0).T) <= 0.06 * (WINDOW[1] - WINDOW[0]))
        pieces = np.split(P, np.flatnonzero(breaks) + 1)
        lines += [("fold", piece) for piece in pieces if len(piece) > 1]
    return lines


def outside(line, region):
    """The pieces of a curve outside the region (each with one more point at either end, to meet its edge)."""
    angles, _, delta = region
    edge_at = np.interp(np.mod(np.arctan2(line[:, 1], line[:, 0]), 2 * np.pi), angles, delta, period=2 * np.pi)
    out = np.hypot(*line.T) > edge_at * (1 + 1e-9)
    keep = out | np.append(out[1:], False) | np.append(False, out[:-1])
    pieces = np.split(np.arange(len(line)), np.flatnonzero(np.diff(keep.astype(int))) + 1)
    return [line[piece] for piece in pieces if keep[piece[0]] and len(piece) > 1]


def spokes(alpha):
    angles = 2 * np.pi * (np.arange(SPOKES) + 0.5) / SPOKES - np.deg2rad(TURNED.get(alpha, 0.0))
    return angles, *first_boundaries(alpha, angles, leave_window(angles))


def main(out_dir="source_data"):
    tables = {"edges": [], "spokes": [], "curves": []}
    for alpha in ALPHAS:
        region = edge(alpha)
        for name, found in (("edges", region), ("spokes", spokes(alpha))):
            tables[name] += [(alpha, KINDS[k], d, *(R0[:2] + p)) for a, k, d in zip(*found)
                             for p in points(np.array([a]), np.array([d]))]
        pieces = [(kind, piece) for kind, line in curves(alpha) for piece in outside(line, region)]
        tables["curves"] += [(alpha, kind, str(i), *(R0[:2] + p)) for i, (kind, piece) in enumerate(pieces) for p in piece]
    for name in ("edges", "spokes"):
        write_table(out_dir, f"fig2a_{name}", ["alpha", "kind", "stress", "r1", "r2"], tables[name])
    write_table(out_dir, "fig2a_curves", ["alpha", "kind", "line", "r1", "r2"], tables["curves"])


if __name__ == "__main__":
    main(*sys.argv[1:])
