#!/usr/bin/env python3
"""Search for the worst perturbations of a community of the saturating model (Supplementary Sec. 3.5.1): a multilevel
splitting search over stress directions, towards folds that remove more and more species.

    python pipeline/worst_perturbations.py COMMUNITY.json REPEAT OUT.json         with REPEAT = 0 ... 4

 S1  Start.   Directions are drawn uniformly on the unit sphere until N of them have a fold as their first crossing.
 S2  Moves.   Each of the N perturbations is moved M times: u' = (u + s z) / |u + s z| with z standard normal, accepted
              if the first crossing along u' is again a fold.
 S3  Levels.  For k = 1, 2, ...: the perturbations whose fold removes at least k species are kept, copied until there
              are N again, and moved M times as in S2, now accepting only folds that remove at least k species.

OUT.json holds the N perturbations at the end of S2 (level 0) and of every level.  They are followed again, and the
state after every fold is found with the full procedure, by reproduce/fig4_community.jl: in here the state after the
fold comes from a quicker version, whose integrations are cut after LONGEST_SECONDS of computer time.  Because of that
cut, two runs of the same search can differ in a few perturbations.

The search has its own settings, below: only the directions it finds are used, and these are followed again with the
settings of settings.toml.
"""
import json
import os
import signal
import sys
import zlib

import numpy as np
from scipy.integrate import solve_ivp

N, M = 100, 10
MOST_DRAWS = 20_000                      # S1 ends after this many directions, even with fewer than N folds
FIRST_STEP, STEP_RANGE = 0.1, (1e-3, 0.3)      # the step size s: lowered when few moves are accepted, raised when many
ACCEPTANCE = (0.2, 0.45)

LARGEST_STRESS = 3000.0
RELEASES = (1e-5, 1e-3)                  # how far past the fold the community is released (relative)
LONGEST, LONGEST_SECONDS = 2e4, 5.0
ABSENT, ABSENT_MOVING = 1e-7, 1e-6       # abundance below which a species is lost, at rest and if the state still moves


# --- The saturating model with growth rates r: dx_i/dt = x_i (r_i - x_i + sum_j A_ij x_j / (1 + h x_j)) ---

def rates_of_change(A, h, r):
    def f(_, x):
        x = np.maximum(x, 0.0)
        return x * (r - x + A @ (x / (1 + h * x)))
    return f


def newton(A, h, r, x):
    """The equilibrium with every species present, by Newton's method from x: (found, equilibrium)."""
    identity = np.eye(len(x))
    for _ in range(40):
        F = r - x + A @ (x / (1 + h * x))
        J = -identity + A / (1 + h * x)[None, :] ** 2
        try:
            step = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            return False, x
        x = x + step
        if not np.all(np.isfinite(x)) or np.any(x < -1e3):
            return False, x
        if np.max(np.abs(step)) < 1e-11 * (1 + np.max(np.abs(x))):
            return True, x
    return False, x


def leading_eigenvalue(A, h, x):
    values = np.linalg.eigvals(x[:, None] * (-np.eye(len(x)) + A / (1 + h * x)[None, :] ** 2))
    return values[np.argmax(values.real)]


def first_crossing(A, h, x0, u):
    """Raise the stress along the mortality direction u, correcting the equilibrium with Newton's method after each step,
    to the first crossing.  Returns its kind ("fold", "extinction", "hopf" or "none"), the stress and the state."""
    x, delta = x0.copy(), 0.0
    first = 0.02 * x0.mean() * np.sqrt(len(x0))
    step = first
    if not np.any(u > 0):
        return "none", None, None
    while delta <= LARGEST_STRESS:
        found, x_new = newton(A, h, 1 - (delta + step) * u, x)
        far = not found or np.max(np.abs(x_new - x)) > 0.05 * max(1.0, np.max(np.abs(x)))
        if not far and x_new.min() <= 0:                    # a species reaches zero within this step
            i = np.argmin(x_new / np.maximum(x, 1e-300))
            t = x[i] / (x[i] - x_new[i])
            if step * t < 1e-9 * (1 + delta) or x[i] < 1e-9 * max(1.0, x.max()):
                return "extinction", delta, x
            step = max(step * t * 0.999, 1e-12 * (1 + delta)) if t > 1e-6 else step / 2
            continue
        if not far:
            leading = leading_eigenvalue(A, h, x_new)
            if leading.real < 0:
                x, delta = x_new, delta + step
                step = min(step * 1.5, max(first, 0.02 * delta))
                continue
            if abs(leading.imag) > 1e-8 and step < 1e-7 * (1 + delta):
                return "hopf", delta, x
        step /= 2
        if step < 1e-10 * (1 + delta):                      # there is no stable equilibrium next to x
            leading = leading_eigenvalue(A, h, x)
            if abs(leading.imag) > 1e-6 * max(abs(leading.real), 1e-12) and abs(leading.imag) > 1e-8:
                return "hopf", delta, x
            return "fold", delta, x
    return "none", None, None


# --- The state after a fold, quick version ---

class OutOfTime(Exception):
    pass


def _out_of_time(*_):
    raise OutOfTime()


def timed(integrate, *args, **options):
    """integrate(...), or None if it takes longer than LONGEST_SECONDS."""
    signal.signal(signal.SIGALRM, _out_of_time)
    signal.setitimer(signal.ITIMER_REAL, LONGEST_SECONDS)
    try:
        return integrate(*args, **options)
    except OutOfTime:
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def settle(f, x):
    """Integrate until the state is at rest: (at rest, state)."""
    x, t, chunk = np.maximum(x, 0.0), 0.0, 10.0
    while t < LONGEST:
        chunk = min(chunk, LONGEST - t)
        x = np.maximum(solve_ivp(f, (0, chunk), x, method="LSODA", rtol=1e-9, atol=1e-12, t_eval=[chunk]).y[:, -1], 0.0)
        t += chunk
        chunk *= 4
        if np.max(np.abs(f(0, x))) < 1e-11:
            break
    return np.max(np.abs(f(0, x))) < 1e-8, x


def species_lost(A, h, u, delta, x_fold):
    """Species lost after a fold.  A state that does not come to rest is followed for 300 more time units, and the
    species that stay below ABSENT_MOVING during the last quarter are lost.  None: the integration failed."""
    for release in RELEASES:
        f = rates_of_change(A, h, 1 - (delta * (1 + release) + 1e-9) * u)
        result = timed(settle, f, x_fold)
        at_rest, x = result if result is not None else (False, x_fold)
        if at_rest and np.max(np.abs(x - x_fold)) > 1e-6 * max(1.0, x_fold.max()):
            return int(np.sum(x <= ABSENT))
    run = timed(solve_ivp, f, (0, 300.0), np.maximum(x, 0.0), method="LSODA", rtol=1e-8, atol=1e-12,
                t_eval=np.linspace(225.0, 300.0, 300))
    if run is None or not run.success or not run.y.shape[1]:
        return None
    return int(np.sum(np.maximum(run.y, 0.0).max(axis=1) < ABSENT_MOVING))


# --- The search ---

def unit(z):
    return z / np.linalg.norm(z)


class Search:
    def __init__(self, community):
        p = community["parameters"]
        self.A, self.h = np.array(p["A"], float), float(p["h"])
        self.x0 = newton(self.A, self.h, 1.0, np.array(community["x_star"], float))[1]
        self.n = len(self.x0)
        self.step = FIRST_STEP

    def perturbation(self, u):
        """(u, species lost) if the first crossing along u is a fold, otherwise None."""
        kind, delta, x = first_crossing(self.A, self.h, self.x0, u)
        return (u, species_lost(self.A, self.h, u, delta, x)) if kind == "fold" else None

    def start(self, rng):                                                                             # S1
        found = []
        for _ in range(MOST_DRAWS):
            perturbation = self.perturbation(unit(rng.standard_normal(self.n)))
            if perturbation is not None:
                found.append(perturbation)
                if len(found) == N:
                    break
        return [p for p in found if p[1] is not None]

    def refill(self, kept, rng):
        copies, rest = divmod(N, len(kept))
        extra = rng.choice(len(kept), size=rest, replace=False)
        return kept * copies + [kept[i] for i in extra]

    def move(self, population, k, rng):                                                               # S2
        for _ in range(M):
            accepted = 0
            for i, (u, _) in enumerate(population):
                moved = self.perturbation(unit(u + self.step * rng.standard_normal(self.n)))
                if moved is not None and moved[1] is not None and moved[1] >= k:
                    population[i] = moved
                    accepted += 1
            if accepted / N < ACCEPTANCE[0]:
                self.step = max(self.step * 0.7, STEP_RANGE[0])
            elif accepted / N > ACCEPTANCE[1]:
                self.step = min(self.step * 1.3, STEP_RANGE[1])
        return population

    def run(self, seed):
        kept = self.start(np.random.default_rng(seed + [0]))
        levels = []
        for k in range(self.n + 1):                                                                   # S3
            kept = [p for p in kept if p[1] >= k]
            if not kept:
                break
            rng = np.random.default_rng(seed + [1 + k])
            if k == 0 or len(kept) < N:
                kept = self.move(self.refill(kept, rng), k, rng)
            levels.append([u.tolist() for u, _ in kept])
        return levels


def main(community_file, repeat, out):
    with open(community_file) as f:
        community = json.load(f)
    info = community["info"]
    seed = [zlib.crc32(info["search_name"].encode()), info["search_number"], 20261201, N, M] + ([repeat] if repeat else [])
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    levels = Search(community).run(seed)
    with open(out, "w") as f:
        # The directions are written as changes of the growth rates, the convention of the rest of the repository.
        json.dump({"repeat": repeat, "levels": [(-np.array(level)).tolist() for level in levels]}, f)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
