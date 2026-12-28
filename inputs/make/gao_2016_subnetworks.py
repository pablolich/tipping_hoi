#!/usr/bin/env python3
"""Makes inputs/gao_2016_subnetworks.json: the sub-networks of the projection networks of Gao et al. 2016 on which their
mutualistic model is run (Supplementary Sec. 4.5).

    python inputs/make/gao_2016_subnetworks.py M_REAL_DATA_DIR OUT.json

M_REAL_DATA_DIR is the folder simulation_real/M_simulation_code/M_real_data of the code of the original study (NuRsE).
A network is chosen at random, then n of its species at random until they are connected.  The sub-network is kept if its
beta_eff is above 6.97, where the one-dimensional model of the original study is resilient.
"""
import json
import os
import sys

import numpy as np
import scipy.io
import scipy.sparse as sparse
from scipy.sparse.csgraph import connected_components

SEED, NUMBER, RESILIENT_ABOVE = 101, 50, 6.97
FILES = ["ANEMONE_FISH_WEBS_Coral_reefs2007", "PLANT_ANT_WEBS_Bluthgen_2004",
         "PLANT_POLLINATOR_BEES_WASPS_Clements_1923", "PLANT_POLLINATOR_BEES_WASPS_Elberling_1999",
         "PLANT_POLLINATOR_BEES_WASPS_Santos_2010", "PLANT_POLLINATOR_Robertson_1929",
         "PLANT_SEED_DISPERSER_Schleuning_2010"]              # each has two networks, A and B


def components(A):
    return connected_components(sparse.csr_matrix(A > 0), directed=False)


def giant_component(path, key):
    A = scipy.io.loadmat(path)[key]
    A = np.asarray(A.toarray() if sparse.issparse(A) else A, dtype=float)
    _, label = components(A)
    species = np.where(label == np.argmax(np.bincount(label)))[0]
    return A[np.ix_(species, species)], species + 1               # numbered from 1, as in the files


def subnetworks(networks, n):
    rng = np.random.Generator(np.random.PCG64(SEED + n))
    kept = []
    while len(kept) < NUMBER:
        label, G, names = networks[int(rng.integers(len(networks)))]
        while True:
            species = sorted(rng.choice(len(G), size=n, replace=False))
            A = G[np.ix_(species, species)]
            if components(A)[0] == 1:
                break
        if (A @ A).sum() / A.sum() > RESILIENT_ABOVE:
            kept.append(dict(network=label, species=names[species].tolist(), A=A.tolist()))
    return kept


def main(data_dir, out):
    networks = [(f"{name}:{key}", *giant_component(os.path.join(data_dir, name + ".mat"), key))
                for name in FILES for key in "AB"]
    with open(out, "w") as f:
        json.dump({str(n): subnetworks(networks, n) for n in (4, 10)}, f)


if __name__ == "__main__":
    main(*sys.argv[1:])
