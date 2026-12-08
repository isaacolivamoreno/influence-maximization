"""Independent-cascade (IC) simulation via sampled live-edge scenarios.

On an undirected graph, the IC model with pass-on probability p_uv is the same
as: keep each edge independently with probability p_uv ("live" edges), then a
seed reaches every person in its live connected component. One draw of the
live edges is a scenario. Averaging reach over S scenarios is the sample
average approximation (SAA) of expected spread.

A `Scenarios` object stores, for every scenario s and person u, a global
component id  cid[s, u]  and the size of every component, which is all the IP,
greedy, and the relaxation need.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .data import Net


@dataclass
class Scenarios:
    cid: np.ndarray      # (S, n) int: global component id of person u in scenario s
    size: np.ndarray     # (C,) float: size of each global component
    n: int

    @property
    def S(self) -> int:
        return self.cid.shape[0]

    @property
    def n_components(self) -> int:
        return len(self.size)

    def node_size(self) -> np.ndarray:
        """(S, n): size of the component containing u in scenario s."""
        return self.size[self.cid]

    def reach(self, seeds) -> float:
        """Average number of people reached by `seeds` over the scenarios."""
        seeds = np.asarray(list(seeds), dtype=np.int64)
        if seeds.size == 0:
            return 0.0
        hit = np.unique(self.cid[:, seeds].ravel())
        return float(self.size[hit].sum() / self.S)

    def reach_per_scenario(self, seeds) -> np.ndarray:
        seeds = np.asarray(list(seeds), dtype=np.int64)
        out = np.zeros(self.S)
        for s in range(self.S):
            out[s] = self.size[np.unique(self.cid[s, seeds])].sum()
        return out

    def reach_ci(self, seeds, z: float = 1.96) -> tuple[float, float]:
        r = self.reach_per_scenario(seeds)
        return float(r.mean()), float(z * r.std(ddof=1) / np.sqrt(len(r)))

    def subset(self, S: int) -> "Scenarios":
        """First S scenarios (component ids stay valid)."""
        return Scenarios(self.cid[:S], self.size, self.n)


def sample_scenarios(net: Net, p: np.ndarray | float, S: int, seed=None) -> Scenarios:
    rng = np.random.default_rng(seed)
    n, m = net.n, net.m
    p = np.broadcast_to(np.asarray(p, dtype=float), (m,))
    cid = np.empty((S, n), dtype=np.int64)
    sizes = []
    offset = 0
    u, v = net.edges[:, 0], net.edges[:, 1]
    for s in range(S):
        live = rng.random(m) < p
        A = coo_matrix((np.ones(live.sum()), (u[live], v[live])), shape=(n, n))
        nc, lab = connected_components(A, directed=False)
        cid[s] = lab + offset
        sizes.append(np.bincount(lab, minlength=nc))
        offset += nc
    return Scenarios(cid, np.concatenate(sizes).astype(float), n)


def simulate_ic(net: Net, p: np.ndarray | float, seeds, rng=None) -> int:
    """One explicit IC cascade (breadth first, each edge tried once). Used only
    to check that the live-edge scenarios give the same reach distribution."""
    rng = np.random.default_rng(rng)
    p = np.broadcast_to(np.asarray(p, dtype=float), (net.m,))
    nbrs = [[] for _ in range(net.n)]
    for j, (a, b) in enumerate(net.edges):
        nbrs[a].append((b, j))
        nbrs[b].append((a, j))
    active = set(int(s) for s in seeds)
    frontier = list(active)
    while frontier:
        nxt = []
        for a in frontier:
            for b, j in nbrs[a]:
                if b not in active and rng.random() < p[j]:
                    active.add(b)
                    nxt.append(b)
        frontier = nxt
    return len(active)
