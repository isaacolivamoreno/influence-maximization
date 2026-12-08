"""Greedy, lazy greedy (CELF), and simple baselines on the SAA objective.

The SAA reach f(X) is monotone submodular (a weighted coverage function), so
greedy is within a factor 1 - 1/e of the IP optimum. CELF returns the same
seeds as greedy but re-evaluates far fewer marginal gains.
"""
from __future__ import annotations

import heapq
import time

import networkx as nx
import numpy as np

from .cascade import Scenarios
from .data import Net


def greedy(sc: Scenarios, k: int, cand=None) -> dict:
    """Plain greedy: every round scores every candidate (vectorized)."""
    t0 = time.perf_counter()
    cand = np.arange(sc.n) if cand is None else np.asarray(cand)
    covered = np.zeros(sc.n_components, dtype=bool)
    sub = sc.cid[:, cand]                      # (S, nc)
    ns = sc.size[sub]
    seeds, gains, evals = [], [], 0
    for _ in range(k):
        g = (ns * ~covered[sub]).sum(0) / sc.S
        g[np.isin(cand, seeds)] = -1
        j = int(np.argmax(g))
        seeds.append(int(cand[j])); gains.append(float(g[j]))
        covered[sub[:, j]] = True
        evals += len(cand)
    return dict(seeds=np.array(seeds), objective=float(np.sum(gains)),
                gains=gains, evals=evals, time=time.perf_counter() - t0)


def celf(sc: Scenarios, k: int, cand=None) -> dict:
    """Lazy greedy (Leskovec et al. 2007). Same answer as greedy (ties aside)."""
    t0 = time.perf_counter()
    cand = np.arange(sc.n) if cand is None else np.asarray(cand)
    covered = np.zeros(sc.n_components, dtype=bool)
    ns = sc.size[sc.cid]

    def gain(u):
        c = sc.cid[:, u]
        return float((ns[:, u] * ~covered[c]).sum() / sc.S)

    init = (ns[:, cand]).sum(0) / sc.S
    heap = [(-g, int(u), 0) for g, u in zip(init, cand)]
    heapq.heapify(heap)
    evals = len(cand)
    seeds, gains = [], []
    while len(seeds) < k and heap:
        negg, u, rnd = heapq.heappop(heap)
        if rnd == len(seeds):
            seeds.append(u); gains.append(-negg)
            covered[sc.cid[:, u]] = True
        else:
            heapq.heappush(heap, (-gain(u), u, len(seeds)))
            evals += 1
    return dict(seeds=np.array(seeds), objective=float(np.sum(gains)),
                gains=gains, evals=evals, time=time.perf_counter() - t0)


# ---- baselines -------------------------------------------------------------

def top_k(score: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-np.asarray(score), kind="stable")[:k]


def degree_seeds(net: Net, k: int) -> np.ndarray:
    return top_k(np.bincount(net.edges.ravel(), minlength=net.n), k)


def pagerank_seeds(net: Net, k: int) -> np.ndarray:
    pr = nx.pagerank(net.G)
    return top_k(np.array([pr[i] for i in range(net.n)]), k)


def random_seeds(net: Net, k: int, seed=None) -> np.ndarray:
    return np.random.default_rng(seed).choice(net.n, k, replace=False)


def degree_discount_seeds(net: Net, k: int, p: float = 0.02) -> np.ndarray:
    """Degree discount heuristic (Chen, Wang, Yang 2009) for uniform IC."""
    deg = np.bincount(net.edges.ravel(), minlength=net.n).astype(float)
    dd = deg.copy(); t = np.zeros(net.n); chosen = np.zeros(net.n, bool); seeds = []
    for _ in range(k):
        dd[chosen] = -np.inf
        u = int(np.argmax(dd)); seeds.append(u); chosen[u] = True
        for v in net.G.neighbors(u):
            if not chosen[v]:
                t[v] += 1
                dd[v] = deg[v] - 2 * t[v] - (deg[v] - t[v]) * t[v] * p
    return np.array(seeds)
