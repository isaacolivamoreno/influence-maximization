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


# ---- budget (knapsack) versions ---------------------------------------------

def tier_costs(net: Net, fees=(500.0, 250.0, 100.0), shares=(0.10, 0.30)) -> np.ndarray:
    """Illustrative fee per person from their friend-count rank in `net`.

    People are ranked by degree, highest first, ties broken by node index
    (the same stable order as `degree_seeds`). The first ceil(0.10 n) ranks
    pay fees[0], the next ranks up to ceil(0.40 n) pay fees[1], the rest fees[2]."""
    n = net.n
    order = top_k(np.bincount(net.edges.ravel(), minlength=n), n)
    cut1 = int(np.ceil(shares[0] * n))
    cut2 = int(np.ceil((shares[0] + shares[1]) * n))
    rank_fee = np.full(n, float(fees[2]))
    rank_fee[:cut2] = fees[1]
    rank_fee[:cut1] = fees[0]
    costs = np.empty(n)
    costs[order] = rank_fee
    return costs


def _budget_greedy_pass(sc: Scenarios, costs: np.ndarray, budget: float, per_dollar: bool,
                        max_seeds: int | None = None):
    covered = np.zeros(sc.n_components, dtype=bool)
    ns = sc.size[sc.cid]
    chosen = np.zeros(sc.n, dtype=bool)
    seeds, spent, total = [], 0.0, 0.0
    while max_seeds is None or len(seeds) < max_seeds:
        ok = ~chosen & (costs <= budget - spent + 1e-9)
        if not ok.any():
            break
        g = (ns * ~covered[sc.cid]).sum(0) / sc.S
        score = g / costs if per_dollar else g.copy()
        score[~ok] = -np.inf
        j = int(np.argmax(score))
        if g[j] <= 0:
            break
        seeds.append(j); chosen[j] = True; spent += costs[j]; total += g[j]
        covered[sc.cid[:, j]] = True
    return np.array(seeds, dtype=np.int64), total, spent


def budget_greedy(sc: Scenarios, costs, budget: float, max_seeds: int | None = None) -> dict:
    """Budget-aware greedy (Leskovec et al. 2007): run greedy by extra reach
    per dollar and plain greedy by extra reach, each adding the best affordable
    person until nobody fits (or max_seeds people are chosen), and keep the
    list with more in-sample reach."""
    t0 = time.perf_counter()
    costs = np.asarray(costs, dtype=float)
    a = _budget_greedy_pass(sc, costs, budget, per_dollar=True, max_seeds=max_seeds)
    b = _budget_greedy_pass(sc, costs, budget, per_dollar=False, max_seeds=max_seeds)
    best, rule = (a, "per dollar") if a[1] >= b[1] else (b, "plain")
    return dict(seeds=best[0], objective=float(best[1]), total_cost=float(best[2]),
                rule=rule, per_dollar_objective=float(a[1]), plain_objective=float(b[1]),
                time=time.perf_counter() - t0)


def budget_degree_seeds(net: Net, costs, budget: float, max_seeds: int | None = None) -> np.ndarray:
    """Most friends first: go down the friend-count ranking and add each
    person whose fee still fits in what is left of the budget, stopping at
    max_seeds people when a headcount cap is given."""
    costs = np.asarray(costs, dtype=float)
    seeds, spent = [], 0.0
    for u in top_k(np.bincount(net.edges.ravel(), minlength=net.n), net.n):
        if max_seeds is not None and len(seeds) >= max_seeds:
            break
        if spent + costs[u] <= budget + 1e-9:
            seeds.append(int(u)); spent += costs[u]
    return np.array(seeds, dtype=np.int64)
