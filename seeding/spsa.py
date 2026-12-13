"""SPSA for black-box seeding.

1. `spsa`: a generic SPSA maximizer (Spall 1998) with an optional projection.
2. Seeding rule with 6 numbers: score_u = w . z_u over 5 standardized node
   features (degree, PageRank, core number, penalized degree, clustering).
   "penalized degree" is deg(u) - p * sum of its friends' degrees. It is NOT
   the Chen et al. degree-discount heuristic (greedy.degree_discount_seeds):
   on the dense ego networks the penalty dominates, so it ranks hubs last.
   Seeds are picked one at a time by highest score, and after each pick the
   picked person's friends lose `lam` from their score (a neighbour discount,
   so seeds spread out instead of piling into one dense cluster). SPSA tunes
   theta = (w, lam) using only simulated reach: 6 dimensions instead of
   thousands, which is where SPSA works.
"""
from __future__ import annotations

import time

import networkx as nx
import numpy as np

from .cascade import Scenarios
from .data import Net

FEATURES = ["degree", "pagerank", "core", "penalized_degree", "clustering"]


def spsa(f, theta0, iters=200, a=0.1, c=0.1, A=None, alpha=0.602, gamma=0.101,
         project=None, seed=None, f_eval=None, log_every=1):
    """Maximize f(theta) from noisy or nonsmooth values.

    f_eval (optional) scores the current iterate for the history without
    counting toward the budget (e.g. on held-out scenarios)."""
    rng = np.random.default_rng(seed)
    theta = np.asarray(theta0, float).copy()
    A = 0.1 * iters if A is None else A
    hist, n_f, t0 = [], 0, time.perf_counter()
    for t in range(iters):
        if t % log_every == 0:
            hist.append(dict(iter=t, n_f=n_f, theta=theta.copy(), time=time.perf_counter() - t0,
                             value=(f_eval or f)(theta)))
        at = a / (t + 1 + A) ** alpha
        ct = c / (t + 1) ** gamma
        delta = rng.choice([-1.0, 1.0], size=theta.size)
        fp, fm = f(theta + ct * delta), f(theta - ct * delta)
        n_f += 2
        theta = theta + at * (fp - fm) / (2 * ct) * delta
        if project is not None:
            theta = project(theta)
    hist.append(dict(iter=iters, n_f=n_f, theta=theta.copy(), time=time.perf_counter() - t0,
                     value=(f_eval or f)(theta)))
    return theta, hist


def node_features(net: Net, p: float = 0.02, names=FEATURES) -> np.ndarray:
    """(n, len(names)) matrix of z-scored node features."""
    deg = np.bincount(net.edges.ravel(), minlength=net.n).astype(float)
    cols = {}
    if "degree" in names:
        cols["degree"] = deg
    if "pagerank" in names:
        pr = nx.pagerank(net.G); cols["pagerank"] = np.array([pr[i] for i in range(net.n)])
    if "core" in names:
        cn = nx.core_number(net.G); cols["core"] = np.array([cn[i] for i in range(net.n)], float)
    if "penalized_degree" in names:
        # deg(u) - p * (sum of the friends' degrees): own degree minus a penalty
        # for sitting among hubs. Seed-independent, so it is not the Chen et al.
        # degree discount (that one only discounts friends of chosen seeds).
        # With p ~ 0.06 and friends of degree ~100 the penalty outweighs the
        # degree, so on its own this feature favours low-degree people.
        nb_deg = np.zeros(net.n)
        np.add.at(nb_deg, net.edges[:, 0], deg[net.edges[:, 1]])
        np.add.at(nb_deg, net.edges[:, 1], deg[net.edges[:, 0]])
        cols["penalized_degree"] = deg - p * nb_deg / np.maximum(deg, 1) * deg  # = deg - p * nb_deg (kept in the form that produced the results)
    if "clustering" in names:
        cl = nx.clustering(net.G); cols["clustering"] = np.array([cl[i] for i in range(net.n)])
    if "betweenness" in names:
        b = nx.betweenness_centrality(net.G, k=min(200, net.n), seed=0)
        cols["betweenness"] = np.array([b[i] for i in range(net.n)])
    X = np.column_stack([cols[c] for c in names])
    sd = X.std(0); sd[sd == 0] = 1
    return (X - X.mean(0)) / sd


def neighbor_lists(net: Net) -> list[np.ndarray]:
    nb = [[] for _ in range(net.n)]
    for a, b in net.edges:
        nb[a].append(b); nb[b].append(a)
    return [np.asarray(x, dtype=np.int64) for x in nb]


def rule_seeds(theta, Z, k, nbrs=None):
    """theta = 5 feature weights, plus an optional 6th entry: the neighbour
    discount lam (needs `nbrs`). Without it this is plain top-k by score."""
    theta = np.asarray(theta, float)
    nf = Z.shape[1]
    score = Z @ theta[:nf]
    lam = theta[nf] if len(theta) > nf else 0.0
    if lam == 0 or nbrs is None:
        return np.argsort(-score, kind="stable")[:k]
    s = score.copy(); chosen = []
    for _ in range(k):
        s[chosen] = -np.inf
        u = int(np.argmax(s)); chosen.append(u)
        s[nbrs[u]] -= lam
    return np.array(chosen)


def unit_ball(theta):
    """Scores are scale-free, so keep theta on the unit sphere."""
    nrm = np.linalg.norm(theta)
    return theta / nrm if nrm > 0 else theta


def project_rule(theta, nf=5, lam_max=10.0):
    """Feature weights on the unit sphere; discount clipped to [0, lam_max]."""
    theta = np.asarray(theta, float).copy()
    theta[:nf] = unit_ball(theta[:nf])
    if len(theta) > nf:
        theta[nf] = np.clip(theta[nf], 0.0, lam_max)
    return theta


def rule_objective(theta, nets, k, normalize=None):
    """Average reach fraction (or reach / normalize[i]) of the rule over a list
    of (Z, Scenarios) or (Z, Scenarios, neighbour lists) tuples."""
    vals = []
    for i, item in enumerate(nets):
        Z, sc = item[0], item[1]
        nbrs = item[2] if len(item) > 2 else None
        r = sc.reach(rule_seeds(theta, Z, k, nbrs))
        vals.append(r / (normalize[i] if normalize is not None else sc.n))
    return float(np.mean(vals))
