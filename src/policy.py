"""Method 4: black-box policy search with SPSA.

Assume we only have a spread simulator. Score each person as a linear combination of
cheap graph features

    score_u = theta . [degree_u, PageRank_u, core number_u, clustering_u]

(each feature is standardized within its graph) and seed the k people with the highest
scores. The map theta -> seeds -> simulated reach is a black box (it jumps when the
top-k set changes), so we tune the 4 weights theta with SPSA, which only needs values.

Training and testing on different ego networks shows whether a learned scoring rule
transfers to a new community.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from .cascades import Scenarios, reach
from .config import SEED, derive_seed

FEATURE_NAMES = ["degree", "pagerank", "core", "clustering"]


def node_features(G: nx.Graph, nodes: list, standardize: bool = True) -> np.ndarray:
    """(n x 4) matrix of degree, PageRank, core number and clustering, in ``nodes`` order."""
    deg = dict(G.degree())
    pr = nx.pagerank(G)
    core = nx.core_number(G)
    clus = nx.clustering(G)
    F = np.array([[deg[v], pr[v], core[v], clus[v]] for v in nodes], dtype=float)
    if standardize:
        mu, sd = F.mean(axis=0), F.std(axis=0)
        F = (F - mu) / np.where(sd > 0, sd, 1.0)
    return F


def policy_seeds(theta: np.ndarray, F: np.ndarray, k: int) -> list[int]:
    scores = F @ theta
    return [int(i) for i in np.argsort(-scores, kind="stable")[:k]]


@dataclass
class Instance:
    """One graph with its training scenarios and node features."""

    name: str
    scen: Scenarios
    features: np.ndarray
    k: int

    def value(self, theta) -> float:
        return reach(policy_seeds(theta, self.features, self.k), self.scen) / self.scen.n


def spsa_policy(
    train: list[Instance],
    iters: int = 200,
    a: float = 0.2,
    c: float = 0.1,
    A: float = 20.0,
    seed: int = SEED,
    theta0=None,
    average: bool = True,
) -> dict:
    """Maximize the mean (reach / n) over the training instances with SPSA.

    theta is kept unit-norm after every step (only its direction matters for ranking).
    With ``average`` the returned theta is the average of the iterates (Polyak-Ruppert
    averaging), which is steadier for black-box, piecewise-constant objectives.
    """
    rng = np.random.default_rng(derive_seed(400, base=seed))
    d = train[0].features.shape[1]
    theta = np.ones(d) / np.sqrt(d) if theta0 is None else np.asarray(theta0, float)
    theta = theta / np.linalg.norm(theta)
    f = lambda th: float(np.mean([inst.value(th) for inst in train]))
    hist = []
    avg = np.zeros(d)
    t0 = time.perf_counter()
    best = (f(theta), theta.copy())
    hist.append((0, 0.0, best[0]))
    for t in range(1, iters + 1):
        ak = a / (t + A) ** 0.602
        ck = c / t**0.101
        delta = rng.choice([-1.0, 1.0], size=d)
        g = (f(theta + ck * delta) - f(theta - ck * delta)) / (2 * ck) * delta
        theta = theta + ak * g  # ascent
        nrm = np.linalg.norm(theta)
        if nrm > 0:
            theta = theta / nrm
        avg += theta
        val = f(theta)
        if val > best[0]:
            best = (val, theta.copy())
        hist.append((t, time.perf_counter() - t0, val))
    theta_avg = avg / iters if iters else theta
    theta_avg = theta_avg / np.linalg.norm(theta_avg)
    return {
        "theta_last": theta,
        "theta_avg": theta_avg,
        "theta_best": best[1],
        "best_train_value": best[0],
        "history": hist,
        "theta_out": theta_avg if average else best[1],
        "time": time.perf_counter() - t0,
    }
