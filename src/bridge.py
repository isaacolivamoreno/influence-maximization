"""Bridge (group guide, Step 5): trained tie-strength model -> edge pass-on probabilities.

For every existing friendship (u, v) in an ego network,
    p_uv = s * sigmoid(w . [1, feats[u] * feats[v]]),
where w is the logistic regression fitted in Part 1 and s is a small scale. Raw
predictions are relative tie strengths (balanced negative sampling shifts their level);
multiplying by s makes the choice of seeds matter instead of letting almost any seed
reach almost everyone. A flat baseline p_uv = p for all edges is also provided so the
seeding side can be built before the learned probabilities are ready.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit

from .config import SEED, derive_seed
from .data import EgoNetwork, make_pairs, split_pairs
from .logreg import train_logreg

DEFAULT_SCALE = 0.1


def fit_tie_model(net: EgoNetwork, optimizer: str = "lbfgs", iters: int = 300, lr=None,
                  seed: int = SEED, lam: float = 1e-3, batch: int = 256):
    """Train the Part 1 model on one ego network with one optimizer.
    Returns (result, keep_cols, split) where split = (Xtr, Xte, ytr, yte)."""
    X, y, pairs, keep = make_pairs(net, seed=derive_seed(10, net.ego, base=seed))
    split = split_pairs(X, y, seed=derive_seed(11, net.ego, base=seed))
    Xtr, Xte, ytr, yte = split
    res = train_logreg(optimizer, Xtr, ytr, lr=lr, iters=iters, lam=lam, batch=batch,
                       seed=derive_seed(12, net.ego, base=seed))
    return res, keep, split


def edge_probabilities(net: EgoNetwork, w: np.ndarray, keep_cols: np.ndarray,
                       scale: float = DEFAULT_SCALE) -> dict:
    """{(u, v): p_uv} for every friendship in the ego network (u < v)."""
    edges = sorted((u, v) if u < v else (v, u) for u, v in net.graph.edges())
    X = np.array([np.r_[1.0, net.feats[u] * net.feats[v]] for u, v in edges], dtype=float)
    X = X[:, keep_cols]
    p = scale * expit(X @ w)
    return dict(zip(edges, p))


def flat_probabilities(G, p: float) -> dict:
    """Baseline: the same probability p on every friendship."""
    return {((u, v) if u < v else (v, u)): p for u, v in G.edges()}
