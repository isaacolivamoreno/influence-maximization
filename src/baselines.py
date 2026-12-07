"""Simple baselines: top-k by degree, top-k by PageRank, and k random people."""
from __future__ import annotations

import networkx as nx
import numpy as np

from .config import SEED, derive_seed


def topk_degree(G: nx.Graph, nodes: list, k: int) -> list[int]:
    deg = dict(G.degree())
    order = sorted(range(len(nodes)), key=lambda i: (-deg[nodes[i]], i))
    return order[:k]


def topk_pagerank(G: nx.Graph, nodes: list, k: int) -> list[int]:
    pr = nx.pagerank(G)
    order = sorted(range(len(nodes)), key=lambda i: (-pr[nodes[i]], i))
    return order[:k]


def random_seeds(nodes: list, k: int, seed: int = SEED, tag: int = 0) -> list[int]:
    rng = np.random.default_rng(derive_seed(900, tag, base=seed))
    return [int(i) for i in rng.choice(len(nodes), size=k, replace=False)]
