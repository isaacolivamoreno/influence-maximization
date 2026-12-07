"""Loading the SNAP ego-Facebook networks.

Data source: https://snap.stanford.edu/data/ego-Facebook.html

* ``facebook_combined.txt.gz``: all 10 ego networks merged into one undirected graph
  (4,039 people, 88,234 friendships).
* ``facebook.tar.gz``: the 10 ego networks separately (ego ids 0, 107, 348, 414, 686,
  698, 1684, 1912, 3437, 3980). For each ego, ``<ego>.edges`` lists friendships among
  the ego's friends; the ego is friends with all of them but those edges are not
  listed, so we add them back.

Run ``python scripts/download_data.py`` to put the files in ``data/raw``.
"""
from __future__ import annotations

import gzip
from pathlib import Path

import networkx as nx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"
EGO_IDS = [0, 107, 348, 414, 686, 698, 1684, 1912, 3437, 3980]


def _facebook_dir(raw_dir: Path) -> Path:
    for cand in (raw_dir / "facebook", raw_dir):
        if cand.is_dir() and any(cand.glob("*.edges")):
            return cand
    raise FileNotFoundError(
        f"No ego-Facebook files under {raw_dir}. Run: python scripts/download_data.py"
    )


def load_combined(raw_dir: str | Path = DEFAULT_RAW_DIR) -> nx.Graph:
    """The merged graph of all ego networks."""
    raw_dir = Path(raw_dir)
    for name in ("facebook_combined.txt", "facebook_combined.txt.gz"):
        p = raw_dir / name
        if p.exists():
            opener = gzip.open if p.suffix == ".gz" else open
            with opener(p, "rt") as f:
                G = nx.parse_edgelist(f, nodetype=int)
            return nx.Graph(G)
    raise FileNotFoundError(f"facebook_combined.txt(.gz) not found in {raw_dir}")


def list_egos(raw_dir: str | Path = DEFAULT_RAW_DIR) -> list[int]:
    d = _facebook_dir(Path(raw_dir))
    return sorted(int(p.name.split(".")[0]) for p in d.glob("*.edges"))


def load_ego_graph(ego: int, raw_dir: str | Path = DEFAULT_RAW_DIR) -> nx.Graph:
    """One ego network as an undirected graph, with the ego's own edges added."""
    d = _facebook_dir(Path(raw_dir))
    raw = np.loadtxt(d / f"{ego}.feat", dtype=int, ndmin=2)
    ids = raw[:, 0]
    G = nx.read_edgelist(d / f"{ego}.edges", nodetype=int)
    G.add_nodes_from(int(v) for v in ids)
    G.add_edges_from((int(ego), int(v)) for v in ids)
    return G


def load_all_egos(raw_dir: str | Path = DEFAULT_RAW_DIR) -> dict[int, nx.Graph]:
    return {e: load_ego_graph(e, raw_dir) for e in list_egos(raw_dir)}


# ---------------------------------------------------------------------------------
# Part 1: profile features and friend / non-friend pairs (group guide, Steps 1 and 2)
# ---------------------------------------------------------------------------------
from dataclasses import dataclass

from sklearn.model_selection import train_test_split

from .config import SEED


@dataclass
class EgoNetwork:
    """One ego network with its graph and per-user binary profile features."""

    ego: int
    graph: nx.Graph
    feats: dict  # user id -> 0/1 feature vector
    featnames: list

    @property
    def n_features(self) -> int:
        return len(next(iter(self.feats.values())))


def load_ego(ego: int, raw_dir: str | Path = DEFAULT_RAW_DIR) -> EgoNetwork:
    """Load one ego network with profile features (guide Step 1)."""
    d = _facebook_dir(Path(raw_dir))
    raw = np.loadtxt(d / f"{ego}.feat", dtype=int, ndmin=2)
    ids, F = raw[:, 0], raw[:, 1:]
    G = nx.read_edgelist(d / f"{ego}.edges", nodetype=int)
    G.add_nodes_from(int(v) for v in ids)
    G.add_edges_from((int(ego), int(v)) for v in ids)  # ego is friends with all
    feats = {int(v): f.astype(float) for v, f in zip(ids, F)}
    feats[int(ego)] = np.loadtxt(d / f"{ego}.egofeat", dtype=int, ndmin=1).astype(float)
    names = []
    fn = d / f"{ego}.featnames"
    if fn.exists():
        for line in fn.read_text().splitlines():
            parts = line.split(" ", 1)
            names.append(parts[1] if len(parts) > 1 else parts[0])
    return EgoNetwork(int(ego), G, feats, names)


def _key(u, v):
    return (u, v) if u < v else (v, u)


def make_pairs(net: EgoNetwork, neg_ratio: float = 1.0, seed: int = SEED,
               drop_zero_columns: bool = True):
    """Build the supervised data for the tie-strength model (guide Step 2).

    Positives: real friendships among the ego's friends (the ego itself is left out,
    it is friends with everyone). Negatives: random non-friend pairs from the same ego
    network, ``neg_ratio`` per positive. Pair feature x_uv = [1, feats[u] * feats[v]]
    (shared attributes), column 0 is the intercept.
    Returns (X, y, pairs, keep_cols); keep_cols maps the model columns back to the full
    [1, features] vector (used by the bridge).
    """
    rng = np.random.default_rng(seed)
    G, feats, ego = net.graph, net.feats, net.ego
    nodes = np.array([v for v in G.nodes() if v != ego])
    edges = {_key(u, v) for u, v in G.edges()}
    pos = sorted(e for e in edges if ego not in e)
    target = int(round(neg_ratio * len(pos)))
    neg: set = set()
    while len(neg) < target:
        need = target - len(neg)
        a = rng.choice(nodes, size=2 * need + 10)
        b = rng.choice(nodes, size=2 * need + 10)
        for u, v in zip(a, b):
            if u == v:
                continue
            kk = _key(int(u), int(v))
            if kk in edges or kk in neg:
                continue
            neg.add(kk)
            if len(neg) >= target:
                break
    pairs = pos + sorted(neg)
    X = np.array([np.r_[1.0, feats[u] * feats[v]] for u, v in pairs], dtype=float)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    keep = np.ones(X.shape[1], dtype=bool)
    if drop_zero_columns:
        keep[1:] = np.any(X[:, 1:] != 0, axis=0)
        X = X[:, keep]
    return X, y, pairs, keep


def split_pairs(X, y, test_size: float = 0.2, seed: int = SEED):
    """Stratified 80/20 split, reused by every optimizer."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
