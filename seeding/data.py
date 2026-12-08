"""Load the SNAP ego-Facebook graphs.

Every loader returns a `Net`: node ids (original SNAP ids), an undirected edge
list in 0..n-1 index space (each edge once, u < v), and a networkx graph.
"""
from __future__ import annotations

import gzip
import tarfile
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from . import config


@dataclass
class Net:
    name: str
    nodes: np.ndarray            # original SNAP id of index i
    edges: np.ndarray            # (m, 2) int array of index pairs, u < v
    G: nx.Graph = field(repr=False)

    @property
    def n(self) -> int:
        return len(self.nodes)

    @property
    def m(self) -> int:
        return len(self.edges)

    def index(self) -> dict:
        return {int(u): i for i, u in enumerate(self.nodes)}


def _build(name, node_ids, pairs) -> Net:
    node_ids = np.array(sorted(set(int(x) for x in node_ids)), dtype=np.int64)
    idx = {u: i for i, u in enumerate(node_ids)}
    e = np.array([(idx[a], idx[b]) for a, b in pairs if a != b], dtype=np.int64)
    e = np.sort(e, axis=1)
    e = np.unique(e, axis=0)
    G = nx.Graph()
    G.add_nodes_from(range(len(node_ids)))
    G.add_edges_from(map(tuple, e))
    return Net(name, node_ids, e, G)


def _ensure_extracted():
    folder = config.DATA_RAW / "facebook"
    if not folder.exists():
        tar = config.DATA_RAW / "facebook.tar.gz"
        if not tar.exists():
            raise FileNotFoundError(
                f"{tar} missing. Download https://snap.stanford.edu/data/facebook.tar.gz")
        with tarfile.open(tar) as t:
            t.extractall(config.DATA_RAW, filter="data")
    return folder


def load_combined() -> Net:
    """The full 4,039-person, 88,234-edge graph (egos included)."""
    path = config.DATA_RAW / "facebook_combined.txt.gz"
    with gzip.open(path, "rt") as f:
        pairs = [tuple(map(int, line.split())) for line in f if line.strip()]
    nodes = {u for p in pairs for u in p}
    return _build("combined", nodes, pairs)


def load_ego(ego_id: int, include_ego: bool | None = None) -> Net:
    """One ego network. Nodes = every alter listed in {ego}.feat (isolated
    alters kept). With include_ego the ego is added, linked to everyone."""
    if include_ego is None:
        include_ego = config.INCLUDE_EGO
    folder = _ensure_extracted()
    alters = np.loadtxt(folder / f"{ego_id}.feat", dtype=np.int64, usecols=0, ndmin=1)
    pairs = [tuple(map(int, l.split())) for l in open(folder / f"{ego_id}.edges") if l.strip()]
    nodes = set(alters.tolist()) | {u for p in pairs for u in p}
    if include_ego:
        pairs += [(ego_id, a) for a in nodes]
        nodes.add(ego_id)
    return _build(f"ego{ego_id}", nodes, pairs)


def load_all_egos(include_ego: bool | None = None) -> dict[int, Net]:
    return {e: load_ego(e, include_ego) for e in config.EGO_IDS}


def graph_stats(net: Net) -> dict:
    deg = np.bincount(net.edges.ravel(), minlength=net.n)
    return dict(network=net.name, nodes=net.n, edges=net.m,
                avg_degree=round(deg.mean(), 1), max_degree=int(deg.max()),
                components=nx.number_connected_components(net.G),
                clustering=round(nx.average_clustering(net.G), 3))
