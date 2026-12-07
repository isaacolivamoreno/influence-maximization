"""Cascade simulation and the component-aggregation trick.

Independent cascade (IC). Each friendship passes the message on with probability p,
once, in both directions (undirected). Equivalently (the live-edge view), flip one
biased coin per friendship in advance: the edge is "live" with probability p. The
people a seed set reaches are exactly the people in the connected components of the
live-edge graph that contain at least one seed. Seeds count as reached.

Sample average approximation (SAA). Draw R live-edge graphs (scenarios). The
objective is the average number of people reached over these R scenarios.

Component aggregation. All people in one connected component C of one scenario
are reached together, so the IP needs one "is C reached?" variable per
(scenario, component), weighted by |C| / R, instead of one per (scenario, person).

Linear threshold (LT), used only for the robustness experiment: each person v has a
random threshold U[0, 1] and weight 1/deg(v) on each friendship; v activates once the
total weight of its active friends reaches its threshold.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components


@dataclass
class Scenarios:
    """R live-edge scenarios of one graph, stored as connected-component labels."""

    nodes: list
    labels: list  # labels[s]: int array of length n, component id of each node in scenario s
    sizes: list   # sizes[s]: float array, number of nodes in each component of scenario s
    p: float = float("nan")
    seed: int = 0
    model: str = "ic"
    _A: csr_matrix | None = field(default=None, repr=False)
    _w: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self):
        self.nodes = list(self.nodes)
        self.index = {v: i for i, v in enumerate(self.nodes)}

    @property
    def n(self) -> int:
        return len(self.nodes)

    @property
    def R(self) -> int:
        return len(self.labels)

    def to_index(self, ids) -> list[int]:
        return [self.index[v] for v in ids]

    def to_ids(self, idx) -> list:
        return [self.nodes[int(i)] for i in idx]

    # ---- aggregated (component) representation -------------------------------
    def aggregated(self) -> tuple[csr_matrix, np.ndarray]:
        """Return (A, w): A is (n_components_total x n) with A[c, u] = 1 if node u is in
        aggregated component c; w[c] = |C| / R is its weight in the SAA objective.
        Component c is "covered" by seeds S if A[c, :] x_S >= 1."""
        if self._A is None:
            rows, cols, w = [], [], []
            offset = 0
            for lab, sz in zip(self.labels, self.sizes):
                rows.append(offset + lab)
                cols.append(np.arange(self.n))
                w.append(sz / self.R)
                offset += len(sz)
            rows = np.concatenate(rows)
            cols = np.concatenate(cols)
            self._A = coo_matrix((np.ones(len(rows)), (rows, cols)),
                                 shape=(offset, self.n)).tocsr()
            self._w = np.concatenate(w)
        return self._A, self._w

    @property
    def n_components(self) -> int:
        return int(sum(len(sz) for sz in self.sizes))

    def subset_nodes(self, keep_idx) -> "Scenarios":
        """Restrict every scenario to a subset of nodes (induced live-edge subgraphs).
        Used to build small IP instances when a size-limited solver license is in play."""
        keep_idx = np.asarray(sorted(keep_idx), dtype=int)
        labels, sizes = [], []
        for lab in self.labels:
            sub = lab[keep_idx]
            _, relab = np.unique(sub, return_inverse=True)
            labels.append(relab.astype(np.int64))
            sizes.append(np.bincount(relab).astype(float))
        return Scenarios([self.nodes[i] for i in keep_idx], labels, sizes, self.p, self.seed, self.model)


def _edge_arrays(G, nodes):
    pos = {v: i for i, v in enumerate(nodes)}
    edges = list(G.edges())
    rows = np.array([pos[u] for u, _ in edges], dtype=int)
    cols = np.array([pos[v] for _, v in edges], dtype=int)
    return rows, cols


def sample_ic_scenarios(G: nx.Graph, p=0.01, R: int = 100, seed: int = 0) -> Scenarios:
    """Sample R independent-cascade live-edge scenarios.

    ``p`` is either one number (flat probability on every friendship) or a dict
    {(u, v): p_uv} of learned per-edge probabilities from the bridge.
    """
    rng = np.random.default_rng(seed)
    nodes = sorted(G.nodes())
    pos = {v: i for i, v in enumerate(nodes)}
    edges = list(G.edges())
    rows = np.array([pos[u] for u, _ in edges], dtype=int)
    cols = np.array([pos[v] for _, v in edges], dtype=int)
    if isinstance(p, dict):
        pv = np.array([p[(u, v) if u < v else (v, u)] for u, v in edges], dtype=float)
        p_label = float(np.mean(pv))
    else:
        pv = np.full(len(edges), float(p))
        p_label = float(p)
    n, m = len(nodes), len(rows)
    labels, sizes = [], []
    for _ in range(R):
        keep = rng.random(m) < pv
        A = coo_matrix((np.ones(int(keep.sum())), (rows[keep], cols[keep])), shape=(n, n))
        ncomp, lab = connected_components(A, directed=False)
        labels.append(lab.astype(np.int64))
        sizes.append(np.bincount(lab, minlength=ncomp).astype(float))
    return Scenarios(nodes, labels, sizes, p=p_label, seed=seed, model="ic")


def linear_threshold_spread(G_rows, G_cols, deg, n, seeds_idx, rng) -> int:
    """One linear-threshold cascade. Returns the number of activated nodes."""
    thr = rng.random(n)
    active = np.zeros(n, dtype=bool)
    active[list(seeds_idx)] = True
    # influence received: sum over active neighbors u of 1/deg(v)
    while True:
        # count active neighbors of each node
        act_u = active[G_rows]
        act_v = active[G_cols]
        infl = np.bincount(G_cols[act_u], minlength=n) + np.bincount(G_rows[act_v], minlength=n)
        frac = infl / np.maximum(deg, 1)
        new = (~active) & (frac >= thr)
        if not new.any():
            return int(active.sum())
        active |= new


class LinearThresholdSimulator:
    """Evaluate seed sets under the linear threshold model (fresh random thresholds)."""

    def __init__(self, G: nx.Graph, nodes=None):
        self.nodes = sorted(G.nodes()) if nodes is None else list(nodes)
        self.index = {v: i for i, v in enumerate(self.nodes)}
        self.rows, self.cols = _edge_arrays(G, self.nodes)
        n = len(self.nodes)
        self.deg = (np.bincount(self.rows, minlength=n) + np.bincount(self.cols, minlength=n)).astype(float)
        self.n = n

    def evaluate(self, seeds_idx, n_sims: int = 500, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return np.array([linear_threshold_spread(self.rows, self.cols, self.deg, self.n, seeds_idx, rng)
                         for _ in range(n_sims)], dtype=float)


# ---- objective values ---------------------------------------------------------
def reach_per_scenario(seeds_idx, scen: Scenarios) -> np.ndarray:
    """Number of people reached by the seed set in each scenario (seeds included)."""
    seeds_idx = np.asarray(list(seeds_idx), dtype=int)
    out = np.zeros(scen.R)
    for s, (lab, sz) in enumerate(zip(scen.labels, scen.sizes)):
        if seeds_idx.size:
            out[s] = sz[np.unique(lab[seeds_idx])].sum()
    return out


def reach(seeds_idx, scen: Scenarios) -> float:
    """SAA objective value: average reach over the scenarios."""
    return float(reach_per_scenario(seeds_idx, scen).mean())


def ip_form(scen: Scenarios):
    """Aggregated covering matrix for the IP / LP, with singleton components folded
    into the seed variables.

    A singleton component {v} is covered iff v is a seed, so its term
    (1 / R) * x_v goes straight into the objective coefficient of x_v.
    Returns (B, w, cx) where
      B  : (m x n) 0/1 matrix, one row per NON-singleton (scenario, component),
      w  : (m,)    weight |C| / R of each such component,
      cx : (n,)    objective coefficient of each x_v from singleton components.
    SAA value of binary x  =  w . min(1, B x)  +  cx . x
    and it equals scen reach of the seeds. Same optimum as the full aggregation,
    but far fewer y variables (at small p most components are singletons).
    """
    rows, cols, w = [], [], []
    cx = np.zeros(scen.n)
    offset = 0
    for lab, sz in zip(scen.labels, scen.sizes):
        big = sz > 1
        node_big = big[lab]
        comp_ids = np.flatnonzero(big)
        remap = -np.ones(len(sz), dtype=int)
        remap[comp_ids] = np.arange(len(comp_ids)) + offset
        rows.append(remap[lab[node_big]])
        cols.append(np.flatnonzero(node_big))
        w.append(sz[big] / scen.R)
        # singletons
        single_comps = np.flatnonzero(~big)
        if single_comps.size:
            is_single_node = ~big[lab]
            cx[is_single_node] += 1.0 / scen.R
        offset += len(comp_ids)
    rows = np.concatenate(rows) if rows else np.array([], dtype=int)
    cols = np.concatenate(cols) if cols else np.array([], dtype=int)
    B = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(offset, scen.n)).tocsr()
    w = np.concatenate(w) if w else np.array([])
    return B, w, cx
