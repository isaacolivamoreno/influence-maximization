"""Precompute the dashboard data bundle from the SNAP ego-Facebook files.

Run once from the repo root (needs data/raw, see scripts/download_data.py):

    python dashboard/build_data.py

Writes dashboard/data/networks.json.gz with, for each of the 10 ego networks:
original SNAP node ids, the undirected edge list (index pairs, u < v), the
learned L-BFGS pass-on probability of every edge (the same p as Notebook 11),
and a fixed spring layout for drawing. The app rebuilds the 200 training and
1,000 fresh scenarios from this bundle with the same random seeds as
Notebook 11, so the dashboard never needs the raw download.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from seeding import config, data, probs  # noqa: E402

OUT = Path(__file__).resolve().parent / "data" / "networks.json.gz"


def layout(net) -> np.ndarray:
    """Spring layout scaled to [0, 1]. The largest connected group fills the frame;
    everyone outside it (small groups and people with no friends here) sits on an outer ring."""
    comps = sorted(nx.connected_components(net.G), key=len, reverse=True)
    linked = np.array(sorted(comps[0]), dtype=np.int64)
    alone = np.array([u for c in comps[1:] for u in sorted(c)], dtype=np.int64)
    xy = np.zeros((net.n, 2))
    H = net.G.subgraph(linked.tolist())
    pos = nx.spring_layout(H, seed=config.SEED, iterations=200, k=1.6 / np.sqrt(max(len(linked), 1)))
    core = np.array([pos[i] for i in linked], dtype=float)
    core -= np.median(core, axis=0)
    r = np.hypot(core[:, 0], core[:, 1])
    r98 = max(np.quantile(r, 0.98), 1e-9)
    rn = np.minimum(r / r98, 1.1)
    scale = np.where(r > 0, 0.84 * rn ** 0.75 / np.maximum(r, 1e-12), 0)
    xy[linked] = core * scale[:, None]
    if len(alone):
        ang = np.linspace(0, 2 * np.pi, len(alone), endpoint=False) + 0.3
        xy[alone] = np.c_[np.cos(ang), np.sin(ang)] * 1.0
    return np.clip((xy + 1.0) / 2.0, 0, 1)


def main():
    out = {"p_source": config.P_SOURCE, "seed": config.SEED, "ego_ids": config.EGO_IDS, "networks": {}}
    for eid in config.EGO_IDS:
        net = data.load_ego(eid)
        p = probs.get_probs(net)
        xy = layout(net)
        out["networks"][str(eid)] = {
            "name": net.name,
            "nodes": net.nodes.tolist(),
            "edges": net.edges.ravel().tolist(),
            "p": [float(v) for v in p],
            "xy": [round(float(v), 4) for v in xy.ravel()],
        }
        print(f"{net.name}: {net.n} people, {net.m} friendships")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT, "wt") as f:
        json.dump(out, f, separators=(",", ":"))
    print("wrote", OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
