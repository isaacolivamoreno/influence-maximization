"""Build notebooks/01_eda.ipynb (execute afterwards with nbconvert)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from nbtools import build

CELLS = [
("md", """
# 01. Exploratory data analysis: SNAP ego-Facebook

**Project:** Who Should We Seed? How Training Choices Shape Influence Maximization on Facebook (INDENG 240, merged plan in `docs/project_plan.md`).

This notebook looks at the data before any modeling:

1. the combined graph (all 10 ego networks merged): size, degree distribution, connected components, clustering;
2. the 10 separate ego networks: size, density, number of profile features;
3. a picture of the combined network.

Data source: https://snap.stanford.edu/data/ego-Facebook.html (download with `python scripts/download_data.py`).
"""),
("code", """
import networkx as nx
from src.data import load_combined, load_ego, list_egos

FIG = REPO / "results" / "part1"
FIG.mkdir(parents=True, exist_ok=True)
G = load_combined()
print("combined graph:", G.number_of_nodes(), "nodes,", G.number_of_edges(), "edges")
"""),
("md", """
## 1. Combined graph statistics
"""),
("code", """
deg = np.array([d for _, d in G.degree()])
comps = sorted(nx.connected_components(G), key=len, reverse=True)
stats = {
    "nodes": G.number_of_nodes(),
    "edges": G.number_of_edges(),
    "avg degree": deg.mean(),
    "median degree": np.median(deg),
    "max degree": deg.max(),
    "min degree": deg.min(),
    "density": nx.density(G),
    "connected components": len(comps),
    "largest component (nodes)": len(comps[0]),
    "avg clustering coefficient": nx.average_clustering(G),
    "transitivity": nx.transitivity(G),
}
pd.Series(stats).round(4).to_frame("value")
"""),
("md", """
The graph is essentially one connected component and is highly clustered (friends of a person tend to be friends with each other), which is typical of social networks and matters for cascades: once a message enters a dense cluster it spreads inside it easily.
"""),
("code", """
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(deg, bins=60, color="#4a5d78")
axes[0].set_xlabel("degree"); axes[0].set_ylabel("number of users"); axes[0].set_title("Degree distribution")
vals, counts = np.unique(deg, return_counts=True)
axes[1].loglog(vals, counts, "o", ms=3, color="#b5651d")
axes[1].set_xlabel("degree (log)"); axes[1].set_ylabel("number of users (log)"); axes[1].set_title("Degree distribution, log-log")
fig.tight_layout()
fig.savefig(FIG / "fig_eda_degree_distribution.png", dpi=150)
plt.show()
"""),
("md", """
## 2. The 10 ego networks

Each ego network is the friend list of one "ego" user plus the friendships among those friends, together with anonymized binary profile features (school, employer, hometown, ...). The feature columns differ between ego networks, so in Part 1 we train one model per ego network.
"""),
("code", """
rows = []
for e in list_egos():
    net = load_ego(e)
    g = net.graph
    d = np.array([dd for _, dd in g.degree()])
    F = np.array([net.feats[v] for v in g.nodes()])
    rows.append({
        "ego": e, "nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
        "avg degree": d.mean(), "density": nx.density(g),
        "avg clustering": nx.average_clustering(g),
        "profile feature columns": F.shape[1],
        "share of 1s in features": F.mean(),
    })
ego_stats = pd.DataFrame(rows).set_index("ego")
ego_stats.round(3)
"""),
("code", """
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
ego_stats["nodes"].plot.bar(ax=axes[0], color="#4a5d78"); axes[0].set_title("Nodes per ego network")
ego_stats["edges"].plot.bar(ax=axes[1], color="#b5651d"); axes[1].set_title("Edges per ego network")
ego_stats["profile feature columns"].plot.bar(ax=axes[2], color="#2e7d32"); axes[2].set_title("Profile feature columns")
for ax in axes:
    ax.set_xlabel("ego id")
fig.tight_layout()
fig.savefig(FIG / "fig_eda_ego_networks.png", dpi=150)
plt.show()
"""),
("md", """
## 3. A picture of the combined network
"""),
("code", """
pos = nx.spring_layout(G, seed=SEED, iterations=40, k=0.06)
fig, ax = plt.subplots(figsize=(6.5, 5))
nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#9aa7b8", width=0.08, alpha=0.25)
xy = np.array([pos[v] for v in G.nodes()])
ax.scatter(xy[:, 0], xy[:, 1], s=1.2 + 8 * deg / deg.max(), c="#2b4c7e", lw=0)
ax.set_axis_off()
ax.set_title("SNAP ego-Facebook combined graph (node size = degree)")
fig.tight_layout()
fig.savefig(FIG / "fig_eda_network.png", dpi=150)
plt.show()
"""),
("md", """
## Takeaways

* 4,039 users and 88,234 friendships in one connected, highly clustered graph.
* The degree distribution is heavy-tailed: a few users have very many friends, most have few.
* The 10 ego networks range from about 60 to about 1,050 people and from a few dozen to several hundred profile feature columns. They give us 10 different data sets for the "is any optimizer consistently best?" question in Part 1.

Next: **02_features_and_pairs** builds the friend / non-friend pairs and shared-feature vectors used to train the tie-strength model.
"""),
]
build(Path(__file__).resolve().parent / "01_eda.ipynb", CELLS)
