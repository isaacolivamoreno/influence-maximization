"""Build notebooks/02_features_and_pairs.ipynb."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from nbtools import build

CELLS = [
("md", """
# 02. Features and pairs for the tie-strength model (Part 1)

Part 1 trains **one logistic regression per ego network** that predicts whether two people are friends from the profile features they share (group guide, Steps 1 and 2).

* **Positives (y = 1):** real friendships among the ego's friends. The ego itself is left out: it is friends with everyone in its network, which teaches nothing.
* **Negatives (y = 0):** random pairs of the ego's friends who are *not* friends, as many as positives (balanced). Real non-friend pairs vastly outnumber friendships, so we sample.
* **Pair features:** x_uv = [1, feats[u] * feats[v]]. Entry j is 1 only when both users have profile attribute j (shared school, employer, ...). Column 0 is the intercept.

We use one 80/20 stratified train/test split per ego network, reused by every optimizer, so differences between optimizers come from the optimizer only.
"""),
("code", """
from src.data import load_ego, list_egos, make_pairs, split_pairs
FIG = REPO / "results" / "part1"; FIG.mkdir(parents=True, exist_ok=True)
"""),
("md", "## 1. Example: ego network 0"),
("code", """
net = load_ego(0)
X, y, pairs, keep = make_pairs(net, seed=derive_seed(10, 0))
print("users:", net.graph.number_of_nodes(), " profile feature columns:", net.n_features)
print("pairs:", len(pairs), " positives:", int(y.sum()), " negatives:", int((y == 0).sum()))
print("model columns after dropping always-zero columns:", X.shape[1])
pd.DataFrame(X[:5, :12], columns=["intercept"] + [f"f{j}" for j in range(11)]).assign(y=y[:5])
"""),
("md", """
## 2. Do shared features separate friends from non-friends?

For each pair we count how many profile attributes the two users share, and compare friend pairs with non-friend pairs.
"""),
("code", """
shared = X[:, 1:].sum(axis=1)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
bins = np.arange(0, np.percentile(shared, 99) + 2) - 0.5
axes[0].hist(shared[y == 1], bins=bins, alpha=0.6, density=True, label="friend pairs", color="#2b4c7e")
axes[0].hist(shared[y == 0], bins=bins, alpha=0.6, density=True, label="non-friend pairs", color="#b5651d")
axes[0].set_xlabel("number of shared profile attributes"); axes[0].set_ylabel("share of pairs")
axes[0].set_title("Ego 0: shared attributes"); axes[0].legend()

rows = []
for e in list_egos():
    net_e = load_ego(e)
    Xe, ye, pe, ke = make_pairs(net_e, seed=derive_seed(10, e))
    sh = Xe[:, 1:].sum(axis=1)
    rows.append({"ego": e, "pairs": len(ye), "model columns": Xe.shape[1],
                 "mean shared (friends)": sh[ye == 1].mean(),
                 "mean shared (non-friends)": sh[ye == 0].mean()})
pair_stats = pd.DataFrame(rows).set_index("ego")
axes[1].plot(pair_stats.index.astype(str), pair_stats["mean shared (friends)"], "o-", label="friend pairs")
axes[1].plot(pair_stats.index.astype(str), pair_stats["mean shared (non-friends)"], "s-", label="non-friend pairs")
axes[1].set_xlabel("ego id"); axes[1].set_ylabel("mean number of shared attributes")
axes[1].set_title("All ego networks"); axes[1].legend()
fig.tight_layout(); fig.savefig(FIG / "fig_pairs_shared_features.png", dpi=150); plt.show()
pair_stats.round(2)
"""),
("md", """
Friend pairs share clearly more profile attributes than non-friend pairs in every ego network, so the shared-feature vector carries signal for the logistic regression.

## 3. Train/test split (fixed, reused by all optimizers)
"""),
("code", """
Xtr, Xte, ytr, yte = split_pairs(X, y, seed=derive_seed(11, 0))
print("train:", Xtr.shape, " test:", Xte.shape, " positive share train/test:", round(ytr.mean(), 3), round(yte.mean(), 3))
"""),
("md", """
## 4. Class imbalance note

We sample balanced negatives, so 50% accuracy is a coin flip. We report **AUC** (chance that a random friend pair scores above a random non-friend pair) instead of accuracy, never draw negatives that are actual edges, and keep negatives inside the same ego network.

Next: **03_part1_training_optimizers** trains this logistic regression with 9 optimizers on all 10 ego networks.
"""),
]
build(Path(__file__).resolve().parent / "02_features_and_pairs.ipynb", CELLS)
