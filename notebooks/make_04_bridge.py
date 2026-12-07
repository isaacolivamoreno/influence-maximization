"""Build notebooks/04_bridge_probabilities.ipynb."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from nbtools import build

CELLS = [
("md", """
# 04. Bridge: from trained models to edge pass-on probabilities

The **bridge** (group guide, Step 5) connects Part 1 to Part 2. For every existing friendship (u, v) in an ego network, the trained logistic regression gives

    p_uv = s * sigmoid(w . [1, feats[u] * feats[v]])

We read sigmoid(w . x_uv) as the **tie strength** of the friendship. The scale s (default 0.1) shrinks it to a realistic per-step pass-on probability: raw predictions are relative tie strengths, and on these dense networks unscaled values would let almost any seed reach almost everyone.

Each of the 9 Part 1 optimizers gives slightly different weights w, so each gives its own set of p_uv. **This is the hand-off to Person 2:** the files in `data/processed/` hold p_uv for every friendship, every ego network and every optimizer. The key experiment (notebook 09, later) will check whether these differences change the seeds chosen in Part 2.
"""),
("code", """
from src.bridge import DEFAULT_SCALE
FIG = REPO / "results" / "part1"
PROC = REPO / "data" / "processed"
files = sorted(PROC.glob("bridge_p_uv_ego*.csv.gz"), key=lambda p: int(p.stem.split("ego")[1].split(".")[0]))
frames = []
for f in files:
    ego = int(f.name.split("ego")[1].split(".")[0])
    w = pd.read_csv(f)
    long = w.melt(id_vars=["u", "v"], var_name="optimizer", value_name="p_uv")
    long["optimizer"] = long["optimizer"].str.replace("p_", "", regex=False)
    long.insert(0, "ego", ego)
    frames.append(long)
bridge = pd.concat(frames, ignore_index=True)
print("scale s =", DEFAULT_SCALE, "| files:", len(files), "| rows:", len(bridge))
bridge.head()
"""),
("md", """
## 1. Distribution of p_uv per ego network (L-BFGS reference model)
"""),
("code", """
ref = bridge[bridge.optimizer == "lbfgs"]
desc = ref.groupby("ego").p_uv.describe()[["count", "mean", "std", "min", "50%", "max"]]
desc.round(4)
"""),
("code", """
egos = sorted(bridge.ego.unique())
fig, ax = plt.subplots(figsize=(10, 4))
ax.boxplot([ref[ref.ego == e].p_uv for e in egos], tick_labels=[str(e) for e in egos], showfliers=False)
ax.axhline(0.01, color="gray", ls="--", lw=1, label="flat p = 0.01 (baseline for Part 2)")
ax.set_xlabel("ego id"); ax.set_ylabel("p_uv = s * sigmoid(w . x_uv)")
ax.set_title("Learned edge pass-on probabilities per ego network (L-BFGS model, s = 0.1)")
ax.legend(); fig.tight_layout(); fig.savefig(FIG / "fig_bridge_p_uv_distribution.png", dpi=150)
display(fig)
"""),
("md", """
## 2. How much do the p_uv differ across the 9 optimizers?

For each ego network and optimizer we compare its p_uv with the L-BFGS reference: Spearman rank correlation, mean absolute relative difference, and overlap of the top 10% highest-probability edges.
"""),
("code", """
comp = pd.read_csv(FIG / "bridge_optimizer_comparison.csv")
sp = comp.pivot(index="optimizer", columns="ego", values="spearman_vs_lbfgs").round(3)
rd = comp.pivot(index="optimizer", columns="ego", values="mean_abs_rel_diff").round(3)
ov = comp.pivot(index="optimizer", columns="ego", values="top10pct_overlap").round(3)
print("Spearman correlation of p_uv with the L-BFGS p_uv"); display(sp)
print("Mean absolute relative difference"); display(rd)
print("Overlap of top 10% edges"); display(ov)
comp.groupby("optimizer")[["spearman_vs_lbfgs", "mean_abs_rel_diff", "top10pct_overlap"]].mean().sort_values("spearman_vs_lbfgs", ascending=False).round(3)
"""),
("code", """
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
e0 = bridge[bridge.ego == 0].pivot_table(index=["u", "v"], columns="optimizer", values="p_uv")
for opt, ax in zip(["adam", "spsa"], axes):
    ax.scatter(e0["lbfgs"], e0[opt], s=4, alpha=0.4, color="#2b4c7e")
    lim = [0, max(e0["lbfgs"].max(), e0[opt].max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("p_uv from L-BFGS"); ax.set_ylabel(f"p_uv from {opt}")
    ax.set_title(f"Ego 0: {opt} vs L-BFGS")
fig.tight_layout(); fig.savefig(FIG / "fig_bridge_optimizer_scatter.png", dpi=150)
display(fig)
"""),
("md", """
## 3. Hand-off files for Person 2

`data/processed/bridge_p_uv_ego<ego>.csv.gz` has columns `u, v, p_adagrad, p_adam, p_gd, p_lbfgs, p_momentum, p_nesterov, p_rmsprop, p_sgd, p_spsa`.

Example for loading one ego network's probabilities from one optimizer in Part 2:

```python
import pandas as pd
df = pd.read_csv("data/processed/bridge_p_uv_ego0.csv.gz")
P = {(int(u), int(v)): p for u, v, p in zip(df.u, df.v, df.p_lbfgs)}
# then: sample_ic_scenarios(G, P, R=150, seed=...)   # cascades.py accepts a dict of edge probabilities
```

`src/cascades.py` already accepts either a flat number or such a dict, so Person 2 can start with a flat p and switch to the learned probabilities later.
"""),
("code", """
for f in files:
    print(f.name, f"{f.stat().st_size / 1e3:.0f} kB")
"""),
("md", """
## Takeaways (bridge)

* With s = 0.1 the learned p_uv are mostly between about 0.02 and 0.1, in the same range as the flat baseline values (0.005 to 0.02) that the plan suggests, with variation from tie strength.
* All gradient-based optimizers give very similar p_uv (Spearman correlation with L-BFGS above 0.97 on average). SPSA gives noticeably different, more compressed p_uv (lower spread), matching its weaker training in notebook 03.
* Whether these differences matter for the seeds is the key experiment of Part 2.
"""),
]
build(Path(__file__).resolve().parent / "04_bridge_probabilities.ipynb", CELLS)
