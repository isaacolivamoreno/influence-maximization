"""Build notebooks/03_part1_training_optimizers.ipynb."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from nbtools import build

CELLS = [
("md", """
# 03. Part 1: training logistic regression with 9 optimizers

**Question 1 of the plan:** which optimizer is consistently best for *training* (speed, loss, AUC) across the 10 ego networks?

We train the same L2-regularized logistic regression tie-strength model (notebook 02) with 9 optimizers:

| group | optimizers |
| --- | --- |
| class / runner-up methods | GD (full batch), minibatch SGD, momentum, Nesterov, AdaGrad, RMSProp |
| beyond class | Adam, L-BFGS (scipy), SPSA (gradient-free) |

**Settings used (all randomness from seed 42):**
* grid: 10 ego networks x 9 optimizers x step sizes {0.001, 0.01, 0.1, 1} x 3 random runs (L-BFGS has a line search, so no step size);
* 300 iterations per run, minibatch size 256, L2 penalty lambda = 1e-3;
* L\\* = training loss of L-BFGS run to tight convergence on the same training set;
* the full grid is produced by `python scripts/run_part1.py` (about 3 minutes) and saved in `results/part1/`. This notebook loads those files.
"""),
("code", """
from src.experiments_part1 import best_lr_per_method, rank_table, summary_table
from src.plots import plot_loss_curves, plot_spsa_gap_vs_features, plot_step_sensitivity, OPT_COLORS
from IPython.display import Image, display

RES = REPO / "results" / "part1"
runs = pd.read_csv(RES / "part1_runs.csv")
hist = pd.read_csv(RES / "part1_history.csv")
print(len(runs), "runs;", runs.status.value_counts().to_dict())
"""),
("md", """
## 1. Convergence curves: loss gap L - L\\* vs iterations and vs wall-clock time

For each optimizer we use its best step size on that ego network (lowest mean final training loss). Median over the 3 runs.
"""),
("code", """
best = best_lr_per_method(runs)
keys = best[["ego", "optimizer", "lr"]].drop_duplicates()
hb = hist.merge(keys, on=["ego", "optimizer", "lr"], how="inner")
hb = pd.concat([hb[hb.optimizer != "lbfgs"], hist[hist.optimizer == "lbfgs"]]).drop_duplicates()
for ego in [0, 107]:
    display(plot_loss_curves(hb, ego, "iter"))
    display(plot_loss_curves(hb, ego, "time_s"))
"""),
("md", """
Curves for all 10 ego networks are saved as `results/part1/fig_loss_vs_iter_ego<ego>.png` and `fig_loss_vs_time_ego<ego>.png`. L-BFGS stops early once it has converged.
"""),
("md", """
## 2. Final loss, test AUC and time (best step size per method)
"""),
("code", """
summ = summary_table(best)
auc_tab = summ.pivot(index="optimizer", columns="ego", values="test_auc").round(3)
gap_tab = summ.pivot(index="optimizer", columns="ego", values="loss_gap")
time_tab = summ.pivot(index="optimizer", columns="ego", values="time_s").round(3)
print("Test AUC"); display(auc_tab)
print("Final training loss gap L - L*"); display(gap_tab.map(lambda v: f"{v:.1e}"))
print("Wall-clock seconds"); display(time_tab)
"""),
("md", "## 3. Is any optimizer consistently best? Rank tables"),
("code", """
r_gap = rank_table(summ, "loss_gap", ascending=True)
r_auc = rank_table(summ, "test_auc", ascending=False)
print("Rank by final loss gap (1 = best)"); display(r_gap.round(2))
print("Rank by test AUC (1 = best)"); display(r_auc.round(2))
tot_time = summ.groupby("optimizer").time_s.sum().sort_values()
print("Total seconds over the 10 ego networks (mean over runs):"); display(tot_time.round(3).to_frame("seconds"))
"""),
("md", """
## 4. Step-size sensitivity

Final loss gap against the step size, one panel per ego network. Methods whose curve is flat are robust to the step size; a sharp rise means the step was too small (slow) or too large (unstable).
"""),
("code", """
display(plot_step_sensitivity(runs))
sens = runs[runs.optimizer != "lbfgs"].groupby(["optimizer", "lr"]).loss_gap.median().unstack()
sens.map(lambda v: f"{v:.1e}")
"""),
("md", """
## 5. Does SPSA fall behind as the number of features grows?

SPSA estimates a gradient from two loss evaluations in a random direction. Its error grows with the dimension, so we expect its gap to the gradient-based methods to grow with the number of feature columns of the ego network.
"""),
("code", """
display(plot_spsa_gap_vs_features(summ))
sp = summ.pivot(index="ego", columns="optimizer", values=["loss_gap", "test_auc"])
feat = summ.groupby("ego").n_features.first()
tab = pd.DataFrame({
    "model columns": feat,
    "SPSA loss gap": sp["loss_gap"]["spsa"],
    "best gradient method loss gap": sp["loss_gap"].drop(columns=["spsa", "lbfgs"]).min(axis=1),
    "SPSA test AUC": sp["test_auc"]["spsa"],
    "L-BFGS test AUC": sp["test_auc"]["lbfgs"],
})
tab["SPSA AUC deficit"] = tab["L-BFGS test AUC"] - tab["SPSA test AUC"]
from scipy.stats import spearmanr
rho, pv = spearmanr(tab["model columns"], tab["SPSA AUC deficit"])
print(f"Spearman correlation between model columns and SPSA AUC deficit: {rho:.2f} (p = {pv:.2f}, n = {len(tab)})")
tab.round(4)
"""),
("code", """
# Does a bigger SPSA budget close the gap? Rerun SPSA on one large ego network with more iterations.
from src.experiments_part1 import prepare_ego, reference_optimum
from src.logreg import train_logreg, roc_auc
net, (Xtr, Xte, ytr, yte), keep = prepare_ego(107)
lstar = reference_optimum(Xtr, ytr)
rows = []
for it in [300, 1000, 3000]:
    for a in [1.0, 5.0, 20.0]:
        r = train_logreg("spsa", Xtr, ytr, lr=a, iters=it, seed=derive_seed(20, 107, 0))
        rows.append({"iters": it, "gain a": a, "loss gap": r.final_loss - lstar, "test AUC": roc_auc(r.w, Xte, yte)})
pd.DataFrame(rows).round(4)
"""),
("md", """
## Takeaways (Part 1)

* **Lowest training loss:** L-BFGS on 9 of 10 ego networks (average rank 1.2), followed by the adaptive methods AdaGrad, RMSProp and Adam.
* **Test AUC:** L-BFGS is best on average (average rank 2.1), but AdaGrad, RMSProp and Adam are within about 0.005 AUC of it on most ego networks. The loss is convex, so the gradient-based methods reach similar models and differ mostly in speed and step-size robustness.
* **Time:** the minibatch first-order methods (SGD, momentum, RMSProp, AdaGrad, Nesterov, Adam) are the fastest, all around 0.25 to 0.3 s in total over the 10 ego networks at 300 iterations. Full-batch GD, SPSA and L-BFGS are 10 to 25 times slower here (L-BFGS about 6.7 s in total), because they use the full data (and for L-BFGS, scipy overhead) at every step.
* **Step size:** Adam and RMSProp do best around 0.01, AdaGrad around 0.1, GD / SGD / momentum / Nesterov need 0.1 to 1. RMSProp blows up at step size 1.
* **SPSA** is last on every ego network in both loss and AUC within the 300-iteration budget and the step-size grid up to 1. With a bigger gain (a = 5 to 20) and 3,000 iterations its test AUC on ego 107 gets close to L-BFGS (see table in section 5), so part of its gap is budget and tuning, not the method alone. Across the 10 ego networks its AUC deficit shows no clear trend with the number of feature columns (Spearman 0.13, p = 0.73): with only 10 networks and many other differences between them, this data does not show the dimension effect cleanly.

Next: **04_bridge_probabilities** turns each trained model into edge pass-on probabilities p_uv for Part 2.
"""),
]
build(Path(__file__).resolve().parent / "03_part1_training_optimizers.ipynb", CELLS)
