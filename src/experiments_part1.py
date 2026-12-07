"""Part 1 experiments: compare the 9 training optimizers for logistic regression on the
10 ego networks (group guide, Steps 3 and 4).

Grid: ego networks x optimizers x step sizes x random seeds. Every run on one ego
network uses the same pairs and the same 80/20 train/test split, so differences come
from the optimizer only. Outputs are tidy DataFrames (one row per run, plus a long
history table of (iteration, time, full training loss)).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SEED, derive_seed
from .data import EgoNetwork, load_ego, make_pairs, split_pairs
from .logreg import TRAIN_OPTIMIZERS, logreg_loss, test_accuracy, roc_auc, train_logreg


def prepare_ego(ego: int, seed: int = SEED):
    """Load an ego network, build pairs and split once (deterministic from seed)."""
    net = load_ego(ego)
    X, y, pairs, keep = make_pairs(net, seed=derive_seed(10, ego, base=seed))
    Xtr, Xte, ytr, yte = split_pairs(X, y, seed=derive_seed(11, ego, base=seed))
    return net, (Xtr, Xte, ytr, yte), keep


def reference_optimum(Xtr, ytr, lam=1e-3) -> float:
    """L* : L-BFGS run to tight convergence, used as the reference loss."""
    from scipy.optimize import minimize
    from .logreg import logreg_loss_grad

    out = minimize(logreg_loss_grad, np.zeros(Xtr.shape[1]), args=(Xtr, ytr, lam), jac=True,
                   method="L-BFGS-B", options={"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-10})
    return float(out.fun)


def run_grid(egos, optimizers=TRAIN_OPTIMIZERS, lrs=(1e-3, 1e-2, 1e-1, 1.0), seeds=(0, 1, 2),
             iters=300, batch=256, lam=1e-3, log_every=10, base_seed=SEED, verbose=True):
    """Run the comparison grid. Returns (runs, history).

    ``seeds`` are run indices; each is turned into a child seed of ``base_seed``.
    L-BFGS ignores the step size, so it is run once per (ego, seed).
    """
    runs, hist = [], []
    for ego in egos:
        net, (Xtr, Xte, ytr, yte), keep = prepare_ego(ego, base_seed)
        lstar = reference_optimum(Xtr, ytr, lam)
        for opt in optimizers:
            lr_list = [None] if opt == "lbfgs" else list(lrs)
            for lr in lr_list:
                for s in seeds:
                    r = train_logreg(opt, Xtr, ytr, lr=lr, iters=iters, batch=batch, lam=lam,
                                     seed=derive_seed(20, ego, s, base=base_seed), log_every=log_every)
                    row = {
                        "ego": ego, "n_nodes": net.graph.number_of_nodes(),
                        "n_features": Xtr.shape[1], "n_train": len(ytr),
                        "optimizer": opt, "lr": np.nan if lr is None else lr, "run_seed": s,
                        "iters": r.n_iter, "final_train_loss": r.final_loss, "lstar": lstar,
                        "loss_gap": r.final_loss - lstar,
                        "test_auc": roc_auc(r.w, Xte, yte), "test_acc": test_accuracy(r.w, Xte, yte),
                        "time_s": r.elapsed, "grad_evals": r.grad_evals, "loss_evals": r.loss_evals,
                        "status": r.status,
                    }
                    runs.append(row)
                    for it, t, l in r.history:
                        hist.append({"ego": ego, "optimizer": opt, "lr": row["lr"], "run_seed": s,
                                     "iter": it, "time_s": t, "train_loss": l, "lstar": lstar})
        if verbose:
            print(f"ego {ego}: done ({len(optimizers)} optimizers)")
    return pd.DataFrame(runs), pd.DataFrame(hist)


def best_lr_per_method(runs: pd.DataFrame) -> pd.DataFrame:
    """For each (ego, optimizer), pick the step size with the lowest mean final loss."""
    g = runs.groupby(["ego", "optimizer", "lr"], dropna=False)["final_train_loss"].mean().reset_index()
    idx = g.groupby(["ego", "optimizer"])["final_train_loss"].idxmin()
    best = g.loc[idx, ["ego", "optimizer", "lr"]].rename(columns={"lr": "best_lr"})
    out = runs.merge(best, on=["ego", "optimizer"])
    mask = (out["lr"] == out["best_lr"]) | (out["lr"].isna() & out["best_lr"].isna())
    return out[mask].drop(columns=["best_lr"])


def summary_table(runs_best: pd.DataFrame) -> pd.DataFrame:
    """Mean +- sd over seeds per (ego, optimizer), at each method's best step size."""
    agg = runs_best.groupby(["ego", "optimizer"]).agg(
        n_features=("n_features", "first"),
        loss_gap=("loss_gap", "mean"), loss_gap_sd=("loss_gap", "std"),
        test_auc=("test_auc", "mean"), test_auc_sd=("test_auc", "std"),
        time_s=("time_s", "mean"),
    ).reset_index()
    return agg


def rank_table(summary: pd.DataFrame, metric="loss_gap", ascending=True) -> pd.DataFrame:
    """Rank of each optimizer within each ego network (1 = best), plus the average rank."""
    piv = summary.pivot(index="optimizer", columns="ego", values=metric)
    ranks = piv.rank(axis=0, ascending=ascending, method="average")
    ranks["avg_rank"] = ranks.mean(axis=1)
    return ranks.sort_values("avg_rank")
