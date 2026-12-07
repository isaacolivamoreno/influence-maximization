"""Plotting helpers (Part 1: EDA, training optimizer comparison, bridge probabilities)."""
from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd

# no forced backend: notebooks use the inline backend
import matplotlib.pyplot as plt  # noqa: E402

OPT_COLORS = {
    "gd": "#1f77b4", "sgd": "#aec7e8", "momentum": "#2ca02c", "nesterov": "#98df8a",
    "adagrad": "#9467bd", "rmsprop": "#c5b0d5", "adam": "#d62728", "lbfgs": "#000000",
    "spsa": "#ff7f0e",
}


def plot_loss_curves(hist: pd.DataFrame, ego: int, x: str = "iter", path=None, title=None):
    """Loss gap L - L* vs iterations (or time) for one ego network, one line per optimizer
    (median over seeds), at each optimizer's best step size."""
    h = hist[hist["ego"] == ego].copy()
    h["gap"] = np.maximum(h["train_loss"] - h["lstar"], 1e-12)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for opt, g in h.groupby("optimizer"):
        med = g.groupby(x)["gap"].median()
        ax.plot(med.index, med.values, label=opt, color=OPT_COLORS.get(opt), lw=1.6)
    ax.set_yscale("log")
    if x == "time_s":
        ax.set_xscale("log")
    ax.set_xlabel("iteration" if x == "iter" else "wall-clock seconds")
    ax.set_ylabel("training loss gap  L - L*")
    ax.set_title(title or f"Ego network {ego}: convergence of the training optimizers")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_step_sensitivity(runs: pd.DataFrame, path=None):
    """Final loss gap vs step size, median over seeds, one panel per ego network."""
    egos = sorted(runs["ego"].unique())
    ncol = 5
    nrow = int(np.ceil(len(egos) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.0 * nrow), squeeze=False)
    g = runs[runs["optimizer"] != "lbfgs"].groupby(["ego", "optimizer", "lr"])["loss_gap"].median().reset_index()
    for ax, ego in zip(axes.flat, egos):
        sub = g[g["ego"] == ego]
        for opt, gg in sub.groupby("optimizer"):
            ax.plot(gg["lr"], np.maximum(gg["loss_gap"], 1e-12), marker="o", ms=3,
                    label=opt, color=OPT_COLORS.get(opt))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"ego {ego}", fontsize=9)
        ax.grid(alpha=0.3, which="both")
    for ax in axes.flat[len(egos):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("step size")
    for row in axes:
        row[0].set_ylabel("final loss gap")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=8, fontsize=8)
    fig.suptitle("Step-size sensitivity of each training optimizer")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_spsa_gap_vs_features(summary: pd.DataFrame, path=None):
    """Loss gap (and test AUC gap to L-BFGS) vs number of feature columns, SPSA vs others."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ref = summary[summary["optimizer"] == "lbfgs"].set_index("ego")["test_auc"]
    for opt, g in summary.groupby("optimizer"):
        g = g.sort_values("n_features")
        axes[0].plot(g["n_features"], np.maximum(g["loss_gap"], 1e-12), marker="o", label=opt,
                     color=OPT_COLORS.get(opt), lw=2.2 if opt == "spsa" else 1.0,
                     alpha=1.0 if opt == "spsa" else 0.6)
        auc_gap = ref.loc[g["ego"]].values - g["test_auc"].values
        axes[1].plot(g["n_features"], auc_gap, marker="o", label=opt, color=OPT_COLORS.get(opt),
                     lw=2.2 if opt == "spsa" else 1.0, alpha=1.0 if opt == "spsa" else 0.6)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("final training loss gap  L - L*")
    axes[1].set_ylabel("test AUC gap to L-BFGS")
    for ax in axes:
        ax.set_xlabel("number of model columns (intercept + shared profile features)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle("Does SPSA fall behind as the number of features grows?")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig
