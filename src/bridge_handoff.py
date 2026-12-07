"""Bridge hand-off: p_uv for every friendship, every ego network and every Part 1 optimizer.

For each ego network and each optimizer we refit the logistic regression tie model on
the same pairs / split as in notebook 03, at that optimizer's best step size, and turn
it into edge probabilities p_uv = s * sigmoid(w . x_uv). Person 2 reads the saved files
to sample cascade scenarios with learned pass-on probabilities.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .bridge import DEFAULT_SCALE, edge_probabilities
from .config import SEED, derive_seed
from .data import list_egos, load_ego, make_pairs, split_pairs
from .logreg import TRAIN_OPTIMIZERS, train_logreg


def compute_bridge(egos=None, optimizers=TRAIN_OPTIMIZERS, best_lr: dict | None = None,
                   iters: int = 300, scale: float = DEFAULT_SCALE, base_seed: int = SEED):
    """Return a long DataFrame with columns ego, optimizer, u, v, p_uv."""
    egos = egos or list_egos()
    rows = []
    for ego in egos:
        net = load_ego(ego)
        X, y, pairs, keep = make_pairs(net, seed=derive_seed(10, ego, base=base_seed))
        Xtr, Xte, ytr, yte = split_pairs(X, y, seed=derive_seed(11, ego, base=base_seed))
        for opt in optimizers:
            lr = None if best_lr is None else best_lr.get((ego, opt))
            if lr is not None and np.isnan(lr):
                lr = None
            r = train_logreg(opt, Xtr, ytr, lr=lr, iters=iters,
                             seed=derive_seed(12, ego, base=base_seed))
            P = edge_probabilities(net, r.w, keep, scale=scale)
            for (u, v), p in P.items():
                rows.append((ego, opt, u, v, p))
    return pd.DataFrame(rows, columns=["ego", "optimizer", "u", "v", "p_uv"])


def compare_probabilities(df: pd.DataFrame, reference: str = "lbfgs") -> pd.DataFrame:
    """How different are the edge probabilities across optimizers?

    For each (ego, optimizer): Spearman and Pearson correlation with the reference
    optimizer's p_uv, mean absolute relative difference, and the overlap of the top 10%
    highest-probability edges.
    """
    from scipy.stats import pearsonr, spearmanr

    out = []
    for ego, g in df.groupby("ego"):
        piv = g.pivot_table(index=["u", "v"], columns="optimizer", values="p_uv")
        ref = piv[reference]
        top_n = max(1, int(round(0.1 * len(piv))))
        ref_top = set(ref.nlargest(top_n).index)
        for opt in piv.columns:
            x = piv[opt]
            out.append({
                "ego": ego, "optimizer": opt, "n_edges": len(piv),
                "mean_p": float(x.mean()),
                "spearman_vs_" + reference: float(spearmanr(x, ref).correlation),
                "pearson_vs_" + reference: float(pearsonr(x, ref).correlation),
                "mean_abs_rel_diff": float(np.mean(np.abs(x - ref) / ref)),
                "top10pct_overlap": len(set(x.nlargest(top_n).index) & ref_top) / top_n,
            })
    return pd.DataFrame(out)
