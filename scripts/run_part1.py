"""Run the Part 1 optimizer comparison (logistic regression, 9 optimizers, 10 ego networks).

    python scripts/run_part1.py                       # full grid, seed 42
    python scripts/run_part1.py --egos 0 3980 --iters 100 --seeds 1   # quick check

Writes results/part1/part1_runs.csv (one row per run) and results/part1/part1_history.csv
(loss curves), plus figures.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.config import SEED, set_global_seed  # noqa: E402
from src.data import list_egos  # noqa: E402
from src.experiments_part1 import best_lr_per_method, rank_table, run_grid, summary_table  # noqa: E402
from src.plots import plot_loss_curves, plot_spsa_gap_vs_features, plot_step_sensitivity  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--egos", type=int, nargs="*", default=None, help="ego ids (default: all 10)")
    ap.add_argument("--lrs", type=float, nargs="*", default=[1e-3, 1e-2, 1e-1, 1.0])
    ap.add_argument("--seeds", type=int, default=3, help="number of random runs per setting")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "part1")
    args = ap.parse_args(argv)
    set_global_seed(args.seed)
    egos = args.egos or list_egos()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    runs, hist = run_grid(egos, lrs=args.lrs, seeds=tuple(range(args.seeds)), iters=args.iters,
                          base_seed=args.seed)
    runs.to_csv(args.out / "part1_runs.csv", index=False)
    hist.to_csv(args.out / "part1_history.csv", index=False)
    best = best_lr_per_method(runs)
    summ = summary_table(best)
    summ.to_csv(args.out / "part1_summary_best_lr.csv", index=False)
    rank_table(summ, "loss_gap").to_csv(args.out / "part1_ranks_loss_gap.csv")
    rank_table(summ, "test_auc", ascending=False).to_csv(args.out / "part1_ranks_test_auc.csv")
    plot_step_sensitivity(runs, args.out / "fig_step_size_sensitivity.png")
    plot_spsa_gap_vs_features(summ, args.out / "fig_spsa_gap_vs_features.png")
    # loss curves at each method's best lr
    keys = best[["ego", "optimizer", "lr"]].drop_duplicates()
    hb = hist.merge(keys, on=["ego", "optimizer", "lr"], how="inner")
    hb2 = hist[hist["optimizer"] == "lbfgs"]
    import pandas as pd
    hb = pd.concat([hb[hb["optimizer"] != "lbfgs"], hb2]).drop_duplicates()
    for ego in egos:
        plot_loss_curves(hb, ego, "iter", args.out / f"fig_loss_vs_iter_ego{ego}.png")
        plot_loss_curves(hb, ego, "time_s", args.out / f"fig_loss_vs_time_ego{ego}.png")
    print(f"finished in {time.perf_counter() - t0:.1f} s; outputs in {args.out}")


if __name__ == "__main__":
    main()
