"""Build the bridge hand-off files for Person 2 (p_uv per ego network per optimizer).

    python scripts/run_bridge.py            # uses best step sizes from results/part1
    python scripts/run_bridge.py --scale 0.05

Writes
  data/processed/bridge_p_uv_ego<ego>.csv.gz  wide format per ego: u, v, p_<optimizer>...
  results/part1/bridge_optimizer_comparison.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.bridge import DEFAULT_SCALE  # noqa: E402
from src.bridge_handoff import compare_probabilities, compute_bridge  # noqa: E402
from src.config import SEED  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=float, default=DEFAULT_SCALE)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--runs", type=Path, default=REPO / "results" / "part1" / "part1_runs.csv")
    args = ap.parse_args(argv)

    best = {}
    if args.runs.exists():
        runs = pd.read_csv(args.runs)
        g = runs.groupby(["ego", "optimizer", "lr"], dropna=False)["final_train_loss"].mean().reset_index()
        idx = g.groupby(["ego", "optimizer"])["final_train_loss"].idxmin()
        for _, r in g.loc[idx].iterrows():
            best[(int(r["ego"]), r["optimizer"])] = r["lr"]
    df = compute_bridge(best_lr=best or None, iters=args.iters, scale=args.scale, base_seed=args.seed)
    out = REPO / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    for ego, g in df.groupby("ego"):
        wide = g.pivot_table(index=["u", "v"], columns="optimizer", values="p_uv").reset_index()
        wide.columns = ["u", "v"] + [f"p_{c}" for c in wide.columns[2:]]
        wide.round(8).to_csv(out / f"bridge_p_uv_ego{ego}.csv.gz", index=False)
    comp = compare_probabilities(df)
    (REPO / "results" / "part1").mkdir(parents=True, exist_ok=True)
    comp.to_csv(REPO / "results" / "part1" / "bridge_optimizer_comparison.csv", index=False)
    print(comp.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
