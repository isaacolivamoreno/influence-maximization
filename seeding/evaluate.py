"""Scoring seed sets on held-out scenarios and saving results."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from .cascade import Scenarios


def score(seeds, train: Scenarios, test: Scenarios) -> dict:
    mean, half = test.reach_ci(seeds)
    return dict(in_sample=train.reach(seeds), out_of_sample=mean, oos_ci95=half)


def overlap(a, b) -> int:
    return len(set(map(int, a)) & set(map(int, b)))


def save_table(df: pd.DataFrame, name: str):
    path = config.RESULTS / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


def save_seeds(seed_sets: dict, name: str, nodes=None):
    """Save seed sets as original SNAP ids (when `nodes` is given)."""
    def conv(v):
        if isinstance(v, dict):
            return {k: conv(x) for k, x in v.items()}
        v = np.atleast_1d(np.asarray(v))
        return [int(nodes[i]) for i in v] if nodes is not None else [int(i) for i in v]
    out = conv(seed_sets)
    path = config.RESULTS / f"{name}.json"
    path.write_text(json.dumps(out, indent=1))
    return path
