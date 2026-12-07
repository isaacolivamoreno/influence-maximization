"""Evaluation of seed sets: in-sample SAA value, out-of-sample reach on fresh cascades
with a 95% confidence interval, runtime, IP optimality gap and seed overlap."""
from __future__ import annotations

import numpy as np

from .cascades import Scenarios, reach, reach_per_scenario


def out_of_sample(seeds_idx, fresh: Scenarios) -> dict:
    """Mean reach over fresh scenarios, standard error and 95% CI (normal approx.)."""
    r = reach_per_scenario(seeds_idx, fresh)
    mean = float(r.mean())
    se = float(r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 1 else float("nan")
    return {"oos_mean": mean, "oos_se": se, "oos_lo": mean - 1.96 * se, "oos_hi": mean + 1.96 * se}


def summarize(seeds_idx, train: Scenarios, fresh: Scenarios) -> dict:
    out = {"in_sample": reach(seeds_idx, train)}
    out.update(out_of_sample(seeds_idx, fresh))
    return out


def overlap(a, b) -> float:
    """Fraction of shared seeds: |A and B| / max(|A|, |B|)."""
    a, b = set(a), set(b)
    return len(a & b) / max(len(a), len(b)) if a or b else float("nan")


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a or b else float("nan")
