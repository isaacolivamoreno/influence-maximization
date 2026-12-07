"""Method 2: greedy and lazy greedy (CELF) for the SAA objective.

Greedy adds seeds one at a time, each time the person with the largest marginal gain
in average reach. Average reach over live-edge scenarios is monotone and submodular,
so greedy is guaranteed to reach at least (1 - 1/e) ~ 63% of the optimum for k seeds.

CELF (cost-effective lazy forward selection, Leskovec et al. 2007) uses submodularity:
marginal gains never increase as seeds are added, so a previously computed gain is an
upper bound on the current gain. Keep candidates in a max-heap by their last computed
gain and only recompute the top candidate; if it is still on top, it is the best.
CELF returns the same seeds as greedy (up to ties) with far fewer gain evaluations.
"""
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass

import numpy as np

from .cascades import Scenarios, reach


@dataclass
class GreedyResult:
    seeds: list
    value: float
    time: float
    gain_evals: int
    method: str
    curve: list  # SAA value after 1, 2, ..., k seeds


class _GainOracle:
    """Marginal-gain computations on aggregated components, with a covered mask."""

    def __init__(self, scen: Scenarios):
        self.A, self.w = scen.aggregated()  # rows = all (scenario, component), incl. singletons
        self.AT = self.A.T.tocsr()
        self.covered = np.zeros(self.A.shape[0], dtype=bool)
        self.evals = 0

    def gains(self, candidates=None) -> np.ndarray:
        """Marginal gain of adding each node to the current seed set."""
        self.evals += 1
        unc = np.where(self.covered, 0.0, self.w)
        return self.AT @ unc

    def gain_of(self, i: int) -> float:
        self.evals += 1
        rows = self.AT.indices[self.AT.indptr[i]:self.AT.indptr[i + 1]]
        m = ~self.covered[rows]
        return float(self.w[rows[m]].sum())

    def add(self, i: int) -> None:
        rows = self.AT.indices[self.AT.indptr[i]:self.AT.indptr[i + 1]]
        self.covered[rows] = True


def greedy(scen: Scenarios, k: int) -> GreedyResult:
    """Plain greedy: recompute all marginal gains at every step."""
    t0 = time.perf_counter()
    orc = _GainOracle(scen)
    seeds, curve = [], []
    val = 0.0
    for _ in range(k):
        g = orc.gains()
        if seeds:
            g[seeds] = -np.inf
        best = int(np.argmax(g))
        seeds.append(best)
        orc.add(best)
        val += float(g[best])
        curve.append(val)
    return GreedyResult(seeds, reach(seeds, scen), time.perf_counter() - t0, orc.evals, "greedy", curve)


def celf(scen: Scenarios, k: int) -> GreedyResult:
    """Lazy greedy (CELF). Same result as greedy, fewer gain evaluations."""
    t0 = time.perf_counter()
    orc = _GainOracle(scen)
    g0 = orc.gains()
    heap = [(-float(g0[i]), i, 0) for i in range(scen.n)]
    heapq.heapify(heap)
    seeds, curve = [], []
    val = 0.0
    step = 0
    while len(seeds) < k:
        neg_g, i, last = heapq.heappop(heap)
        if last == step:  # gain is up to date and the largest: pick it
            seeds.append(i)
            orc.add(i)
            val += -neg_g
            curve.append(val)
            step += 1
        else:  # recompute and push back
            heapq.heappush(heap, (-orc.gain_of(i), i, step))
    return GreedyResult(seeds, reach(seeds, scen), time.perf_counter() - t0, orc.evals, "celf", curve)
