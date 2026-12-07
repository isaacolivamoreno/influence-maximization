"""Method 3: continuous relaxation (multilinear extension) solved with gradient methods.

Replace the binary seed vector x by probabilities x in [0, 1]^n with sum(x) = k and
seed each person independently with probability x_u. Over the sampled scenarios the
expected reach is the multilinear extension

    F(x) = sum_C w_C * (1 - prod_{u in C} (1 - x_u)),      w_C = |C| / R,

summed over every (scenario, connected component) C. Its gradient has a closed form

    dF/dx_u = sum_{C containing u} w_C * prod_{v in C, v != u} (1 - x_v).

Feasible set: capped simplex  {x : 0 <= x <= 1, sum x = k}.

Optimizers (all maximize F):
  pgd        projected gradient ascent
  nesterov   Nesterov accelerated projected gradient (beyond plain PGD; class topic)
  adam       Adam with projection (beyond class)
  frank_wolfe  Frank-Wolfe / continuous greedy; the linear step is "pick the k largest
             gradient entries"; with step size 1/T it keeps the 1 - 1/e guarantee (beyond class)
  spsa       simultaneous perturbation stochastic approximation, values of F only (class,
             gradient-free)

Then round x to k seeds by taking the top-k entries (``round_topk``), or randomized
rounding (``round_randomized``).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .cascades import Scenarios, ip_form

_EPS = 1e-9


class Multilinear:
    """Value and gradient of the multilinear extension F for a set of scenarios.

    Singleton components are folded into a linear term (see cascades.ip_form), so the
    cost of one evaluation is one sparse matrix-vector product over the non-singleton
    components.
    """

    def __init__(self, scen: Scenarios):
        self.scen = scen
        self.B, self.w, self.cx = ip_form(scen)
        self.BT = self.B.T.tocsr()
        self.n = scen.n
        self.n_value = 0
        self.n_grad = 0

    def _logs(self, x):
        xc = np.clip(x, 0.0, 1.0 - _EPS)
        return xc, np.log1p(-xc)

    def value(self, x: np.ndarray) -> float:
        self.n_value += 1
        xc, l = self._logs(x)
        q = np.exp(self.B @ l)  # prod_{u in C} (1 - x_u)
        return float(self.w @ (1.0 - q) + self.cx @ xc)

    def grad(self, x: np.ndarray) -> np.ndarray:
        self.n_grad += 1
        xc, l = self._logs(x)
        q = np.exp(self.B @ l)
        return (self.BT @ (self.w * q)) / (1.0 - xc) + self.cx

    def value_grad(self, x):
        self.n_grad += 1
        xc, l = self._logs(x)
        q = np.exp(self.B @ l)
        v = float(self.w @ (1.0 - q) + self.cx @ xc)
        return v, (self.BT @ (self.w * q)) / (1.0 - xc) + self.cx


def project_capped_simplex(v: np.ndarray, k: float, tol: float = 1e-12) -> np.ndarray:
    """Euclidean projection of v onto {x : 0 <= x <= 1, sum x = k}.

    The solution has the form x = clip(v - tau, 0, 1); we find tau by bisection on the
    monotone function tau -> sum(clip(v - tau, 0, 1)).
    """
    n = len(v)
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    lo, hi = v.min() - 1.0, v.max()
    for _ in range(200):
        tau = 0.5 * (lo + hi)
        s = np.clip(v - tau, 0.0, 1.0).sum()
        if s > k:
            lo = tau
        else:
            hi = tau
        if hi - lo < tol:
            break
    return np.clip(v - 0.5 * (lo + hi), 0.0, 1.0)


@dataclass
class RelaxResult:
    name: str
    x: np.ndarray
    history: list = field(default_factory=list)  # (iter, value_evals, grad_evals, seconds, F)
    time: float = 0.0
    lr: float = float("nan")

    @property
    def final_value(self) -> float:
        return self.history[-1][-1]


def _project_masked(v, k, mask):
    out = np.zeros_like(v)
    out[mask] = project_capped_simplex(v[mask], k)
    return out


def proj(v, k, mask=None):
    return project_capped_simplex(v, k) if mask is None else _project_masked(v, k, mask)


def _init(n, k, x0):
    return np.full(n, k / n) if x0 is None else project_capped_simplex(np.asarray(x0, float), k)


def _record(hist, fn, it, x, t0, excl):
    t = time.perf_counter()
    v0, g0 = fn.n_value, fn.n_grad
    F = fn.value(x)
    fn.n_value, fn.n_grad = v0, g0  # logging evaluations are not counted
    excl[0] += time.perf_counter() - t
    hist.append((it, fn.n_value, fn.n_grad, time.perf_counter() - t0 - excl[0], F))


def maximize(
    fn: Multilinear,
    k: int,
    method: str,
    lr: float | None = None,
    iters: int = 200,
    seed: int = 0,
    x0=None,
    log_every: int = 1,
    beta: float = 0.9,
    b1: float = 0.9,
    b2: float = 0.999,
    spsa_c: float = 0.05,
    spsa_A: float = 20.0,
    candidates=None,
) -> RelaxResult:
    """Maximize F over the capped simplex with the named method.

    candidates: optional list of node indices allowed to be seeds (e.g. the top 100 by
    degree). All other q_u are fixed at 0, which lowers the dimension of the search.

    lr meaning: step size for pgd / nesterov / adam; gain ``a`` for spsa; unused for
    frank_wolfe (step 2/(t+2) by default; ``lr`` > 0 gives a constant step of lr).
    """
    method = method.lower()
    n = fn.n
    rng = np.random.default_rng(seed)
    x = _init(n, k, x0)
    if candidates is not None:
        mask = np.zeros(n, dtype=bool)
        mask[np.asarray(candidates, dtype=int)] = True
        if mask.sum() < k:
            raise ValueError("need at least k candidates")
        x = np.where(mask, x, 0.0)
        x = _project_masked(x, k, mask)
    else:
        mask = None
    fn.n_value = fn.n_grad = 0
    hist: list = []
    t0 = time.perf_counter()
    excl = [0.0]
    _record(hist, fn, 0, x, t0, excl)
    if lr is None:
        lr = DEFAULT_LR[method]
    m = np.zeros(n)
    v = np.zeros(n)
    y = x.copy()  # Nesterov extrapolation point
    x_prev = x.copy()
    for t in range(1, iters + 1):
        if method == "pgd":
            g = fn.grad(x)
            x = proj(x + lr * g, k, mask)
        elif method == "nesterov":
            g = fn.grad(y)
            x_new = proj(y + lr * g, k, mask)
            y = x_new + (t - 1) / (t + 2) * (x_new - x)
            x = x_new
        elif method == "adam":
            g = fn.grad(x)
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            step = (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + 1e-8)
            x = proj(x + lr * step, k, mask)
        elif method == "frank_wolfe":
            g = fn.grad(x)
            s = np.zeros(n)
            if mask is not None:
                g = np.where(mask, g, -np.inf)
            s[np.argpartition(-g, k - 1)[:k]] = 1.0  # linear maximization oracle: top-k gradient
            gamma = 2.0 / (t + 2) if not lr or lr <= 0 else lr
            x = (1 - gamma) * x + gamma * s
        elif method == "spsa":
            ak = lr / (t + spsa_A) ** 0.602
            ck = spsa_c / t**0.101
            d = rng.choice([-1.0, 1.0], size=n)
            if mask is not None:
                d = np.where(mask, d, 0.0)
            g_hat = (fn.value(x + ck * d) - fn.value(x - ck * d)) / (2 * ck) * d
            x = proj(x + ak * g_hat, k, mask)
        else:
            raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
        if t % log_every == 0 or t == iters:
            _record(hist, fn, t, x, t0, excl)
    return RelaxResult(method, x, hist, time.perf_counter() - t0 - excl[0], lr)


METHODS = ["pgd", "nesterov", "adam", "frank_wolfe", "spsa"]
# Defaults are starting points; the optimizer study (notebook 05, experiment 2) sweeps them.
DEFAULT_LR = {"pgd": 0.05, "nesterov": 0.05, "adam": 0.05, "frank_wolfe": 0.0, "spsa": 2.0}


def round_topk(x: np.ndarray, k: int) -> list[int]:
    """Keep the k largest entries of x as seeds."""
    return [int(i) for i in np.argsort(-x, kind="stable")[:k]]


def round_randomized(x: np.ndarray, k: int, fn: Multilinear, n_draws: int = 200, seed: int = 0):
    """Randomized rounding: draw n_draws index sets with inclusion probabilities x
    (conditioned to exactly k by systematic sampling) and keep the one with the best SAA
    value. Returns (seeds, value)."""
    from .cascades import reach

    rng = np.random.default_rng(seed)
    best, best_v = None, -np.inf
    cum = np.cumsum(x)
    for _ in range(n_draws):
        u = rng.random()
        pts = u + np.arange(k)
        idx = np.searchsorted(cum, pts, side="right")
        idx = np.clip(idx, 0, len(x) - 1)
        s = sorted(set(int(i) for i in idx))
        if len(s) < k:  # fill with largest remaining x
            for i in np.argsort(-x):
                if int(i) not in s:
                    s.append(int(i))
                if len(s) == k:
                    break
        val = reach(s, fn.scen)
        if val > best_v:
            best, best_v = s, val
    return best, best_v
