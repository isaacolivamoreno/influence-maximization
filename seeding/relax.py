"""Continuous relaxation of seeding, solved with first-order methods.

Relax x in {0,1}^n, sum x = k to q in [0,1]^n, sum q = k, and maximize the
multilinear extension of the SAA reach

    F(q) = (1/S) sum_{s,c} size_{s,c} * (1 - prod_{u in c} (1 - q_u)),

the expected reach when each person is seeded independently with prob q_u.
F and its gradient are exact (no simulation noise):

    dF/dq_u = (1/S) sum_s size_{s,c(u)} * prod_{i in c(u), i != u} (1 - q_i).

All methods work on a candidate list (default: everyone) and finish with
top-k rounding. Each returns a history so convergence can be plotted.
"""
from __future__ import annotations

import time

import numpy as np

from .cascade import Scenarios


class Multilinear:
    """F(q) and grad F(q) over a candidate list."""

    def __init__(self, sc: Scenarios, cand=None):
        self.sc = sc
        self.cand = np.arange(sc.n) if cand is None else np.asarray(cand, dtype=np.int64)
        sub = sc.cid[:, self.cand]
        # re-index only the components that contain a candidate
        uniq, inv = np.unique(sub, return_inverse=True)
        self.comp = inv.reshape(sub.shape)          # (S, d) local component ids
        self.w = sc.size[uniq] / sc.S               # weight per local component
        self.nC = len(uniq)
        self.d = len(self.cand)
        self.n_f = 0          # function evaluations
        self.n_g = 0          # gradient evaluations
        # gradient scale at q = 0 (= largest expected component size / S).
        # Step sizes are easiest to tune as  step = eta / gmax.
        self.gmax = float(self.w[self.comp].sum(0).max())

    def _logprod(self, q):
        lq = np.log1p(-np.clip(q, 0.0, 1 - 1e-12))
        return np.bincount(self.comp.ravel(), weights=np.broadcast_to(lq, self.comp.shape).ravel(),
                           minlength=self.nC), lq

    def value(self, q, count=True):
        self.n_f += count
        L, _ = self._logprod(q)
        return float(self.w @ (1 - np.exp(L)))

    def grad(self, q):
        self.n_g += 1
        L, lq = self._logprod(q)
        # prod over the component, excluding u itself
        P_ex = np.exp(L[self.comp] - lq)            # (S, d)
        return (self.w[self.comp] * P_ex).sum(0)

    def value_grad(self, q):
        self.n_f += 1
        self.n_g += 1
        L, lq = self._logprod(q)
        P = np.exp(L)
        g = (self.w[self.comp] * np.exp(L[self.comp] - lq)).sum(0)
        return float(self.w @ (1 - P)), g

    def round_topk(self, q, k):
        return self.cand[np.argsort(-q, kind="stable")[:k]]


def project_capped_simplex(z, k, iters=60):
    """Euclidean projection onto {q in [0,1]^d : sum q = k} by bisection on tau."""
    lo, hi = z.min() - 1.0, z.max()
    for _ in range(iters):
        tau = 0.5 * (lo + hi)
        if np.clip(z - tau, 0, 1).sum() > k:
            lo = tau
        else:
            hi = tau
    return np.clip(z - 0.5 * (lo + hi), 0, 1)


def _start(F, k, q0):
    """Default start is q = 0 (infeasible; the first projection fixes it).
    Pass q0="uniform" for q = k/d. The uniform start is a poor point on these
    graphs: it already "covers" the big components, so their members get tiny
    gradients and the methods drift toward isolated people."""
    if q0 is None:
        return np.zeros(F.d)
    if isinstance(q0, str) and q0 == "uniform":
        return np.full(F.d, k / F.d)
    return np.asarray(q0, float).copy()


def _record(hist, F, q, k, t0, it, val=None):
    hist.append(dict(iter=it, F=F.value(q, count=False) if val is None else val,
                     n_f=F.n_f, n_g=F.n_g, time=time.perf_counter() - t0))


def _finish(F, q, k, hist, t0, name):
    seeds = F.round_topk(q, k)
    qr = np.zeros(F.d); qr[np.argsort(-q, kind="stable")[:k]] = 1
    return dict(method=name, q=q, seeds=seeds, F_relaxed=F.value(q, count=False),
                F_rounded=F.value(qr, count=False), history=hist, time=time.perf_counter() - t0)


def projected_gradient(F, k, step=None, iters=200, q0=None, log_every=1):
    """Projected gradient ascent with a fixed step (default 1 / F.gmax)."""
    step = 1.0 / F.gmax if step is None else step
    t0 = time.perf_counter(); q = _start(F, k, q0); hist = []
    for t in range(iters):
        val, g = F.value_grad(q)
        if t % log_every == 0:
            _record(hist, F, q, k, t0, t, val)
        q = project_capped_simplex(q + step * g, k)
    _record(hist, F, q, k, t0, iters)
    return _finish(F, q, k, hist, t0, "PGD")


def nesterov(F, k, step=None, iters=200, q0=None, log_every=1):
    """Accelerated projected gradient (FISTA-style momentum), step 1/F.gmax by default."""
    step = 1.0 / F.gmax if step is None else step
    t0 = time.perf_counter(); q = _start(F, k, q0); z = q.copy(); tk = 1.0; hist = []
    for t in range(iters):
        val, g = F.value_grad(z)
        if t % log_every == 0:
            _record(hist, F, q, k, t0, t)
        q_new = project_capped_simplex(z + step * g, k)
        t_new = 0.5 * (1 + np.sqrt(1 + 4 * tk * tk))
        z = q_new + ((tk - 1) / t_new) * (q_new - q)
        q, tk = q_new, t_new
    _record(hist, F, q, k, t0, iters)
    return _finish(F, q, k, hist, t0, "Nesterov")


def adam(F, k, step=0.05, iters=200, beta1=0.9, beta2=0.999, eps=1e-8, q0=None,
         tangent=True, log_every=1):
    """Projected Adam (ascent). Per-coordinate scaling, so `step` is in q units.

    tangent=True feeds Adam the gradient minus its mean (its component along
    the plane sum q = k). With the raw gradient every coordinate is positive,
    Adam's per-coordinate normalization makes all steps about equal, and the
    projection then undoes them, so plain Adam barely moves."""
    t0 = time.perf_counter(); q = _start(F, k, q0); m = np.zeros(F.d); v = np.zeros(F.d); hist = []
    for t in range(1, iters + 1):
        val, g = F.value_grad(q)
        if tangent:
            g = g - g.mean()
        if (t - 1) % log_every == 0:
            _record(hist, F, q, k, t0, t - 1, val)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        mh = m / (1 - beta1 ** t); vh = v / (1 - beta2 ** t)
        q = project_capped_simplex(q + step * mh / (np.sqrt(vh) + eps), k)
    _record(hist, F, q, k, t0, iters)
    return _finish(F, q, k, hist, t0, "Adam" if tangent else "Adam (raw grad)")


def frank_wolfe(F, k, iters=100, variant="continuous_greedy", q0=None, log_every=1):
    """Frank-Wolfe. The linear oracle over {q in [0,1]^d, sum q = k} picks the
    top-k gradient coordinates.

    variant="continuous_greedy": start at 0 and add v_t / T each step
      (Calinescu et al.); keeps the (1 - 1/e) guarantee for monotone
      DR-submodular F.
    variant="classic": step 2/(t+2) from a feasible start."""
    t0 = time.perf_counter(); hist = []
    q = np.zeros(F.d) if variant == "continuous_greedy" else _start(F, k, "uniform" if q0 is None else q0)
    for t in range(iters):
        g = F.grad(q)
        if t % log_every == 0:
            _record(hist, F, q, k, t0, t)
        v = np.zeros(F.d); v[np.argpartition(-g, k - 1)[:k]] = 1.0
        if variant == "continuous_greedy":
            q = q + v / iters
        else:
            gam = 2.0 / (t + 2)
            q = (1 - gam) * q + gam * v
    _record(hist, F, q, k, t0, iters)
    return _finish(F, q, k, hist, t0, "Frank-Wolfe" if variant == "classic" else "Continuous greedy")


def spsa_relaxed(F, k, a=None, c=0.1, A=None, alpha=0.602, gamma=0.101, iters=1000,
                 q0=None, seed=None, log_every=10):
    """SPSA on F using only function values (2 per iteration), then project.

    Step sizes follow Spall: a_t = a / (t + 1 + A)^alpha, c_t = c / (t + 1)^gamma.
    Default a = 0.01 / F.gmax (tuned on ego networks at p = 0.02)."""
    rng = np.random.default_rng(seed)
    a = 0.01 / F.gmax if a is None else a
    t0 = time.perf_counter(); q = _start(F, k, q0); hist = []
    A = 0.1 * iters if A is None else A
    for t in range(iters):
        if t % log_every == 0:
            _record(hist, F, q, k, t0, t)
        at = a / (t + 1 + A) ** alpha
        ct = c / (t + 1) ** gamma
        delta = rng.choice([-1.0, 1.0], size=F.d)
        fp = F.value(np.clip(q + ct * delta, 0, 1))
        fm = F.value(np.clip(q - ct * delta, 0, 1))
        ghat = (fp - fm) / (2 * ct) * delta        # 1/delta_i = delta_i for +-1
        q = project_capped_simplex(q + at * ghat, k)
    _record(hist, F, q, k, t0, iters)
    return _finish(F, q, k, hist, t0, "SPSA")
