"""Part 1: L2-regularized logistic regression tie-strength model and 9 training optimizers.

Model (group guide, Step 3). For a pair (u, v), x_uv = [1, feats[u] * feats[v]] and
p = sigmoid(w . x_uv). The training problem is convex:

    L(w) = (1/n) sum_i [ log(1 + exp(z_i)) - y_i z_i ] + (lam/2) ||w||^2 ,  z = X w
    grad L(w) = (1/n) X^T (sigmoid(z) - y) + lam w

Optimizers (same budget of iterations, full training loss logged every ``log_every``
iterations with logging time excluded from the clock):
  gd, sgd (minibatch), momentum, nesterov, adagrad, rmsprop   (class / runner-up methods)
  adam, lbfgs (scipy L-BFGS-B), spsa (gradient-free)           (beyond class)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .config import SEED

TRAIN_OPTIMIZERS = ["gd", "sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "lbfgs", "spsa"]
# Default step size per method (SPSA: gain a). L-BFGS has a line search, no step size.
DEFAULT_LR = {"gd": 1.0, "sgd": 0.5, "momentum": 0.2, "nesterov": 0.2, "adagrad": 0.5,
              "rmsprop": 0.01, "adam": 0.05, "lbfgs": float("nan"), "spsa": 1.0}


def logreg_loss(w, X, y, lam=1e-3) -> float:
    z = X @ w
    return float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * lam * w @ w)


def logreg_loss_grad(w, X, y, lam=1e-3):
    z = X @ w
    l = np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * lam * w @ w
    g = X.T @ (expit(z) - y) / len(y) + lam * w
    return float(l), g


def roc_auc(w, X, y) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, X @ w))


def test_accuracy(w, X, y) -> float:
    return float(np.mean((expit(X @ w) >= 0.5) == (y == 1)))


@dataclass
class TrainResult:
    name: str
    w: np.ndarray
    history: list = field(default_factory=list)  # (iter, elapsed_s, full_train_loss)
    n_iter: int = 0
    elapsed: float = 0.0
    grad_evals: int = 0
    loss_evals: int = 0
    status: str = "ok"
    lr: float = float("nan")

    @property
    def final_loss(self) -> float:
        return self.history[-1][2]


class _Clock:
    def __init__(self):
        self.t0 = time.perf_counter()
        self.excluded = 0.0

    def elapsed(self):
        return time.perf_counter() - self.t0 - self.excluded


def _log(hist, clock, it, w, X, y, lam):
    t = time.perf_counter()
    l = logreg_loss(w, X, y, lam)
    clock.excluded += time.perf_counter() - t
    hist.append((int(it), clock.elapsed(), l))


def train_logreg(name, X, y, lr=None, iters=300, batch=256, lam=1e-3, seed=SEED, log_every=10,
                 beta=0.9, rho=0.9, b1=0.9, b2=0.999, eps=1e-8, spsa_c=0.1, spsa_A=50.0) -> TrainResult:
    name = name.lower()
    if name not in TRAIN_OPTIMIZERS:
        raise ValueError(f"unknown optimizer {name!r}; choose from {TRAIN_OPTIMIZERS}")
    if lr is None:
        lr = DEFAULT_LR[name]
    rng = np.random.default_rng(seed)
    w = np.zeros(X.shape[1])
    res = TrainResult(name=name, w=w, lr=lr)
    clock = _Clock()
    _log(res.history, clock, 0, w, X, y, lam)

    if name == "lbfgs":
        counter = {"it": 0}

        def cb(xk):
            counter["it"] += 1
            if counter["it"] % log_every == 0:
                _log(res.history, clock, counter["it"], xk, X, y, lam)

        out = minimize(logreg_loss_grad, w, args=(X, y, lam), jac=True, method="L-BFGS-B",
                       callback=cb, options={"maxiter": iters})
        res.w = out.x
        res.n_iter = int(out.nit)
        res.grad_evals = int(out.njev)
        res.status = "ok" if out.success else f"scipy: {out.message}"
        _log(res.history, clock, res.n_iter, res.w, X, y, lam)
    elif name == "spsa":
        f = lambda ww: logreg_loss(ww, X, y, lam)
        for k in range(1, iters + 1):
            ak = lr / (k + spsa_A) ** 0.602
            ck = spsa_c / k**0.101
            d = rng.choice([-1.0, 1.0], size=w.size)
            g_hat = (f(w + ck * d) - f(w - ck * d)) / (2 * ck) * d
            res.loss_evals += 2
            w = w - ak * g_hat
            if not np.all(np.isfinite(w)):
                res.status = "diverged"
                break
            if k % log_every == 0 or k == iters:
                _log(res.history, clock, k, w, X, y, lam)
        res.w, res.n_iter = w, k
    else:
        v = np.zeros_like(w)
        m = np.zeros_like(w)
        n = len(y)
        for t in range(1, iters + 1):
            if name == "gd" or batch is None or batch >= n:
                Xb, yb = X, y
            else:
                idx = rng.choice(n, size=batch, replace=False)
                Xb, yb = X[idx], y[idx]
            if name == "nesterov":  # gradient at the look-ahead point
                _, g = logreg_loss_grad(w - lr * beta * v, Xb, yb, lam)
            else:
                _, g = logreg_loss_grad(w, Xb, yb, lam)
            res.grad_evals += 1
            if name in ("gd", "sgd"):
                w = w - lr * g
            elif name in ("momentum", "nesterov"):
                v = beta * v + g
                w = w - lr * v
            elif name == "adagrad":
                v = v + g * g
                w = w - lr * g / (np.sqrt(v) + eps)
            elif name == "rmsprop":
                v = rho * v + (1 - rho) * g * g
                w = w - lr * g / (np.sqrt(v) + eps)
            elif name == "adam":
                m = b1 * m + (1 - b1) * g
                v = b2 * v + (1 - b2) * g * g
                w = w - lr * (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + eps)
            if not np.all(np.isfinite(w)):
                res.status = "diverged"
                break
            if t % log_every == 0 or t == iters:
                _log(res.history, clock, t, w, X, y, lam)
        res.w, res.n_iter = w, t
    res.elapsed = clock.elapsed()
    return res
