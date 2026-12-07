"""Quick tests for the Part 1 code (data, pairs, logistic regression, optimizers, bridge)."""
import numpy as np
import pytest

from src.bridge import edge_probabilities, fit_tie_model, flat_probabilities
from src.config import SEED, derive_seed
from src.data import list_egos, load_combined, load_ego, make_pairs, split_pairs
from src.logreg import TRAIN_OPTIMIZERS, logreg_loss, logreg_loss_grad, roc_auc, train_logreg


def test_seed_derivation_is_deterministic():
    assert derive_seed(1, 2) == derive_seed(1, 2)
    assert derive_seed(1, 2) != derive_seed(2, 1)
    assert SEED == 42


def test_load_combined_and_egos():
    G = load_combined()
    assert G.number_of_nodes() == 4039 and G.number_of_edges() == 88234
    assert list_egos() == [0, 107, 348, 414, 686, 698, 1684, 1912, 3437, 3980]


def test_pairs_balanced_and_valid():
    net = load_ego(3980)
    X, y, pairs, keep = make_pairs(net)
    assert X.shape[0] == len(y) == len(pairs)
    assert abs(y.mean() - 0.5) < 1e-9
    assert np.all(X[:, 0] == 1.0)  # intercept
    edges = {tuple(sorted(e)) for e in net.graph.edges()}
    for (u, v), lab in zip(pairs, y):
        assert (tuple(sorted((u, v))) in edges) == bool(lab == 1)
        assert net.ego not in (u, v)


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(SEED)
    X = np.c_[np.ones(200), rng.integers(0, 2, size=(200, 15)).astype(float)]
    y = rng.integers(0, 2, size=200).astype(float)
    w = rng.normal(size=X.shape[1]) * 0.3
    _, g = logreg_loss_grad(w, X, y)
    h = 1e-6
    fd = np.zeros_like(w)
    for i in range(len(w)):
        e = np.zeros_like(w)
        e[i] = h
        fd[i] = (logreg_loss(w + e, X, y) - logreg_loss(w - e, X, y)) / (2 * h)
    assert np.allclose(g, fd, atol=1e-6)


@pytest.mark.parametrize("opt", TRAIN_OPTIMIZERS)
def test_optimizer_reduces_loss(opt):
    net = load_ego(3980)
    X, y, _, _ = make_pairs(net)
    Xtr, Xte, ytr, yte = split_pairs(X, y)
    r = train_logreg(opt, Xtr, ytr, iters=200)
    assert r.history[-1][2] < r.history[0][2]
    assert r.status == "ok"


def test_bridge_probabilities_in_range():
    net = load_ego(3980)
    res, keep, split = fit_tie_model(net, "lbfgs")
    P = edge_probabilities(net, res.w, keep, scale=0.1)
    assert len(P) == net.graph.number_of_edges()
    vals = np.array(list(P.values()))
    assert np.all(vals > 0) and np.all(vals <= 0.1 + 1e-12)
    flat = flat_probabilities(net.graph, 0.01)
    assert set(flat.values()) == {0.01}
    Xtr, Xte, ytr, yte = split
    assert roc_auc(res.w, Xte, yte) > 0.5
