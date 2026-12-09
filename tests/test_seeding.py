"""Quick tests for the Part 2 seeding code on a small random graph (no SNAP data needed)."""
import networkx as nx
import numpy as np
import pytest

from seeding import cascade, greedy, ip, relax
from seeding.data import _build

K = 4


@pytest.fixture(scope="module")
def net():
    G = nx.gnm_random_graph(60, 150, seed=42)
    return _build("toy", list(G.nodes), list(G.edges))


@pytest.fixture(scope="module")
def sc(net):
    p = np.random.default_rng(42).uniform(0.05, 0.3, net.m)
    return cascade.sample_scenarios(net, p, 40, seed=42)


def test_reach_matches_per_scenario(sc):
    seeds = [0, 5, 9]
    assert sc.reach(seeds) == pytest.approx(sc.reach_per_scenario(seeds).mean())
    # a seed set reaches at least itself in every scenario
    assert (sc.reach_per_scenario(seeds) >= len(seeds)).all()


def test_live_edge_matches_explicit_cascade(net):
    p = 0.15
    sc = cascade.sample_scenarios(net, p, 3000, seed=1)
    rng = np.random.default_rng(2)
    ic = np.mean([cascade.simulate_ic(net, p, [0, 1], rng) for _ in range(3000)])
    assert sc.reach([0, 1]) == pytest.approx(ic, rel=0.05)


def test_celf_equals_greedy(sc):
    g, c = greedy.greedy(sc, K), greedy.celf(sc, K)
    assert set(g["seeds"]) == set(c["seeds"])
    assert c["objective"] == pytest.approx(g["objective"])
    assert c["evals"] <= g["evals"]


def test_ip_is_exact_and_beats_greedy(sc):
    r = ip.solve_ip(sc, K, solver="highs", mip_gap=0.0)
    # the compressed model's objective is the true SAA reach of its seeds
    assert r["objective"] == pytest.approx(sc.reach(r["seeds"]))
    assert r["objective"] >= greedy.celf(sc, K)["objective"] - 1e-9
    lp = ip.solve_ip(sc, K, solver="highs", relax=True)
    assert lp["objective"] >= r["objective"] - 1e-6
    assert r["n_y"] <= r["component_only_nnz"]


def test_brute_force_optimum_on_tiny_candidate_list(sc):
    from itertools import combinations
    cand = np.arange(10)
    best = max(sc.reach(c) for c in combinations(cand, 3))
    r = ip.solve_ip(sc, 3, cand=cand, solver="highs", mip_gap=0.0)
    assert r["objective"] == pytest.approx(best)


def test_multilinear_gradient_and_rounding(sc):
    F = relax.Multilinear(sc)
    q = np.random.default_rng(0).uniform(0, 0.5, F.d)
    g = F.grad(q)
    h = 1e-6
    for u in [0, 7, 33]:
        e = np.zeros(F.d); e[u] = h
        assert (F.value(q + e) - F.value(q - e)) / (2 * h) == pytest.approx(g[u], rel=1e-4)
    # at a 0/1 point, F equals the SAA reach of the chosen set
    x = np.zeros(F.d); x[[1, 2, 3]] = 1
    assert F.value(x) == pytest.approx(sc.reach([1, 2, 3]))
    r = relax.nesterov(F, K, iters=100)
    assert len(set(r["seeds"])) == K


def test_capped_simplex_projection():
    z = np.random.default_rng(0).normal(size=50)
    q = relax.project_capped_simplex(z, 5)
    assert q.sum() == pytest.approx(5, abs=1e-6)
    assert (q >= 0).all() and (q <= 1).all()
