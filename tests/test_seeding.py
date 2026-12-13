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


# ---- budget (knapsack) mode -------------------------------------------------

def test_budget_ip_picks_cheaper_diverse_mix():
    # one scenario: node 0 (fee 2) and node 1 (fee 1) share a group of 10,
    # node 2 (fee 1) is alone in a group of 6, node 3 (fee 1) in a group of 5.
    # With budget 2 the best buy is {1, 2} (10 + 6), not the expensive node 0
    # (10) and not three people.
    sc = cascade.Scenarios(cid=np.array([[0, 0, 1, 2]]), size=np.array([10.0, 6.0, 5.0]), n=4)
    costs = np.array([2.0, 1.0, 1.0, 1.0])
    r = ip.solve_ip(sc, costs=costs, budget=2, solver="highs", mip_gap=0.0)
    assert sorted(r["seeds"].tolist()) == [1, 2]
    assert r["headcount"] == 2 and r["total_cost"] == pytest.approx(2.0)
    assert r["objective"] == pytest.approx(16.0)
    # a bigger budget buys a bigger lineup, not a truncated one
    r3 = ip.solve_ip(sc, costs=costs, budget=3, solver="highs", mip_gap=0.0)
    assert sorted(r3["seeds"].tolist()) == [1, 2, 3] and r3["objective"] == pytest.approx(21.0)


def test_budget_ip_respects_budget_and_matches_brute_force(net, sc):
    from itertools import combinations
    costs = greedy.tier_costs(net, fees=(5.0, 2.5, 1.0))
    cand = np.arange(12)
    B = 6.0
    best = max(sc.reach(list(c)) for r in range(1, len(cand) + 1) for c in combinations(cand, r)
               if costs[list(c)].sum() <= B + 1e-9)
    r = ip.solve_ip(sc, cand=cand, costs=costs, budget=B, solver="highs", mip_gap=0.0)
    assert costs[r["seeds"]].sum() <= B + 1e-9
    assert r["total_cost"] == pytest.approx(costs[r["seeds"]].sum())
    assert r["headcount"] == len(r["seeds"]) == len(set(r["seeds"].tolist()))
    assert r["objective"] == pytest.approx(best)
    assert r["objective"] == pytest.approx(sc.reach(r["seeds"]))


def test_budget_greedy_and_degree_fit_budget(net, sc):
    costs = greedy.tier_costs(net, fees=(5.0, 2.5, 1.0))
    assert (costs == 5.0).sum() == int(np.ceil(0.1 * net.n))
    assert (costs >= 2.5).sum() == int(np.ceil(0.4 * net.n))
    B = 8.0
    g = greedy.budget_greedy(sc, costs, B)
    d = greedy.budget_degree_seeds(net, costs, B)
    r = ip.solve_ip(sc, costs=costs, budget=B, solver="highs", mip_gap=0.0)
    for seeds in (g["seeds"], d, r["seeds"]):
        assert costs[seeds].sum() <= B + 1e-9
    assert g["objective"] == pytest.approx(sc.reach(g["seeds"]))
    assert r["objective"] >= g["objective"] - 1e-9
    assert r["objective"] >= sc.reach(d) - 1e-9


def test_headcount_cap_in_budget_mode(net, sc):
    # toy: with budget 3 the best buy is {1, 2, 3}; a cap of 2 forces {1, 2}
    toy = cascade.Scenarios(cid=np.array([[0, 0, 1, 2]]), size=np.array([10.0, 6.0, 5.0]), n=4)
    costs4 = np.array([2.0, 1.0, 1.0, 1.0])
    r = ip.solve_ip(toy, costs=costs4, budget=3, max_seeds=2, solver="highs", mip_gap=0.0)
    assert sorted(r["seeds"].tolist()) == [1, 2] and r["headcount"] == 2
    # on the random graph every method obeys both the budget and the cap
    costs = greedy.tier_costs(net, fees=(5.0, 2.5, 1.0))
    B, cap = 12.0, 3
    r = ip.solve_ip(sc, costs=costs, budget=B, max_seeds=cap, solver="highs", mip_gap=0.0)
    g = greedy.budget_greedy(sc, costs, B, max_seeds=cap)
    d = greedy.budget_degree_seeds(net, costs, B, max_seeds=cap)
    for seeds in (r["seeds"], g["seeds"], d):
        assert len(seeds) <= cap and costs[seeds].sum() <= B + 1e-9
    assert r["headcount"] <= cap
    assert r["objective"] >= g["objective"] - 1e-9
    assert r["objective"] >= sc.reach(d) - 1e-9
    uncapped = ip.solve_ip(sc, costs=costs, budget=B, solver="highs", mip_gap=0.0)
    assert uncapped["objective"] >= r["objective"] - 1e-9


def test_cardinality_mode_unchanged_by_budget_option(sc):
    a = ip.solve_ip(sc, K, solver="highs", mip_gap=0.0)
    assert len(a["seeds"]) == K and "headcount" not in a
    with pytest.raises(ValueError):
        ip.solve_ip(sc, costs=np.ones(sc.n))
