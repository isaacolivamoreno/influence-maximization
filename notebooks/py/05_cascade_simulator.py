# %% [markdown]
# # 05. Cascade simulator and SAA scenarios (Part 2, Person 2)
#
# This notebook builds the spread model that every seeding method in 06 to 08 optimizes.
#
# * **Independent cascade (IC).** A newly reached person passes the message to each friend once, with probability $p_{uv}$.
# * **Live-edge view.** On an undirected graph, IC is the same as keeping each edge with probability $p_{uv}$ and letting a seed reach its whole live connected component. One draw of live edges is a **scenario**.
# * **SAA.** Seeds are chosen to maximize average reach over $S$ training scenarios and are always scored on $S_{test}$ **fresh** scenarios.
#
# **Pass-on probabilities.** The ego networks use Part 1's learned $p_{uv} = s\cdot\sigma(w^\top x_{uv})$ from the bridge files `data/processed/bridge_p_uv_ego<ID>.csv.gz`. The reference model is the one trained with L-BFGS (`config.P_SOURCE = "lbfgs"`), which had the lowest training loss. Notebook 09 swaps in the other 8 optimizers. Setting `P_SOURCE = None` switches back to a flat `P_FLAT` on every edge, the placeholder used before Part 1 was done. The combined graph has no learned probabilities and always uses the flat `P_FLAT_COMBINED`.

# %%
import sys, time
sys.path.insert(0, "..")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from seeding import config, data, probs, cascade, greedy, evaluate

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
print("p source:", config.P_SOURCE, "| flat p:", config.P_FLAT, "| k =", config.K,
      "| S_train =", config.S_TRAIN, "| S_test =", config.S_TEST)

# %% [markdown]
# ## 1. Load the data
# The 10 ego networks are built from `<ego>.edges` and `<ego>.feat` with the ego **left out** (`config.INCLUDE_EGO = False`): the ego is friends with everyone in its own network, so seeding it would reach everybody and make the problem trivial. The combined graph (4,039 people) is used as a larger scale test.

# %%
egos = data.load_all_egos()
combined = data.load_combined()
stats = pd.DataFrame([data.graph_stats(n) for n in egos.values()] + [data.graph_stats(combined)])
evaluate.save_table(stats, "graph_stats")
stats

# %% [markdown]
# ## 2. Learned pass-on probabilities
# `probs.get_probs(net)` returns one probability per edge, in the same order as `net.edges`. Every friendship in every ego network has a learned p. The first cell summarizes them. The second writes a fake `u,v,p` file in reversed pair order, reads it back, and deletes it, which checks the loader end to end.

# %%
rows = []
for eid, net in egos.items():
    p = probs.get_probs(net)
    rows.append(dict(network=net.name, edges=net.m, p_mean=p.mean(), p_min=p.min(), p_median=np.median(p), p_max=p.max()))
p_summary = pd.DataFrame(rows); evaluate.save_table(p_summary, "05_learned_p_summary")
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.boxplot([probs.get_probs(n) for n in egos.values()], tick_labels=[n.name for n in egos.values()], showfliers=False)
ax.axhline(config.P_FLAT, color="grey", ls="--", lw=1, label=f"flat placeholder p = {config.P_FLAT}")
ax.set_ylabel("p_uv"); ax.set_title(f"Learned pass-on probabilities ({config.P_SOURCE})"); ax.legend(fontsize=8)
ax.tick_params(axis="x", labelsize=8); fig.tight_layout(); fig.savefig(config.FIGURES / "05_learned_p.png")
p_summary.round(4)

# %%
net = egos[0]
rng = np.random.default_rng(0)
fake = pd.DataFrame({"u": net.nodes[net.edges[:, 1]], "v": net.nodes[net.edges[:, 0]],   # reversed order on purpose
                     "p": 0.1 / (1 + np.exp(-rng.normal(size=net.m)))})                  # s * sigmoid(w.x)
demo_dir = config.P_UV_DIR / "_loader_test"; demo_dir.mkdir(parents=True, exist_ok=True)
fake.to_csv(demo_dir / "ego0.csv", index=False)
p_loaded = probs.load_probs(net, "_loader_test")
assert np.allclose(np.sort(p_loaded), np.sort(fake.p))
(demo_dir / "ego0.csv").unlink(); demo_dir.rmdir()
print("loader OK:", p_loaded[:5].round(4), "| flat:", probs.get_probs(net, "flat")[:5])

# %% [markdown]
# ## 3. Check: live-edge scenarios match an explicit IC simulation
# Same seeds (top 10 by degree), 5,000 explicit breadth-first cascades vs 5,000 live-edge scenarios. The two means should agree within their confidence intervals.

# %%
for eid in [0, 3437]:
    net = egos[eid]; p = probs.get_probs(net); seeds = greedy.degree_seeds(net, config.K)
    t = time.perf_counter()
    ic = np.array([cascade.simulate_ic(net, p, seeds, rng=i) for i in range(5000)])
    t_ic = time.perf_counter() - t
    t = time.perf_counter()
    sc = cascade.sample_scenarios(net, p, 5000, seed=1)
    t_le = time.perf_counter() - t
    le = sc.reach_per_scenario(seeds)
    print(f"ego{eid}: explicit IC {ic.mean():.2f} ± {1.96*ic.std()/np.sqrt(len(ic)):.2f} ({t_ic:.1f}s)  |  "
          f"live-edge {le.mean():.2f} ± {1.96*le.std()/np.sqrt(len(le)):.2f} ({t_le:.2f}s for all scenarios)")

# %% [markdown]
# ## 4. How reach depends on the level of p
# Reach of the top-10-degree seeds as a share of each network, for several flat p, with the learned p (marked ×) at its mean. Above about p = 0.05, the bigger and denser networks (107, 1912, 1684) are mostly one large cascade. Most of the remaining choice is then about the small pieces outside it. The learned p have a mean of about 0.057, so they sit in that regime. Flat p = 0.02 (`config.P_FLAT`) was the placeholder. The combined graph is denser overall and uses `config.P_FLAT_COMBINED = 0.01`.

# %%
ps = [0.005, 0.01, 0.02, 0.03, 0.05, 0.1]
rows = []
for eid, net in egos.items():
    seeds = greedy.degree_seeds(net, config.K)
    for p in ps:
        sc = cascade.sample_scenarios(net, p, 200, seed=2)
        rows.append(dict(network=net.name, p=p, reach=sc.reach(seeds), share=sc.reach(seeds) / net.n))
reach_p = pd.DataFrame(rows)
evaluate.save_table(reach_p, "05_reach_vs_p")
fig, ax = plt.subplots(figsize=(7, 4))
for name, g in reach_p.groupby("network", sort=False):
    ax.plot(g.p, g.share, marker="o", ms=3, label=name)
ax.axvline(config.P_FLAT, color="grey", ls="--", lw=1)
for eid, net in egos.items():
    pl = probs.get_probs(net); scl = cascade.sample_scenarios(net, pl, 200, seed=2)
    ax.scatter([pl.mean()], [scl.reach(greedy.degree_seeds(net, config.K)) / net.n], marker="x", color="k", s=18, zorder=3)
ax.set_xscale("log"); ax.set_xlabel("flat pass-on probability p"); ax.set_ylabel("share of network reached")
ax.set_title(f"Top-{config.K}-degree seeds: reach vs p (ego left out)")
ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(config.FIGURES / "05_reach_vs_p.png")

# %% [markdown]
# ## 5. What a scenario looks like
# Under the learned p, each scenario has one large live component plus many tiny ones. On the combined graph at p = 0.01, most people sit in tiny components. This is why one $y$ variable per (scenario, component) is so much smaller than one per (scenario, person), and why components with a single candidate need no $y$ at all (notebook 06).

# %%
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, net, p in [(axes[0], egos[107], probs.get_probs(egos[107])), (axes[1], combined, config.P_FLAT_COMBINED)]:
    sc = cascade.sample_scenarios(net, p, 200, seed=3)
    sizes = sc.size
    ax.hist(sizes, bins=np.logspace(0, np.log10(sizes.max() + 1), 30), color="#4C72B0")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(f"{net.name}, mean p={np.mean(p):.3f}: {sc.n_components/sc.S:.0f} components per scenario\n"
                 f"{(sizes == 1).mean():.0%} singletons, largest {int(sizes.max())}", fontsize=9)
    ax.set_xlabel("live component size")
axes[0].set_ylabel("count (200 scenarios)")
fig.tight_layout(); fig.savefig(config.FIGURES / "05_component_sizes.png")

# %% [markdown]
# ## 6. How many scenarios? (SAA noise)
# Standard error of the reach estimate for a fixed seed set, as S grows. This is the noise any SAA-optimal seed set can overfit to; notebook 06 shows the effect on the seeds chosen.

# %%
rows = []
for eid in [0, 107, 1912]:
    net = egos[eid]; p = probs.get_probs(net); seeds = greedy.degree_seeds(net, config.K)
    r = cascade.sample_scenarios(net, p, 2000, seed=4).reach_per_scenario(seeds)
    for S in [10, 25, 50, 100, 200, 500, 1000, 2000]:
        rows.append(dict(network=net.name, S=S, std_error=r[:S].std(ddof=1) / np.sqrt(S), rel_se=r[:S].std(ddof=1) / np.sqrt(S) / r.mean()))
se = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(5.5, 3.5))
for name, g in se.groupby("network", sort=False):
    ax.plot(g.S, 100 * g.rel_se, marker="o", ms=3, label=name)
ax.axvline(config.S_TRAIN, color="grey", ls="--", lw=1); ax.axvline(config.S_TEST, color="grey", ls=":", lw=1)
ax.set_xscale("log"); ax.set_xlabel("scenarios S"); ax.set_ylabel("std. error / mean (%)")
ax.set_title("SAA noise of a reach estimate"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(config.FIGURES / "05_saa_noise.png")
se.pivot(index="S", columns="network", values="rel_se").round(4)

# %% [markdown]
# ## 7. Cost of sampling
# Scenario sampling is cheap (`scipy` connected components), so 1,000 fresh test scenarios per network are affordable.

# %%
rows = []
for net, p in [(egos[107], probs.get_probs(egos[107])), (combined, config.P_FLAT_COMBINED)]:
    t = time.perf_counter(); sc = cascade.sample_scenarios(net, p, config.S_TEST, seed=5)
    rows.append(dict(network=net.name, scenarios=config.S_TEST, seconds=round(time.perf_counter() - t, 2),
                     MB=round(sc.cid.nbytes / 1e6, 1)))
pd.DataFrame(rows)
