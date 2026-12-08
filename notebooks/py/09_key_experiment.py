# %% [markdown]
# # 09. Key experiment: does the Part 1 optimizer change the Part 2 seeds? (draft, shared)
#
# For every ego network and each of the 9 training optimizers, we take that optimizer's learned $p_{uv}$ from the bridge files and choose $k = 10$ seeds with three methods: the IP, greedy (CELF), and Nesterov on the relaxation. Then we ask three things:
#
# 1. **Do the seeds change?** Overlap with the seeds chosen under the reference L-BFGS probabilities.
# 2. **Does the reach change?** Every seed set is scored on 1,000 fresh scenarios under the **reference** probabilities (L-BFGS). This is the cost, or regret, of trusting a different training run. Seed sets are also scored under their own probabilities.
# 3. **Does learning p matter at all?** As a baseline, seeds are also chosen under a flat p equal to the network's mean learned p, then scored the same way.
#
# **Common random numbers.** For a given network, every optimizer's scenarios use the same random draws, so an edge is live when $U_e < p_e$ with the same $U_e$. Differences between optimizers then come from their probabilities, not from sampling noise.

# %%
import sys, time
sys.path.insert(0, "..")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from seeding import config, data, probs, cascade, greedy, ip, relax, evaluate

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
K, S, S_TEST, REF = config.K, config.S_TRAIN, config.S_TEST, "lbfgs"
OPTS = [o for o in config.TRAIN_OPTIMIZERS if o in probs.available_sources()]
print("optimizers:", OPTS, "| reference:", REF)

# %%
METHODS = {
    "IP":       lambda sc: ip.solve_ip(sc, K)["seeds"],
    "Greedy":   lambda sc: greedy.celf(sc, K)["seeds"],
    "Nesterov": lambda sc: relax.nesterov(relax.Multilinear(sc), K, iters=300)["seeds"],
}
rows = []
t0 = time.perf_counter()
for eid in config.EGO_IDS:
    net = data.load_ego(eid)
    P = {o: probs.load_probs(net, o) for o in OPTS}
    P["flat (mean p)"] = np.full(net.m, P[REF].mean())
    seed_train, seed_test = config.SEED + eid, config.SEED + eid + 10_000   # same draws for every optimizer
    test_ref = cascade.sample_scenarios(net, P[REF], S_TEST, seed=seed_test)
    ref_seeds = {}
    for src in [REF] + [o for o in P if o != REF]:
        train = cascade.sample_scenarios(net, P[src], S, seed=seed_train)
        test_own = test_ref if src == REF else cascade.sample_scenarios(net, P[src], S_TEST, seed=seed_test)
        for m, fn in METHODS.items():
            seeds = fn(train)
            if src == REF:
                ref_seeds[m] = seeds
            rows.append(dict(network=net.name, p_source=src, method=m,
                             overlap_with_ref=evaluate.overlap(seeds, ref_seeds[m]),
                             reach_under_ref=test_ref.reach(seeds), reach_under_own=test_own.reach(seeds),
                             seeds=" ".join(str(int(net.nodes[j])) for j in sorted(seeds))))
    print(f"{net.name} done ({time.perf_counter() - t0:.0f}s)")
key = pd.DataFrame(rows)
ref_reach = key[key.p_source == REF][["network", "method", "reach_under_ref"]].rename(columns={"reach_under_ref": "ref_reach"})
key = key.merge(ref_reach, on=["network", "method"])
key["regret_pct"] = 100 * (1 - key.reach_under_ref / key.ref_reach)
evaluate.save_table(key, "09_key_experiment")

# %% [markdown]
# ## 1. Do the seeds change? Overlap with the L-BFGS seeds (out of 10)

# %%
ov = key.pivot_table(index="p_source", columns="method", values="overlap_with_ref", aggfunc="mean")
ov = ov.loc[[o for o in OPTS + ["flat (mean p)"]]]
ov.round(1)

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
order = OPTS + ["flat (mean p)"]
for ax, m in zip(axes, METHODS):
    piv = key[key.method == m].pivot(index="p_source", columns="network", values="overlap_with_ref").loc[order]
    im = ax.imshow(piv.values, vmin=0, vmax=K, cmap="viridis", aspect="auto")
    ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=45, fontsize=7); ax.set_yticks(range(len(order)), order, fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, int(piv.values[i, j]), ha="center", va="center", fontsize=6, color="w" if piv.values[i, j] < 6 else "k")
    ax.set_title(f"{m}: seeds shared with L-BFGS seeds")
fig.colorbar(im, ax=axes, shrink=0.8, label=f"overlap (of {K})")
fig.savefig(config.FIGURES / "09_seed_overlap.png", bbox_inches="tight")

# %% [markdown]
# ## 2. Does the reach change? Regret under the reference probabilities
# Regret = % less fresh-scenario reach (under L-BFGS p) than the seeds chosen with L-BFGS p by the same method. Negative regret means the other optimizer's seeds happened to do better. Seeds chosen under a single SAA sample are themselves noisy, so differences within about ±1% are noise.

# %%
reg = key.pivot_table(index="p_source", columns="method", values="regret_pct", aggfunc="mean").loc[order]
reg.round(2)

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(len(order)); w = 0.27
for j, m in enumerate(METHODS):
    g = key[key.method == m].groupby("p_source").regret_pct
    ax.bar(x + (j - 1) * w, g.mean().loc[order], w, yerr=g.std().loc[order], capsize=2, label=m)
ax.axhline(0, color="grey", lw=0.8); ax.set_xticks(x, order, rotation=30, fontsize=8)
ax.set_ylabel("regret vs L-BFGS seeds (%)"); ax.legend(fontsize=8)
ax.set_title("Reach lost by choosing seeds with another optimizer's p (mean ± sd over 10 networks)")
fig.tight_layout(); fig.savefig(config.FIGURES / "09_regret.png")

# %% [markdown]
# ## 3. Which method is most stable?
# The average reach under each optimizer's own probabilities is shown per method. The spread across optimizers shows how much the predicted reach itself depends on the training run.

# %%
spread = (key[key.p_source != "flat (mean p)"].groupby(["network", "method"]).reach_under_own
          .agg(lambda r: 100 * (r.max() - r.min()) / r.mean()).unstack())
print("max - min of predicted reach across the 9 optimizers, % of mean:")
spread.round(2)
