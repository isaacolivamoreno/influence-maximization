# %% [markdown]
# # 09. Key experiment: does the Part 1 optimizer change the Part 2 seeds?
#
# For every ego network and each of the 9 training optimizers, we take that optimizer's learned $p_{uv}$ from the bridge files and choose $k = 10$ seeds with three methods: the IP, greedy (CELF), and Nesterov on the relaxation. Then we ask three things:
#
# 1. **Do the seeds change?** Overlap with the seeds chosen under the reference L-BFGS probabilities.
# 2. **Does the reach change?** Every seed set is scored on 1,000 fresh scenarios under the **reference** probabilities (L-BFGS). This is the cost, or regret, of trusting a different training run. Seed sets are also scored under their own probabilities.
# 3. **Does learning p matter at all?** As a baseline, seeds are also chosen under a flat p equal to the network's mean learned p, then scored the same way.
#
# **Common random numbers.** For a given network, every optimizer's scenarios use the same random draws, so an edge is live when $U_e < p_e$ with the same $U_e$. Holding the draws fixed gives a controlled comparison for that batch. Section 4 repeats the experiment across independent batches.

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
# Regret = % less fresh-scenario reach (under L-BFGS p) than the seeds chosen with L-BFGS p by the same method. Negative regret means the other optimizer's seeds scored higher on the shared evaluation cascades. The chart shows variation across networks. Section 4 checks how the conclusions vary across selection batches with paired evaluation.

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

# %% [markdown]
# ## 4. Do the seeds change when we redraw the selection scenarios?
#
# Keep CELF and the budget of ten seeds fixed. For each ego network, generate five independent batches of 200 selection scenarios. Every probability model uses the same uniform edge draws within a batch. Evaluate every chosen lineup on a separate, fixed batch of 1,000 L-BFGS cascades for that network.
#
# - **Redraw scenarios.** Keep the L-BFGS model and compare all ten pairs of its five lineups.
# - **Switch probability model.** Within each batch, compare L-BFGS with each of the other eight trained models and a flat model with the same mean edge probability as L-BFGS.
#
# Compare the number of seeds shared and the absolute difference in mean simulated reach. For the latter, divide by the mean of the two lineups' reach so the distance is symmetric. For each pair, also compute a 95% Monte Carlo interval in people from the 1,000 **paired** reach differences. These intervals measure simulation uncertainty for the selected lineups, conditional on the L-BFGS diffusion model. The comparisons reuse lineups and evaluation cascades, so aggregate comparisons across the ten networks are descriptive.

# %%
from itertools import combinations

from IPython.display import Markdown, display

REPEATS = 5
FLAT = "flat (mean p)"
REDRAW = "Redraw scenarios"
assert set(OPTS) == set(config.TRAIN_OPTIMIZERS), "All nine trained probability sources are required."


def stability_seed(ego_id, stage, repeat=0):
    return int(np.random.SeedSequence([config.SEED, ego_id, stage, repeat]).generate_state(1)[0])


def compare_lineups(net, reference, other):
    ref_draw, ref_seed, ref_nodes, ref_reach = reference
    draw, seed, nodes, reach = other
    differences = ref_reach - reach
    mean_difference = differences.mean()
    ci_half = 1.96 * differences.std(ddof=1) / np.sqrt(len(differences))
    pair_mean = (ref_reach.mean() + reach.mean()) / 2
    return dict(network=net.name, reference_draw=ref_draw, other_draw=draw,
                reference_scenario_seed=ref_seed, other_scenario_seed=seed,
                shared_seeds=evaluate.overlap(ref_nodes, nodes),
                reference_seeds=" ".join(map(str, sorted(net.nodes[ref_nodes]))),
                other_seeds=" ".join(map(str, sorted(net.nodes[nodes]))),
                reference_reach=ref_reach.mean(), other_reach=reach.mean(),
                reach_difference_people=mean_difference,
                paired_ci95_low_people=mean_difference - ci_half,
                paired_ci95_high_people=mean_difference + ci_half,
                absolute_gap_pct=100 * abs(mean_difference) / pair_mean,
                signed_regret_pct=100 * mean_difference / ref_reach.mean())


stability_rows = []
for eid in config.EGO_IDS:
    net = data.load_ego(eid)
    edge_probs = {source: probs.load_probs(net, source) for source in OPTS}
    edge_probs[FLAT] = np.full(net.m, edge_probs[REF].mean())
    evaluation_seed = stability_seed(eid, stage=902)
    evaluation = cascade.sample_scenarios(net, edge_probs[REF], S_TEST, seed=evaluation_seed)

    ref_lineups = []
    for draw in range(1, REPEATS + 1):
        selection_seed = stability_seed(eid, stage=901, repeat=draw)
        lineups = {}
        for source, source_probs in edge_probs.items():
            selection = cascade.sample_scenarios(net, source_probs, S, seed=selection_seed)
            seeds = greedy.celf(selection, K)["seeds"]
            assert len(seeds) == len(set(seeds)) == K
            lineups[source] = (draw, selection_seed, seeds, evaluation.reach_per_scenario(seeds))
        ref_lineups.append(lineups[REF])
        for source, lineup in lineups.items():
            if source != REF:
                stability_rows.append(compare_lineups(net, lineups[REF], lineup)
                                      | dict(comparison=source, evaluation_seed=evaluation_seed))

    for first, second in combinations(ref_lineups, 2):
        row = compare_lineups(net, first, second)
        # Pair order is arbitrary when comparing two equally valid reference draws.
        row["signed_regret_pct"] = np.nan
        stability_rows.append(row | dict(comparison=REDRAW, evaluation_seed=evaluation_seed))

stability = pd.DataFrame(stability_rows)
comparison_counts = stability.groupby(["network", "comparison"]).size().unstack()
assert comparison_counts.shape == (len(config.EGO_IDS), len(OPTS) + 1)
assert comparison_counts[REDRAW].eq(REPEATS * (REPEATS - 1) // 2).all()
assert comparison_counts.drop(columns=REDRAW).eq(REPEATS).all().all()
evaluate.save_table(stability, "09_celf_stability_comparisons")

# %% [markdown]
# ### Read the averages and check individual networks
#
# Give each network the same weight by averaging within networks first. Mean absolute reach differences show how far the scores move in either direction. Signed regret shows whether the alternative systematically reaches fewer people under the reference model. It is defined for alternative probability models where L-BFGS provides a fixed direction of comparison.

# %%
metrics = ["shared_seeds", "absolute_gap_pct", "signed_regret_pct"]
network_stability = stability.groupby(["network", "comparison"], as_index=False)[metrics].mean()
ordering = [REDRAW] + [source for source in OPTS if source != REF] + [FLAT]
stability_summary = network_stability.groupby("comparison")[metrics].mean().loc[ordering]
evaluate.save_table(network_stability, "09_celf_stability_by_network")
evaluate.save_table(stability_summary.reset_index(), "09_celf_stability_summary")

learned = stability_summary.drop([REDRAW, FLAT])
redraw = stability_summary.loc[REDRAW]
flat = stability_summary.loc[FLAT]
worst = stability[stability.comparison.isin(learned.index)].nlargest(1, "absolute_gap_pct").iloc[0]
display(Markdown(
    f"With L-BFGS fixed, redrawing the selection scenarios left **{redraw.shared_seeds:.2f} of {K}** "
    f"seeds in common on average and moved mean reach by **{redraw.absolute_gap_pct:.2f}%**. "
    f"Switching between trained models on the same draws left **{learned.shared_seeds.min():.2f}–"
    f"{learned.shared_seeds.max():.2f}** seeds in common, with mean absolute reach differences of "
    f"**{learned.absolute_gap_pct.min():.2f}–{learned.absolute_gap_pct.max():.2f}%** across the eight "
    f"comparisons. The largest individual trained-model difference was **{worst.absolute_gap_pct:.2f}%** "
    f"({worst.network}, {worst.comparison}, draw {worst.other_draw}). The flat model's mean signed "
    f"regret was **{flat.signed_regret_pct:.2f}%**."
))
display(stability_summary.rename(columns={
    "shared_seeds": "Shared seeds (of 10)",
    "absolute_gap_pct": "Mean absolute reach gap (%)",
    "signed_regret_pct": "Mean signed regret (%)",
}).round(2))

# %%
display_names = {"gd": "GD", "sgd": "SGD", "spsa": "SPSA", "adagrad": "AdaGrad", "rmsprop": "RMSProp"}
labels = [REDRAW] + [display_names.get(source, source.title())
                     for source in OPTS if source != REF] + ["Flat p (same mean)"]
colors = ["#B9583F"] + ["#216B79"] * len(learned) + ["#68727C"]
positions = np.arange(len(labels))
fig, axes = plt.subplots(1, 2, figsize=(10.2, 5), sharey=True, layout="constrained")
for ax, metric, title, limit in [
    (axes[0], "shared_seeds", "Seeds shared (of 10)", K),
    (axes[1], "absolute_gap_pct", "Mean absolute reach difference (%)", stability_summary.absolute_gap_pct.max() * 1.28),
]:
    bars = ax.barh(positions, stability_summary[metric], color=colors, height=0.67)
    ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
    ax.set(xlim=(0, limit), title=title)
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
axes[0].set_yticks(positions, labels)
axes[0].invert_yaxis()
fig.suptitle("Changing the cascade sample or the probability model", fontweight="bold")
fig.supxlabel("CELF · 5 selection batches per ego network · equal weight across 10 networks", fontsize=10)
fig.savefig(config.FIGURES / "09_celf_stability.png", dpi=160, bbox_inches="tight")
plt.show()
