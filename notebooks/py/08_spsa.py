# %% [markdown]
# # 08. SPSA for seeding: only works when the problem is low-dimensional (Part 2, Person 2)
#
# SPSA estimates a gradient from two function values per step, whatever the dimension $d$. Its estimate's noise grows with $d$, so we expect it to fail when it has to choose among all people and to work when there are only a few numbers to tune.
#
# 1. **SPSA on the relaxation $F(q)$** over candidate lists of growing size $d$ (top-$d$ by degree), against Nesterov on the same candidates. The pilot found that SPSA over all people barely moves, and this checks that.
# 2. **SPSA over a 6-number seeding rule.** Five weights $w$ on z-scored degree, PageRank, core number, penalized degree (own degree minus $p$ times the friends' total degree; not the Chen et al. degree-discount heuristic of notebook 06) and clustering give $\text{score}_u=w^\top z_u$. Seeds are picked one at a time by highest score, and after each pick the new seed's friends lose $\lambda$ from their score. This neighbour discount spreads the seeds out. SPSA tunes $\theta=(w,\lambda)$ on 5 ego networks using only simulated reach. The rule is then tested on the other 5 against single-feature rules and against greedy run directly on each test network. This is the "we only have a simulator" setting.

# %%
import sys, time
sys.path.insert(0, "..")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from seeding import config, data, probs, cascade, greedy, ip, relax, spsa, evaluate

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
K, S, S_TEST = config.K, config.S_TRAIN, config.S_TEST
egos = data.load_all_egos()

# %% [markdown]
# ## 1. SPSA on F over candidate lists of size d
# Budgets: SPSA gets 4,000 function evaluations (2,000 steps); Nesterov gets 300 gradient steps. Each $d$ is run on 3 scenario draws (SPSA also re-randomized). Reported: rounded in-sample reach as a % of **greedy (CELF) restricted to the same candidates**. Greedy is within 1% of the IP optimum on every network (notebook 06), and it takes milliseconds where the IP takes up to a minute per candidate list. The gap shown is the optimizer's, not the candidate list's. Ego networks use the learned p; the combined graph uses flat p = 0.01.

# %%
def candidate_study(net, p, ds, reps=3, spsa_iters=2000):
    deg = np.bincount(net.edges.ravel(), minlength=net.n)
    order = np.argsort(-deg, kind="stable")
    rows = []
    for rep in range(reps):
        train = cascade.sample_scenarios(net, p, S, seed=800 + rep)
        for d in ds:
            cand = order[:d] if d < net.n else None
            opt = greedy.celf(train, K, cand=cand)["objective"]
            F = relax.Multilinear(train, cand)
            r_pgd = relax.nesterov(F, K, iters=300)
            F2 = relax.Multilinear(train, cand)
            r_sp = relax.spsa_relaxed(F2, K, iters=spsa_iters, seed=rep, log_every=50)
            dd = d if d < net.n else net.n
            rows += [dict(network=net.name, d=dd, rep=rep, method="Nesterov", pct=100 * r_pgd["F_rounded"] / opt, F_relaxed_pct=100 * r_pgd["F_relaxed"] / opt, evals=F.n_g),
                     dict(network=net.name, d=dd, rep=rep, method="SPSA", pct=100 * r_sp["F_rounded"] / opt, F_relaxed_pct=100 * r_sp["F_relaxed"] / opt, evals=F2.n_f)]
    return rows

rows = []
rows += candidate_study(egos[107], probs.get_probs(egos[107]), [10, 25, 50, 100, 200, 400, 1045])
rows += candidate_study(egos[1684], probs.get_probs(egos[1684]), [10, 25, 50, 100, 200, 400, 792])
combined = data.load_combined()
rows += candidate_study(combined, config.P_FLAT_COMBINED, [25, 100, 400, 4039], reps=2)
cand_df = pd.DataFrame(rows); evaluate.save_table(cand_df, "08_spsa_vs_dimension")
cand_df.pivot_table(index=["network", "d"], columns="method", values="pct", aggfunc="mean").round(1)  # % of greedy

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for (name, meth), g in cand_df.groupby(["network", "method"], sort=False):
    a = g.groupby("d").pct.agg(["mean", "min", "max"])
    ls = "-" if meth == "SPSA" else ":"
    ax.plot(a.index, a["mean"], ls=ls, marker="o", ms=3, label=f"{meth}, {name}")
ax.set_xscale("log"); ax.set_xlabel("number of seeding variables d (top-d by degree)")
ax.set_ylabel("rounded reach, % of greedy on same candidates"); ax.legend(fontsize=7)
ax.set_title("SPSA on F vs Nesterov on F, by number of seeding variables")
fig.tight_layout(); fig.savefig(config.FIGURES / "08_spsa_vs_dimension.png")

# %% [markdown]
# ## 2. SPSA gain check (d = 400 on the combined graph)
# SPSA has two gains: $a$, the step size, and $c$, the perturbation size. On the ego networks, the top-degree candidates all sit in the same giant live component, so almost any choice among them does equally well. The grid therefore uses the combined graph with flat p = 0.01, where the choice matters. It shows how sensitive SPSA is to its gains, which is part of the "SPSA needs tuning" story.

# %%
net = combined; train = cascade.sample_scenarios(net, probs.get_probs(net), S, seed=801)
cand = np.argsort(-np.bincount(net.edges.ravel(), minlength=net.n), kind="stable")[:400]
opt = greedy.celf(train, K, cand=cand)["objective"]
rows = []
for eta in [0.001, 0.01, 0.1]:
    for c in [0.02, 0.05, 0.2]:
        vals = []
        for rep in range(3):
            F = relax.Multilinear(train, cand)
            r = relax.spsa_relaxed(F, K, a=eta / F.gmax, c=c, iters=2000, seed=rep, log_every=100)
            vals.append(100 * r["F_rounded"] / opt)
        rows.append(dict(eta=eta, c=c, pct_of_greedy=np.mean(vals)))
grid = pd.DataFrame(rows); evaluate.save_table(grid, "08_spsa_gain_grid")
grid.pivot(index="eta", columns="c", values="pct_of_greedy").round(1)

# %% [markdown]
# ## 3. SPSA over a 6-number seeding rule (train on 5 networks, test on 5)
# The training objective is the average, over the 5 training networks, of (rule's reach / greedy's reach), measured on 100 fixed training scenarios per network. Fixed scenarios (common random numbers) keep SPSA's two evaluations comparable. The weights $w$ stay on the unit sphere, because only their direction changes the ranking, and $\lambda \in [0, 10]$. SPSA starts from "top 10 by degree" ($w$ = degree only, $\lambda = 0$). The objective is piecewise constant in $\theta$, so the perturbation $c$ has to be large enough to change the seed set.

# %%
TRAIN_EGOS = [107, 348, 414, 1684, 3980]
TEST_EGOS = [0, 686, 698, 1912, 3437]
names = spsa.FEATURES
print("features:", names, "+ neighbour discount λ")

def prep(eid, S_, seed):
    net = egos[eid]; p = probs.get_probs(net)
    Z = spsa.node_features(net, p=float(np.mean(p)), names=names)
    return net, Z, cascade.sample_scenarios(net, p, S_, seed=seed), spsa.neighbor_lists(net)

train_sets = [prep(e, 100, 900 + e) for e in TRAIN_EGOS]
train_val = [cascade.sample_scenarios(n, probs.get_probs(n), 300, seed=950 + i) for i, (n, _, _, _) in enumerate(train_sets)]
g_train = [greedy.celf(sc, K)["objective"] for _, _, sc, _ in train_sets]
g_val = [greedy.celf(sv, K)["objective"] for sv in train_val]
trip = [(Z, sc, nb) for _, Z, sc, nb in train_sets]
trip_val = [(Z, sv, nb) for (_, Z, _, nb), sv in zip(train_sets, train_val)]

f = lambda th: spsa.rule_objective(spsa.project_rule(th), trip, K, normalize=g_train)
f_val = lambda th: spsa.rule_objective(spsa.project_rule(th), trip_val, K, normalize=g_val)

th0 = np.r_[1.0, 0, 0, 0, 0, 0.0]            # start: top 10 by degree
runs = []
for rep in range(5):
    theta, hist = spsa.spsa(f, th0, iters=150, a=10, c=0.3, project=spsa.project_rule, seed=rep,
                            f_eval=f_val, log_every=5)
    runs.append(dict(rep=rep, theta=theta, hist=pd.DataFrame(hist).assign(rep=rep)))
    print(f"run {rep}: held-out-scenario objective {hist[0]['value']:.3f} -> {hist[-1]['value']:.3f}; θ =",
          dict(zip(names + ["λ"], theta.round(2))))

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for r in runs:
    axes[0].plot(r["hist"].n_f, r["hist"].value, lw=1)
axes[0].set_xlabel("simulator calls (each = 5 networks x 100 scenarios)"); axes[0].set_ylabel("reach / greedy reach (held-out scenarios)")
axes[0].set_title("SPSA on the 6-number rule, 5 runs from top-degree")
th = np.array([r["theta"] for r in runs])
axes[1].boxplot(th[:, :5], tick_labels=names); axes[1].axhline(0, color="grey", lw=0.8)
axes[1].set_title(f"learned weights w (unit norm); λ = {th[:, 5].mean():.2f} ± {th[:, 5].std():.2f}")
axes[1].tick_params(axis="x", labelsize=8)
fig.tight_layout(); fig.savefig(config.FIGURES / "08_rule_training.png")

# %% [markdown]
# ### Test on the 5 held-out networks (1,000 fresh scenarios each)
# The learned rule is the run with the best score on held-out training scenarios. Greedy runs directly on each test network's own 200 scenarios, so it gets to see the test network. The rule does not.

# %%
best = max(runs, key=lambda r: f_val(r["theta"]))
theta_star = spsa.project_rule(best["theta"])
print("learned θ:", dict(zip(names + ["λ"], theta_star.round(3))))
rows = []
for eid in TEST_EGOS:
    net = egos[eid]; p = probs.get_probs(net); nb = spsa.neighbor_lists(net)
    Z = spsa.node_features(net, p=float(np.mean(p)), names=names)
    tr = cascade.sample_scenarios(net, p, S, seed=1000 + eid)
    te = cascade.sample_scenarios(net, p, S_TEST, seed=2000 + eid)
    cands = {"SPSA rule (6 numbers)": spsa.rule_seeds(theta_star, Z, K, nb),
             "SPSA weights, no discount": spsa.rule_seeds(theta_star[:5], Z, K),
             "Equal weights, no discount": spsa.rule_seeds(np.ones(len(names)), Z, K),
             "Greedy (on test net)": greedy.celf(tr, K)["seeds"],
             "Random": greedy.random_seeds(net, K, eid)}
    for j, nm in enumerate(names):
        cands[f"{nm} only"] = spsa.rule_seeds(np.eye(len(names))[j], Z, K)
    for m, s_ in cands.items():
        rows.append(dict(network=net.name, method=m, reach=te.reach(s_)))
test_df = pd.DataFrame(rows)
test_df["pct_of_greedy"] = 100 * test_df.reach / test_df.network.map(test_df[test_df.method == "Greedy (on test net)"].set_index("network").reach)
evaluate.save_table(test_df, "08_rule_test")
tab = test_df.pivot(index="method", columns="network", values="pct_of_greedy")
tab["mean"] = tab.mean(axis=1)
tab.sort_values("mean", ascending=False).round(1)

# %% [markdown]
# ## 4. Takeaways to check against the numbers above
# * On the relaxation, SPSA keeps up with Nesterov when $d$ is small but falls far behind over all people. On the ego networks, the top-degree candidates all sit in one giant live component, so small candidate lists are easy for every method.
# * "penalized_degree only" scores far below random. That is expected: with $p\approx0.06$ the penalty outweighs the degree on these dense networks, so the feature ranks hubs last. It is useful to SPSA as one ingredient of the score, not as a rule on its own. Notebook 06's degree-discount baseline is a different (seed-dependent) heuristic.
# * Under the learned p, any rule that only ranks people piles its seeds into the same dense cluster, and it tops out around the level of a random seed set. The neighbour discount $\lambda$ is what SPSA's sixth number adds. Compare the learned rule with and without it, and against greedy, which needs each network's scenarios.
