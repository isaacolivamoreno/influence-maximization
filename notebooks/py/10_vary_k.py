# %% [markdown]
# # 10. How much does one more invitation help? (varying the seed count k)
#
# Notebooks 06 to 09 fix the seed budget at k = 10. Here we keep everything else the same and choose
# k = 1, 2, 3, 5, 7, 10 seeds on each of the ten ego networks (the seed counts in
# `docs/K_People_One_Message_Proposal.pdf`).
#
# * Probabilities: Part 1's learned p_uv (`config.P_SOURCE`, L-BFGS). Part 1 does not depend on k.
# * Scenarios: one batch of `S_TRAIN` = 200 selection scenarios and one batch of `S_TEST` = 1,000 fresh
#   scenarios per network, shared by every k and every method. The seeds match notebook 06, so the
#   k = 10 rows should reproduce `06_ego_results.csv`.
# * Methods: the IP, CELF, Nesterov and Frank-Wolfe on the relaxation, highest degree, degree discount.
# * Gain per extra seed between two seed counts a < b: (reach(b) - reach(a)) / (b - a).
#
# This notebook only reads the existing package; it does not change notebooks 06 to 09 or their results.

# %%
import os, sys, time
sys.path.insert(0, "..")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from seeding import config, data, probs, cascade, greedy, ip, relax, evaluate

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
S, S_TEST = config.S_TRAIN, config.S_TEST
K_LIST = [1, 2, 3, 5, 7, 10]
try:
    import gurobipy  # noqa: F401
    SOLVER = config.SOLVER
except ImportError:
    SOLVER = "highs"  # same IP through scipy.optimize.milp when Gurobi is not installed
EGO_FILTER = [int(e) for e in os.environ.get("EGOS", "").split(",") if e]  # e.g. EGOS=0 for a quick check
TAG = "" if not EGO_FILTER else "_ego" + "_".join(map(str, EGO_FILTER))  # partial runs never overwrite the full results
print(f"solver={SOLVER} k={K_LIST} S={S} S_test={S_TEST} p source={config.P_SOURCE}")

# %% [markdown]
# ## 1. Every method at every k, on all ten ego networks

# %%
def timed(fn):
    t = time.perf_counter(); out = fn(); return out, time.perf_counter() - t

rows, seed_sets = [], {}
t_all = time.perf_counter()
for i, eid in enumerate(config.EGO_IDS):  # i matches notebook 06's scenario seeds
    if EGO_FILTER and eid not in EGO_FILTER:
        continue
    net = data.load_ego(eid)
    p = probs.get_probs(net)
    train = cascade.sample_scenarios(net, p, S, seed=config.SEED + i)
    test = cascade.sample_scenarios(net, p, S_TEST, seed=config.SEED + i + 10_000)
    M = ip.build_model(train)          # the IP model does not depend on k
    F = relax.Multilinear(train)       # neither does the relaxed objective
    for k in K_LIST:
        r_ip = ip.solve_ip(train, k, solver=SOLVER, model=M)
        sets, times = {"IP": r_ip["seeds"]}, {"IP": r_ip["solve_time"]}
        for name, fn in [("CELF", lambda: greedy.celf(train, k)["seeds"]),
                         ("Nesterov", lambda: relax.nesterov(F, k, iters=300)["seeds"]),
                         ("Frank-Wolfe", lambda: relax.frank_wolfe(F, k, iters=300, variant="classic")["seeds"]),  # same setting as notebook 07
                         ("Highest degree", lambda: greedy.degree_seeds(net, k)),
                         ("Degree discount", lambda: greedy.degree_discount_seeds(net, k, float(np.mean(p))))]:
            sets[name], times[name] = timed(fn)
        for m, s in sets.items():
            rows.append(dict(network=net.name, k=k, method=m, time=times[m],
                             ip_gap=r_ip["gap"] if m == "IP" else np.nan,
                             overlap_with_IP=evaluate.overlap(s, sets["IP"]) / k,
                             **evaluate.score(s, train, test)))
        seed_sets[f"{net.name}_k{k}"] = {m: [int(net.nodes[j]) for j in s] for m, s in sets.items()}
    print(f"{net.name:8s} n={net.n:4d} done ({time.perf_counter() - t_all:5.0f}s)")

res = pd.DataFrame(rows)
ip_ref = res[res.method == "IP"].set_index(["network", "k"])
res["pct_of_IP_in_sample"] = 100 * res.in_sample / res.set_index(["network", "k"]).index.map(ip_ref.in_sample)
res["pct_of_IP_out_of_sample"] = 100 * res.out_of_sample / res.set_index(["network", "k"]).index.map(ip_ref.out_of_sample)
evaluate.save_table(res, "10_vary_k_results" + TAG)
_ = evaluate.save_seeds(seed_sets, "10_vary_k_seed_sets" + TAG)  # keep the local file path out of the notebook output

# %% [markdown]
# ## 2. Summary across networks (each network weighted equally)

# %%
METHODS = ["IP", "CELF", "Nesterov", "Frank-Wolfe", "Degree discount", "Highest degree"]
summary = (res.groupby(["k", "method"])
           .agg(fresh_reach=("out_of_sample", "mean"), pct_of_IP_in_sample=("pct_of_IP_in_sample", "mean"),
                min_pct_of_IP_in_sample=("pct_of_IP_in_sample", "min"),
                pct_of_IP_out_of_sample=("pct_of_IP_out_of_sample", "mean"),
                overlap_with_IP=("overlap_with_IP", "mean"), mean_time_s=("time", "mean"))
           .reset_index())
summary["method"] = pd.Categorical(summary.method, METHODS, ordered=True)
summary = summary.sort_values(["k", "method"]).reset_index(drop=True)
evaluate.save_table(summary.round(4), "10_vary_k_summary" + TAG)
print(summary.pivot(index="method", columns="k", values="pct_of_IP_in_sample").round(2))

# %% [markdown]
# ## 3. Gain per extra seed, from fresh-scenario reach
# Between consecutive seed counts a < b: (reach(b) - reach(a)) / (b - a). From 0 to 1 it is the reach of one seed.

# %%
gain_rows = []
for (net_name, m), g in res[res.method.isin(["IP", "CELF", "Highest degree"])].groupby(["network", "method"]):
    g = g.set_index("k").out_of_sample.reindex(K_LIST)
    prev_k, prev_r = 0, 0.0
    for k in K_LIST:
        gain_rows.append(dict(network=net_name, method=m, from_k=prev_k, to_k=k,
                              gain_per_seed=(g[k] - prev_r) / (k - prev_k)))
        prev_k, prev_r = k, g[k]
gains = pd.DataFrame(gain_rows)
evaluate.save_table(gains, "10_gain_per_seed" + TAG)
gain_mean = gains.groupby(["method", "from_k", "to_k"]).gain_per_seed.mean().reset_index()
print(gain_mean[gain_mean.method == "CELF"].round(2))

# %% [markdown]
# ## 4. Figure
# Left: every method's reach as a share of the IP's (selection scenarios) at each k.
# Right: for CELF, the share of the ten-seed reach that the first k seeds already get (fresh scenarios),
# the median network, the range over the ten networks, and the largest (ego107) and smallest (ego3980) networks.

# %%
MK = {"CELF": ("#2e9e44", "o"), "Nesterov": ("#1f77b4", "s"), "Frank-Wolfe": ("#9467bd", "^"),
      "Degree discount": ("#d62728", "D"), "Highest degree": ("#7f7f7f", "v")}
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
pct = res.pivot_table(index="k", columns="method", values="pct_of_IP_in_sample")
for m, (c, mk) in MK.items():
    ax[0].plot(K_LIST, pct.loc[K_LIST, m], marker=mk, color=c, lw=2 if m == "CELF" else 1.5, label=m)
ax[0].axhline(100, ls="--", color="k", lw=0.8, label="IP")
ax[0].set(xticks=K_LIST, xlabel="number of seeds k", ylabel="reach, % of the IP",
          title="Optimization methods stay near the IP at every k")
ax[0].legend(fontsize=8, loc="lower left")

celf = res[res.method == "CELF"].pivot(index="k", columns="network", values="out_of_sample")
share = 100 * celf / celf.loc[10]
ax[1].fill_between(K_LIST, share.min(axis=1), share.max(axis=1), color="#2e9e44", alpha=0.15,
                   label="range over 10 networks")
ax[1].plot(K_LIST, share.median(axis=1), color="#2e9e44", marker="o", lw=2, label="median network")
for name, ls in [("ego107", "--"), ("ego3980", ":")]:
    if name in share:
        n_people = data.load_ego(int(name[3:])).n
        ax[1].plot(K_LIST, share[name], color="k", ls=ls, lw=1.2, label=f"{name} ({n_people:,} people)")
ax[1].set(xticks=K_LIST, ylim=(0, 105), xlabel="number of seeds k", ylabel="% of the reach with 10 seeds",
          title="The first seed does most of the work (CELF)")
ax[1].legend(fontsize=8, loc="lower right")
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.savefig(config.FIGURES / f"10_vary_k{TAG}.png", dpi=170, bbox_inches="tight")
print("total time", round(time.perf_counter() - t_all), "s")
