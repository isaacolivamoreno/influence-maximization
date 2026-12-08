# %% [markdown]
# # 06. Max-coverage IP, greedy and CELF (Part 2, Person 2)
#
# **SAA seeding IP.** With scenarios $s=1..S$ and live components $c$ of size $w_{sc}$:
# $$\max \tfrac1S \sum_{s,c} w_{sc}\, y_{sc}\quad\text{s.t.}\quad y_{sc} \le \sum_{u\in c} x_u,\quad \sum_u x_u = k,\quad x\in\{0,1\}^n,\ 0\le y\le 1.$$
#
# Exact size reductions (see `seeding/ip.py`):
# 1. one $y$ per (scenario, component), weighted by size, instead of one per (scenario, person);
# 2. a component with a single candidate needs no $y$ (its size moves onto that $x_u$'s objective coefficient);
# 3. components with the same member set, in any scenario, share one $y$.
#
# Probabilities: Part 1's learned $p_{uv}$ (`config.P_SOURCE`, L-BFGS model) on the ego networks; flat `P_FLAT_COMBINED` on the combined graph. Gurobi stops at a 0.01% proven gap (`config.IP_MIP_GAP`).
#
# Methods: the IP (Gurobi, academic license; HiGHS fallback via `config.SOLVER = "highs"`), its LP relaxation (upper bound), greedy and lazy greedy (CELF), and baselines (degree, PageRank, degree discount, random). Every seed set is scored in-sample (the $S$ training scenarios) and **out-of-sample on $S_{test}$ fresh scenarios**.

# %%
import sys, time
sys.path.insert(0, "..")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from seeding import config, data, probs, cascade, greedy, ip, evaluate

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
K, S, S_TEST = config.K, config.S_TRAIN, config.S_TEST
print(f"solver={config.SOLVER}  k={K}  S={S}  S_test={S_TEST}  p source={config.P_SOURCE or config.P_FLAT}")

# %%
def run_all(net, p, k, S, S_test, seed, solver=None, extra=True):
    """Every Part 2 combinatorial method on one network. Returns (rows, seed_sets)."""
    train = cascade.sample_scenarios(net, p, S, seed=seed)
    test = cascade.sample_scenarios(net, p, S_test, seed=seed + 10_000)
    rows, sets = [], {}

    r = ip.solve_ip(train, k, solver=solver)
    lp = ip.solve_ip(train, k, relax=True, solver=solver)
    sets["IP"] = r["seeds"]
    rows.append(dict(method="IP", time=r["solve_time"] + r["build_time"], ip_gap=r["gap"], lp_bound=lp["objective"],
                     n_x=r["n_x"], n_y=r["n_y"], nnz=r["nnz"], naive_nnz=r["naive_nnz"],
                     component_only_nnz=r["component_only_nnz"]))
    for name, fn in [("Greedy", greedy.greedy), ("CELF", greedy.celf)]:
        g = fn(train, k); sets[name] = g["seeds"]
        rows.append(dict(method=name, time=g["time"], evals=g["evals"]))
    if extra:
        for name, fn in [("Degree", lambda: greedy.degree_seeds(net, k)),
                         ("PageRank", lambda: greedy.pagerank_seeds(net, k)),
                         ("Degree discount", lambda: greedy.degree_discount_seeds(net, k, float(np.mean(p)))),
                         ("Random", lambda: greedy.random_seeds(net, k, seed))]:
            t = time.perf_counter(); sets[name] = fn(); rows.append(dict(method=name, time=time.perf_counter() - t))
    for row in rows:
        row.update(network=net.name, k=k, S=S, **evaluate.score(sets[row["method"]], train, test))
    ip_val = rows[0]["in_sample"]
    for row in rows:
        row["pct_of_IP"] = 100 * row["in_sample"] / ip_val
        row["overlap_with_IP"] = evaluate.overlap(sets[row["method"]], sets["IP"])
    return rows, sets

# %% [markdown]
# ## 1. All 10 ego networks, k = 10

# %%
rows, all_sets = [], {}
egos = data.load_all_egos()
for i, (eid, net) in enumerate(egos.items()):
    p = probs.get_probs(net)
    r, sets = run_all(net, p, K, S, S_TEST, seed=config.SEED + i)
    rows += r; all_sets[net.name] = {m: [int(net.nodes[j]) for j in s] for m, s in sets.items()}
    ipr = r[0]; gr = r[1]
    print(f"{net.name:8s} IP {ipr['in_sample']:7.2f} ({ipr['time']:5.1f}s, gap {ipr['ip_gap']:.1e})  "
          f"greedy {gr['in_sample']:7.2f} ({gr['pct_of_IP']:.2f}% of IP)  LP {ipr['lp_bound']:7.2f}")
ego_res = pd.DataFrame(rows)
evaluate.save_table(ego_res, "06_ego_results")
evaluate.save_seeds(all_sets, "06_ego_seed_sets")   # SNAP ids, for comparing with Person 1's runs

# %% [markdown]
# ### In-sample and out-of-sample reach (people), by method
# Out-of-sample = mean reach on 1,000 fresh scenarios; ± is the 95% CI half-width.

# %%
show = ego_res.assign(oos=lambda d: d.out_of_sample.round(1).astype(str) + " ± " + d.oos_ci95.round(1).astype(str))
show.pivot(index="network", columns="method", values="oos")[["IP", "Greedy", "CELF", "Degree discount", "Degree", "PageRank", "Random"]]

# %%
summary = (ego_res.groupby("method")
           .agg(pct_of_IP_in_sample=("pct_of_IP", "mean"), min_pct_of_IP=("pct_of_IP", "min"),
                mean_time_s=("time", "mean"), mean_overlap_with_IP=("overlap_with_IP", "mean"))
           .sort_values("pct_of_IP_in_sample", ascending=False).round(3))
# out-of-sample relative to the IP's out-of-sample reach
oos_rel = ego_res.pivot(index="network", columns="method", values="out_of_sample")
summary["pct_of_IP_out_of_sample"] = (100 * oos_rel.div(oos_rel["IP"], axis=0)).mean().round(2)
summary["networks_where_beats_IP_oos"] = (oos_rel.gt(oos_rel["IP"], axis=0)).sum()
evaluate.save_table(summary.reset_index(), "06_ego_summary")
summary

# %% [markdown]
# ### IP size: why the component formulation matters

# %%
size = ego_res[ego_res.method == "IP"][["network", "n_x", "n_y", "nnz", "component_only_nnz", "naive_nnz", "time", "lp_bound", "in_sample"]]
size = size.assign(LP_gap_pct=lambda d: 100 * (d.lp_bound - d.in_sample) / d.in_sample)
size.round(3)

# %%
fig, ax = plt.subplots(figsize=(8, 3.8))
meth = ["IP", "Greedy", "Degree discount", "Degree", "PageRank", "Random"]
piv = 100 * oos_rel[meth].div(oos_rel["IP"], axis=0)
x = np.arange(len(piv)); w = 0.14
for j, m in enumerate(meth):
    ax.bar(x + (j - 2.5) * w, piv[m], w, label=m)
ax.set_xticks(x, piv.index, rotation=30, fontsize=8); ax.set_ylim(max(0, piv.values.min() - 5), 105)
ax.set_ylabel("out-of-sample reach, % of IP"); ax.legend(fontsize=7, ncol=3)
ax.set_title(f"Fresh-scenario reach relative to the IP seeds (k={K}, S={S})")
fig.tight_layout(); fig.savefig(config.FIGURES / "06_oos_vs_ip.png")

# %% [markdown]
# ## 2. Combined graph (4,039 people): scaling in k
# Flat p = `config.P_FLAT_COMBINED` (Person 1's learned probabilities exist only inside ego networks).

# %%
combined = data.load_combined()
rows = []
for k in [10, 25, 50]:
    r, _ = run_all(combined, config.P_FLAT_COMBINED, k, S, S_TEST, seed=config.SEED)
    rows += r
    print(f"k={k}: IP {r[0]['in_sample']:.1f} in {r[0]['time']:.1f}s (gap {r[0]['ip_gap']:.1e}); greedy {r[1]['pct_of_IP']:.2f}% of IP in {r[1]['time']:.2f}s; CELF {r[2]['evals']} vs {r[1]['evals']} evals")
comb_res = pd.DataFrame(rows)
evaluate.save_table(comb_res, "06_combined_results")
comb_res.pivot(index="method", columns="k", values=["in_sample", "out_of_sample", "time"]).round(2)

# %% [markdown]
# ## 3. SAA convergence: how many scenarios before the IP's optimum is real?
# For each S, seeds are chosen on S scenarios and scored on 1,000 fresh ones, with 3 independent draws per S. With small S, the IP fits noise: its in-sample reach is high and its fresh reach is lower. Under the learned p, one giant live component shows up in almost every scenario. If it happens to be hit in every training scenario anyway, the IP can spend its seeds on small pieces and leave the giant component to luck. Greedy picks a hub first, so it is more robust. The gap between the two closes as S grows.

# %%
rows = []
for net in [data.load_ego(107), data.load_ego(1684)]:
    p = probs.get_probs(net)
    test = cascade.sample_scenarios(net, p, S_TEST, seed=999)
    deg = greedy.degree_seeds(net, K)
    for rep in range(3):
        big = cascade.sample_scenarios(net, p, 800, seed=500 + rep)
        for s_ in [10, 25, 50, 100, 200, 400, 800]:
            train = big.subset(s_)
            for name, seeds in [("IP", ip.solve_ip(train, K)["seeds"]), ("Greedy", greedy.celf(train, K)["seeds"]), ("Degree", deg)]:
                rows.append(dict(network=net.name, S=s_, rep=rep, method=name,
                                 in_sample=train.reach(seeds), out_of_sample=test.reach(seeds)))
saa = pd.DataFrame(rows)
evaluate.save_table(saa, "06_saa_convergence")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, (name, g) in zip(axes, saa.groupby("network", sort=False)):
    for m, gm in g.groupby("method", sort=False):
        a = gm.groupby("S")[["in_sample", "out_of_sample"]].mean()
        l, = ax.plot(a.index, a.out_of_sample, marker="o", ms=3, label=f"{m} (fresh)")
        if m != "Degree":
            ax.plot(a.index, a.in_sample, ls="--", color=l.get_color(), lw=1, label=f"{m} (in-sample)")
    ax.set_xscale("log"); ax.set_xlabel("training scenarios S"); ax.set_title(name); ax.set_ylabel("reach (people)")
axes[0].legend(fontsize=7)
fig.suptitle("SAA convergence: in-sample (dashed) vs fresh-scenario reach (solid)", fontsize=10)
fig.tight_layout(); fig.savefig(config.FIGURES / "06_saa_convergence.png")
saa.groupby(["network", "method", "S"])[["in_sample", "out_of_sample"]].mean().unstack("method").round(1)

# %% [markdown]
# ## 4. HiGHS vs Gurobi (fallback check)
# Same IPs on a few networks with both solvers, 120 s limit. Set `RUN_HIGHS = False` to skip.

# %%
RUN_HIGHS = True
if RUN_HIGHS:
    rows = []
    for eid in [0, 348, 3437, 107]:
        net = data.load_ego(eid); train = cascade.sample_scenarios(net, probs.get_probs(net), S, seed=7)
        M = ip.build_model(train)
        for solver in ["gurobi", "highs"]:
            r = ip.solve_ip(train, K, solver=solver, time_limit=120, model=M)
            rows.append(dict(network=net.name, solver=solver, objective=r["objective"], bound=r["bound"], seconds=r["solve_time"]))
    solvers = pd.DataFrame(rows); evaluate.save_table(solvers, "06_solver_comparison")
    display(solvers.pivot(index="network", columns="solver", values=["objective", "bound", "seconds"]).round(2))

# %% [markdown]
# ## 5. Key experiment
# Notebook 09 asks whether the Part 1 training optimizer changes the seeds. It re-runs the seeding methods under each of the 9 optimizers' $p_{uv}$.
