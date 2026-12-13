# %% [markdown]
# # 11. Whom should we choose when costs vary? (a promotion budget)
#
# Notebooks 06 to 10 give every seed the same price. Here each person has an illustrative fee and the
# seeding IP gets a knapsack constraint instead of a fixed seed count (the budget part of
# `docs/K_People_One_Message_Proposal.pdf`).
#
# * Fees: within each ego network, people are ranked by friend count (degree in the network without the
#   central user), highest first, ties broken by node index (the same stable order as "Highest degree").
#   The first ceil(10% of n) ranks pay \$500, the ranks up to ceil(40% of n) pay \$250, the rest pay \$100
#   (`greedy.tier_costs`). The fees are assumptions, not data.
# * Budgets: \$500, \$1,000 and \$1,500, plus the \$1,000 budget again with the top fee at \$450.
# * Headcount cap: fewer than 10 people (sum of x_u <= MAX_SEEDS = 9) for every method, so a bigger budget
#   has to buy better-connected people instead of more and more \$100 people.
# * Methods: the knapsack IP (`ip.solve_ip(..., costs=, budget=)`, every selected person returned),
#   budget-aware greedy (best of greedy by extra reach per dollar and plain greedy under the budget,
#   `greedy.budget_greedy`), and most friends first (go down the friend-count ranking and add each
#   person who still fits, `greedy.budget_degree_seeds`).
# * Scenarios: the same 200 selection and 1,000 fresh scenarios per network as notebooks 06 and 10.
#
# This notebook only adds results; it does not change notebooks 01 to 10 or their results.

# %%
import os, sys, time, json
sys.path.insert(0, "..")
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from seeding import config, data, probs, cascade, greedy, ip, evaluate

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
S, S_TEST = config.S_TRAIN, config.S_TEST
BUDGETS = [500, 1000, 1500]
FEES = {500: (500.0, 250.0, 100.0), 450: (450.0, 250.0, 100.0)}   # keyed by the top fee
RUNS = [(B, 500) for B in BUDGETS] + [(1000, 450)]
MAX_SEEDS = 9         # fewer than 10 people in every lineup
IP_TIME_LIMIT = 120   # seconds per knapsack solve; the proven gap is saved with every IP row
try:
    import gurobipy  # noqa: F401
    SOLVER = config.SOLVER
except ImportError:
    SOLVER = "highs"  # same IP through scipy.optimize.milp when Gurobi is not installed
EGO_FILTER = [int(e) for e in os.environ.get("EGOS", "").split(",") if e]
TAG = "" if not EGO_FILTER else "_ego" + "_".join(map(str, EGO_FILTER))
print(f"solver={SOLVER} budgets={BUDGETS} max_seeds={MAX_SEEDS} S={S} S_test={S_TEST} p source={config.P_SOURCE}")

# %% [markdown]
# ## 1. Every method at every budget, on all ten ego networks (networks run in parallel)

# %%
def run_network(i_eid):
    i, eid = i_eid  # i matches notebook 06's scenario seeds
    net = data.load_ego(eid)
    p = probs.get_probs(net)
    train = cascade.sample_scenarios(net, p, S, seed=config.SEED + i)
    test = cascade.sample_scenarios(net, p, S_TEST, seed=config.SEED + i + 10_000)
    M = ip.build_model(train)
    rows, seeds = [], {}
    for B, top in RUNS:
        costs = greedy.tier_costs(net, fees=FEES[top])
        r = ip.solve_ip(train, costs=costs, budget=B, max_seeds=MAX_SEEDS, solver=SOLVER, model=M,
                        time_limit=IP_TIME_LIMIT)
        t = time.perf_counter(); g = greedy.budget_greedy(train, costs, B, max_seeds=MAX_SEEDS); tg = time.perf_counter() - t
        t = time.perf_counter(); d = greedy.budget_degree_seeds(net, costs, B, max_seeds=MAX_SEEDS); td = time.perf_counter() - t
        sets = {"Knapsack IP": (r["seeds"], r["solve_time"], r["gap"]),
                "Budget-aware greedy": (g["seeds"], tg, np.nan),
                "Most friends first": (d, td, np.nan)}
        for m, (s, tm, gap) in sets.items():
            c = costs[s]
            rows.append(dict(network=net.name, n=net.n, budget=B, top_fee=top, max_seeds=MAX_SEEDS, method=m,
                             headcount=len(s), total_spend=float(c.sum()),
                             n_top=int((c == FEES[top][0]).sum()), n_mid=int((c == 250).sum()),
                             n_low=int((c == 100).sum()), ip_gap=gap, time=tm,
                             greedy_rule=g["rule"] if m == "Budget-aware greedy" else "",
                             **evaluate.score(s, train, test),
                             selected_ids=" ".join(str(int(net.nodes[j])) for j in sorted(s, key=lambda j: net.nodes[j]))))
            seeds.setdefault(f"{net.name}_B{B}_top{top}", {})[m] = sorted(int(net.nodes[j]) for j in s)
    return rows, seeds

t_all = time.perf_counter()
jobs = [(i, e) for i, e in enumerate(config.EGO_IDS) if not EGO_FILTER or e in EGO_FILTER]
rows, seed_sets = [], {}
with ProcessPoolExecutor(max_workers=min(len(jobs), os.cpu_count() or 1)) as pool:
    for r_, s_ in pool.map(run_network, jobs):
        rows += r_; seed_sets.update(s_)
        print(f"{r_[0]['network']:8s} n={r_[0]['n']:4d} done ({time.perf_counter() - t_all:5.0f}s)")
res = pd.DataFrame(rows)
key = ["network", "budget", "top_fee"]
ip_ref = res[res.method == "Knapsack IP"].set_index(key)
res["pct_of_IP_out_of_sample"] = 100 * res.out_of_sample / res.set_index(key).index.map(ip_ref.out_of_sample)
evaluate.save_table(res, "11_budget_results" + TAG)
(config.RESULTS / f"11_budget_seed_sets{TAG}.json").write_text(json.dumps(seed_sets, indent=1))
print("largest IP gap:", res.ip_gap.max(), " total time", round(time.perf_counter() - t_all), "s")

# %% [markdown]
# ## 2. Summary across networks (each network weighted equally)

# %%
METHODS = ["Knapsack IP", "Budget-aware greedy", "Most friends first"]
summary = (res.groupby(["budget", "top_fee", "method"])
           .agg(fresh_reach=("out_of_sample", "mean"), in_sample=("in_sample", "mean"),
                headcount=("headcount", "mean"), total_spend=("total_spend", "mean"),
                n_top=("n_top", "mean"), n_mid=("n_mid", "mean"), n_low=("n_low", "mean"),
                pct_of_IP_out_of_sample=("pct_of_IP_out_of_sample", "mean"),
                max_ip_gap=("ip_gap", "max"), mean_time_s=("time", "mean"))
           .reset_index())
summary["method"] = pd.Categorical(summary.method, METHODS, ordered=True)
summary = summary.sort_values(["top_fee", "budget", "method"], ascending=[False, True, True]).reset_index(drop=True)
evaluate.save_table(summary.round(4), "11_budget_summary" + TAG)
print(summary[["budget", "top_fee", "method", "fresh_reach", "headcount", "total_spend", "n_top", "n_mid", "n_low"]].round(2))

# %% [markdown]
# ## 3. Per-network reach and the \$450 top-fee check

# %%
print(res[res.top_fee == 500].pivot_table(index="network", columns=["budget", "method"], values="out_of_sample").round(1))
a = res[(res.budget == 1000) & (res.top_fee == 500)].set_index(["network", "method"]).selected_ids
b = res[(res.budget == 1000) & (res.top_fee == 450)].set_index(["network", "method"]).selected_ids
changed = (a != b)
print("lineups that change when the top fee drops to 450 dollars:")
print(changed.groupby(level="method").sum())
print(changed[changed])

# %% [markdown]
# ## 4. Figure
# Left: average fresh-scenario reach at each budget. Right: the average lineup each method bought, by fee tier.

# %%
COL = {"Knapsack IP": "#1f77b4", "Budget-aware greedy": "#2e9e44", "Most friends first": "#7f7f7f"}
TIER = [("n_top", "#d62728", "top 10% (500 dollars)"), ("n_mid", "#ff7f0e", "next 30% (250 dollars)"),
        ("n_low", "#9ecae1", "rest (100 dollars)")]
SHORT = {"Knapsack IP": "IP", "Budget-aware greedy": "Greedy", "Most friends first": "Friends"}
sm = summary[summary.top_fee == 500]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
w = 0.26
for j, m in enumerate(METHODS):
    v = sm[sm.method == m].set_index("budget").fresh_reach.reindex(BUDGETS)
    xs = np.arange(len(BUDGETS)) + (j - 1) * w
    ax[0].bar(xs, v, w, color=COL[m], label=m)
    for x_, y_ in zip(xs, v):
        ax[0].text(x_, y_ + 1, f"{y_:.1f}", ha="center", fontsize=7)
lo = 10 * np.floor(sm.fresh_reach.min() / 10) - 10
ax[0].set(xticks=range(len(BUDGETS)), xticklabels=["\N{DOLLAR SIGN}500", "\N{DOLLAR SIGN}1,000", "\N{DOLLAR SIGN}1,500"],
          ylim=(lo, sm.fresh_reach.max() + 8), xlabel="budget", ylabel="people reached (fresh scenarios)",
          title="Average reach over the ten networks")
ax[0].legend(fontsize=8, loc="upper left")
xs, labels = [], []
for bi, B in enumerate(BUDGETS):
    for j, m in enumerate(METHODS):
        xs.append(bi * 3.6 + j); labels.append(SHORT[m])
stack = np.zeros(len(xs))
for tcol, c, lab in TIER:
    vals = np.array([sm[(sm.budget == B) & (sm.method == m)][tcol].iloc[0] for B in BUDGETS for m in METHODS])
    ax[1].bar(xs, vals, 0.8, bottom=stack, color=c, label=lab.replace(" dollars)", ")").replace("(", "(\N{DOLLAR SIGN}"))
    stack += vals
ax[1].set_xticks(xs, labels, fontsize=7)
for bi, B in enumerate(BUDGETS):
    ax[1].text(bi * 3.6 + 1, stack.max() * 1.02, f"\N{DOLLAR SIGN}{B:,}", ha="center", fontsize=8, fontweight="bold")
ax[1].set(ylim=(0, stack.max() * 1.42), ylabel="people bought (average)", title="Lineups by fee tier")
ax[1].legend(fontsize=8, loc="upper center", ncol=3, frameon=False)
fig.savefig(config.FIGURES / f"11_budget{TAG}.png", dpi=170, bbox_inches="tight")
