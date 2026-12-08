# %% [markdown]
# # 07. Gradient methods on the relaxed seeding problem (Part 2, Person 2)
#
# Relax $x\in\{0,1\}^n,\ \sum x = k$ to $q\in[0,1]^n,\ \sum q = k$ and maximize the **multilinear extension** of the SAA reach over the same $S$ scenarios:
# $$F(q) = \tfrac1S\sum_{s,c} w_{sc}\Big(1-\prod_{u\in c}(1-q_u)\Big),\qquad \frac{\partial F}{\partial q_u} = \tfrac1S\sum_s w_{s,c(u)}\prod_{i\in c(u),\,i\ne u}(1-q_i).$$
# $F$ and $\nabla F$ are exact (no simulation noise) and cost one pass over the scenario table. $F$ is **not concave** (it is DR-submodular), so start point and step size matter.
#
# Methods (all in `seeding/relax.py`, each ends with top-k rounding):
# * **Projected gradient ascent (PGD)** and **Nesterov / FISTA momentum**: class methods. Projection onto the capped simplex by bisection.
# * **Adam** (outside class), projected.
# * **Frank-Wolfe**: the linear oracle picks the top-k gradient coordinates. The *continuous greedy* variant (start at 0, add $v_t/T$) keeps the $1-1/e$ guarantee. Classic FW (step $2/(t+2)$) is shown too.
# * SPSA on $F$ is in notebook 08.
#
# Step sizes are written as $\eta/g_{max}$, where $g_{max}=\max_u \partial F/\partial q_u(0)$ (the largest expected live component), so one $\eta$ works across networks of very different size.

# %%
import sys, time
sys.path.insert(0, "..")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from seeding import config, data, probs, cascade, greedy, ip, relax, evaluate

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
K, S, S_TEST = config.K, config.S_TRAIN, config.S_TEST
egos = data.load_all_egos()

METHODS = {
    "PGD":               lambda F: relax.projected_gradient(F, K, step=1.0 / F.gmax, iters=300),
    "Nesterov":          lambda F: relax.nesterov(F, K, step=1.0 / F.gmax, iters=300),
    "Adam":              lambda F: relax.adam(F, K, step=0.01, iters=300),
    "Continuous greedy": lambda F: relax.frank_wolfe(F, K, iters=300, variant="continuous_greedy"),
    "Frank-Wolfe":       lambda F: relax.frank_wolfe(F, K, iters=300, variant="classic"),
}

# %% [markdown]
# ## 1. Every method on all 10 ego networks
# Same training scenarios (same random seeds) as notebook 06, so "% of IP" compares against the exact SAA optimum. `F_relaxed` is $F(q)$ before rounding, `F_rounded` the in-sample reach after top-k rounding (they differ when rounding loses value).

# %%
rows = []
for i, (eid, net) in enumerate(egos.items()):
    p = probs.get_probs(net)
    train = cascade.sample_scenarios(net, p, S, seed=config.SEED + i)
    test = cascade.sample_scenarios(net, p, S_TEST, seed=config.SEED + i + 10_000)
    r_ip = ip.solve_ip(train, K)
    t = time.perf_counter(); g = greedy.celf(train, K)
    base = [("IP", r_ip["seeds"], r_ip["solve_time"] + r_ip["build_time"], np.nan),
            ("Greedy (CELF)", g["seeds"], g["time"], np.nan)]
    for name, seeds, sec, frel in base:
        rows.append(dict(network=net.name, method=name, time=sec, F_relaxed=frel, **evaluate.score(seeds, train, test)))
    for name, fn in METHODS.items():
        F = relax.Multilinear(train)
        r = fn(F)
        rows.append(dict(network=net.name, method=name, time=r["time"], F_relaxed=r["F_relaxed"],
                         grad_evals=F.n_g, **evaluate.score(r["seeds"], train, test)))
    print(net.name, "done")
res = pd.DataFrame(rows)
ipv = res[res.method == "IP"].set_index("network")
res["pct_of_IP"] = 100 * res.in_sample / res.network.map(ipv.in_sample)
res["pct_of_IP_oos"] = 100 * res.out_of_sample / res.network.map(ipv.out_of_sample)
res["speedup_vs_IP"] = res.network.map(ipv.time) / res.time
evaluate.save_table(res, "07_relaxation_results")
res.pivot(index="network", columns="method", values="pct_of_IP").round(2)

# %%
summ = (res.groupby("method").agg(mean_pct_of_IP=("pct_of_IP", "mean"), worst_pct_of_IP=("pct_of_IP", "min"),
                                  mean_pct_of_IP_fresh=("pct_of_IP_oos", "mean"), mean_time_s=("time", "mean"),
                                  median_speedup_vs_IP=("speedup_vs_IP", "median"))
        .sort_values("mean_pct_of_IP", ascending=False).round(3))
evaluate.save_table(summ.reset_index(), "07_relaxation_summary")
summ

# %% [markdown]
# ### Rounding loss: $F(q)$ before rounding vs reach after

# %%
rl = res.dropna(subset=["F_relaxed"]).assign(rounding_change_pct=lambda d: 100 * (d.in_sample - d.F_relaxed) / d.F_relaxed)
rl.pivot(index="network", columns="method", values="rounding_change_pct").round(2)

# %% [markdown]
# ## 2. Convergence curves (optimizer study)
# $F$ vs iterations and vs wall-clock time on ego 107 (largest ego network, learned p) and the combined graph (flat p = 0.01), for 3 step sizes per method and 3 independent scenario draws (shaded = min to max over draws). The dashed line is the IP optimum of the first draw.

# %%
SWEEP = {
    "PGD":               [("η=0.3", lambda F: relax.projected_gradient(F, K, step=0.3 / F.gmax, iters=300)),
                          ("η=1",   lambda F: relax.projected_gradient(F, K, step=1.0 / F.gmax, iters=300)),
                          ("η=3",   lambda F: relax.projected_gradient(F, K, step=3.0 / F.gmax, iters=300))],
    "Nesterov":          [("η=0.3", lambda F: relax.nesterov(F, K, step=0.3 / F.gmax, iters=300)),
                          ("η=1",   lambda F: relax.nesterov(F, K, step=1.0 / F.gmax, iters=300)),
                          ("η=3",   lambda F: relax.nesterov(F, K, step=3.0 / F.gmax, iters=300))],
    "Adam":              [("lr=0.003", lambda F: relax.adam(F, K, step=0.003, iters=300)),
                          ("lr=0.01",  lambda F: relax.adam(F, K, step=0.01, iters=300)),
                          ("lr=0.03",  lambda F: relax.adam(F, K, step=0.03, iters=300))],
    "Continuous greedy": [("T=50",  lambda F: relax.frank_wolfe(F, K, iters=50)),
                          ("T=100", lambda F: relax.frank_wolfe(F, K, iters=100)),
                          ("T=300", lambda F: relax.frank_wolfe(F, K, iters=300))],
}
curves, finals = [], []
for net in [egos[107], data.load_combined()]:
    p = probs.get_probs(net)
    for rep in range(3):
        train = cascade.sample_scenarios(net, p, S, seed=700 + rep)
        if rep == 0:
            ip_opt = ip.solve_ip(train, K)["objective"]
        for meth, variants in SWEEP.items():
            for label, fn in variants:
                F = relax.Multilinear(train); r = fn(F)
                h = pd.DataFrame(r["history"]).assign(network=net.name, method=meth, setting=label, rep=rep)
                curves.append(h)
                finals.append(dict(network=net.name, method=meth, setting=label, rep=rep, F_relaxed=r["F_relaxed"],
                                   F_rounded=r["F_rounded"], time=r["time"], ip_opt=ip_opt if rep == 0 else np.nan))
        if rep == 0:
            curves.append(pd.DataFrame(dict(network=[net.name], method=["IP"], F=[ip_opt])))
curves = pd.concat(curves, ignore_index=True); finals = pd.DataFrame(finals)
evaluate.save_table(curves, "07_convergence_curves"); evaluate.save_table(finals, "07_step_size_sweep")

# %%
def plot_curves(net_name, x="iter"):
    c = curves[curves.network == net_name]
    ip_opt = c[c.method == "IP"].F.iloc[0]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4), sharey=True)
    for ax, meth in zip(axes, SWEEP):
        cm = c[c.method == meth]
        for label, g in cm.groupby("setting", sort=False):
            band = g.groupby("iter").agg(lo=("F", "min"), hi=("F", "max"), mid=("F", "median"), t=("time", "median"))
            xs = band.index if x == "iter" else band.t
            l, = ax.plot(xs, band.mid, label=label); ax.fill_between(xs, band.lo, band.hi, alpha=0.2, color=l.get_color())
        ax.axhline(ip_opt, color="k", ls="--", lw=1)
        ax.set_title(meth); ax.set_xlabel("iteration" if x == "iter" else "seconds"); ax.legend(fontsize=7)
        if x == "time": ax.set_xscale("log")
    axes[0].set_ylabel("F(q)  (expected reach)")
    lo = c[c.method != "IP"].F.quantile(0.05)
    axes[0].set_ylim(max(0, lo), ip_opt * 1.03)
    fig.suptitle(f"{net_name}: convergence of F on the relaxation (dashed = IP optimum)", fontsize=10)
    fig.tight_layout(); fig.savefig(config.FIGURES / f"07_convergence_{net_name}_{x}.png")

plot_curves("ego107"); plot_curves("combined"); plot_curves("combined", x="time")

# %%
sw = finals.groupby(["network", "method", "setting"], sort=False)[["F_relaxed", "F_rounded", "time"]].mean()
ipo = finals.dropna(subset=["ip_opt"]).groupby("network").ip_opt.first()
sw["rounded_pct_of_IP_draw0"] = (100 * finals[finals.rep == 0].set_index(["network", "method", "setting"]).F_rounded
                                 / finals[finals.rep == 0].network.map(ipo).values)
sw.round(3)

# %% [markdown]
# ## 3. Start point matters (F is not concave)
# PGD and Nesterov from $q=0$ (default) vs from the uniform point $q=k/n$. At the uniform point every big live component is already "covered" with high probability, so its members get tiny gradients and the iterates drift toward isolated people.

# %%
rows = []
for net in [egos[107], egos[1684], egos[0]]:
    p = probs.get_probs(net)
    train = cascade.sample_scenarios(net, p, S, seed=11)
    ip_opt = ip.solve_ip(train, K)["objective"]
    for start in ["zero", "uniform"]:
        q0 = None if start == "zero" else "uniform"
        for name, fn in [("PGD", relax.projected_gradient), ("Nesterov", relax.nesterov)]:
            F = relax.Multilinear(train); r = fn(F, K, iters=300, q0=q0)
            rows.append(dict(network=net.name, start=start, method=name, pct_of_IP=100 * r["F_rounded"] / ip_opt))
start_df = pd.DataFrame(rows); evaluate.save_table(start_df, "07_start_point")
start_df.pivot_table(index=["network", "method"], columns="start", values="pct_of_IP").round(2)

# %% [markdown]
# ## 4. Adam: why the raw gradient fails
# Every coordinate of $\nabla F$ is positive. Adam divides each coordinate by its own running RMS, so all coordinates take nearly the same step and the projection then cancels it: Adam on the raw gradient barely moves. Feeding Adam the gradient minus its mean (its part along the plane $\sum q = k$, `tangent=True`, the default above) helps but is still well behind PGD, because the per-coordinate scaling throws away the magnitude information that ranks people.

# %%
rows = []
for net in [egos[107], egos[0]]:
    p = probs.get_probs(net)
    train = cascade.sample_scenarios(net, p, S, seed=12); ip_opt = ip.solve_ip(train, K)["objective"]
    for tangent in [False, True]:
        for lr in [0.003, 0.01, 0.03, 0.1]:
            F = relax.Multilinear(train); r = relax.adam(F, K, step=lr, iters=300, tangent=tangent)
            rows.append(dict(network=net.name, gradient="tangent (g - mean g)" if tangent else "raw", lr=lr,
                             pct_of_IP=100 * r["F_rounded"] / ip_opt))
adam_df = pd.DataFrame(rows); evaluate.save_table(adam_df, "07_adam")
adam_df.pivot_table(index=["network", "gradient"], columns="lr", values="pct_of_IP").round(1)
