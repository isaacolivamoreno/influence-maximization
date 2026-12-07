     1|# IEOR 240 project plan
     2|
     3|Due Wed Dec 16, 2026 on Gradescope: report (3–6 pages + appendix) and a 5–10 minute video. Both ideas are in the guidelines' own example list, so either one is allowed.
     4|
     5|## Recommendation
     6|
     7|**Update (Dec 7, later): this is now one merged plan.** It combines the group's project guide ("Who Should We Seed? How Training Choices Shape Influence Maximization on Facebook") with the combined plan below. The next section is the plan to follow. The older sections further down are kept as background.
     8|
     9|## Merged plan (follow this)
    10|
    11|**Backbone: the group guide, unchanged.** Part 1 trains logistic regression on each of the 10 ego networks to predict friendship from shared profile features, using 9 optimizers. The bridge turns each model into pass-on probabilities p\_uv = s · σ(w·x\_uv). Part 2 samples cascade scenarios and picks k = 10 seeds with the Gurobi IP and greedy. The key experiment asks whether the Part 1 optimizer changes the Part 2 decision. Keep the guide's steps 0–10, schedule, role split, and code. This plan only adds to them.
    12|
    13|### What the merge adds to the group guide
    14|
    15|1. **Gradient methods also choose the seeds, not only the training.** The guide's optional "SPSA for seeding" becomes a full method family. Relax x to q ∈ \[0,1\] with Σq = k. Expected reach over the same S scenarios then has an exact formula (the multilinear extension): F(q) = (1/S) Σ\_s Σ\_components size · (1 − Π\_{i in component}(1 − q\_i)). Its gradient is also exact and cheap, so there is no simulation noise. Run projected gradient ascent and Nesterov (class), Frank–Wolfe / "continuous greedy" (outside class, keeps the 63% guarantee), and SPSA on it, then take the top-k q's. That way the 9-optimizer comparison shows up in **both** halves of the pipeline. Pilot: projected gradient got within 0.1% of the IP optimum about 100× faster.
    16|2. **Keep SPSA low-dimensional, or it fails.** In the pilot, SPSA over all 4,039 seeding variables barely moved from its start, and Adam on the relaxation needed careful tuning. Two fixes to test:
    17|   - SPSA only over a candidate list, e.g. the top 100 by degree. The guide already suggests this list for the IP.
    18|   - SPSA over a 4–6 number seeding rule: score = θ₁·degree + θ₂·PageRank + θ₃·core number + θ₄·degree-discount, seed the top 10. Tune θ on 5 ego networks and test on the other 5. This is the "we only have a simulator" story. The same dimension effect matters in Part 1. Ego networks have from a few dozen to roughly 500 feature columns, so SPSA's gap to the gradient methods should grow with the column count. Plot it.
    19|3. **Pilot evidence that the guide's design choices are right.**
    20|   - Component trick: 23.8 million nonzeros with one variable per person, versus 81 thousand with one per component. Solves in about 2 seconds instead of not at all.
    21|   - Greedy was within 0.5% of the IP optimum in every pilot run, so expect question (3)'s answer to be "very close, much faster."
    22|   - Fresh-scenario evaluation matters: with only 50 scenarios, the IP's "optimal" seeds were no better than top-degree on fresh cascades. The guide's 100–200 scenarios plus 1,000 fresh ones is the right call. Also show reach vs S as a small extra plot.
    23|   - Training: in the pilot on convex logistic regression, GD, Nesterov, SGD, Adam and SPSA all landed close together. This matches the guide's expectation that methods differ mostly in speed and robustness, not final AUC.
    24|4. **Robustness check (optional):** re-score all seed sets under a different spread rule (e.g. linear threshold) that none of the methods optimized for.
    25|
    26|### Small fixes to the guide's code
    27|
    28|- `solve_ip` calls `np.flatnonzero(lab == c)` once per component. That scans every user for every component, which is slow on bigger graphs. Group members once per scenario with `np.argsort(lab)` and `np.split`.
    29|- The pip `gurobipy` license (about 2,000 variables) will fail even on one ego network with S = 100, which has thousands of component variables. Getting the academic license on Tue Dec 8 is the top setup priority. Fallback if it fails: HiGHS (`pip install highspy`), which solved the pilot IPs in 1–35 s.
    30|- The relaxed method's top-k rounding can drop value. Report F(q) before rounding next to reach after rounding.
    31|
    32|### Updated key questions
    33|
    34|1. Which optimizer is consistently best for **training** (speed, loss, AUC) across the 10 ego networks? *(guide)*
    35|2. Does the training optimizer change the **seeds** chosen or their reach? *(guide)*
    36|3. How close does greedy get to the IP, and how much faster is it? *(guide)*
    37|4. **New:** Can gradient methods on the relaxed seeding problem match the IP and greedy? Does SPSA work there only when the problem is low-dimensional?
    38|
    39|### Role split with the additions (4 people)
    40|
    41|A: data, pairs, probabilities, simulation (as in the guide). B: the 6 class optimizers plus the runner and plots, reused for the seeding relaxation. C: Adam, L-BFGS, SPSA in both halves, plus the SPSA seeding-rule experiment. D: Gurobi IP, greedy/CELF, evaluation, key experiment. The schedule is unchanged. The new seeding-relaxation work fits on Fri Dec 11 to Sat Dec 12, alongside the existing milestones.
    42|
    43|## Combined project (recommended)
    44|
    45|**Working title:** "Choosing who to tell: exact, greedy, gradient and gradient-free optimization for influence maximization on Facebook."
    46|
    47|**Big question:** You want k people to start a message (a campus health campaign, a product launch). You can solve this exactly as an IP, approximately with greedy, or by relaxing it to a smooth problem and running gradient methods. When you only have a black-box simulator, you can use SPSA. Which approach is best, and does that change with the setting? This is topic 2's practical problem answered with topic 1's methods.
    48|
    49|### One problem, four ways to solve it
    50|
    51|Everything optimizes the same SAA objective: average reach over R sampled cascade scenarios (Model 2 in Option A), with exactly k seeds.
    52|
    53|1. **Exact (class):** max-coverage IP solved by branch and bound, plus its LP relaxation as an upper bound.
    54|2. **Combinatorial (outside class):** greedy and lazy greedy (CELF), with the 1 − 1/e guarantee from submodularity.
    55|3. **Continuous relaxation solved with gradient methods (topic 1 inside topic 2).** Replace binary x with probabilities x ∈ \[0,1\], Σx = k. The smooth objective is the multilinear extension, F(x) = Σ\_C w\_C (1 − Π\_{u∈C}(1 − x\_u)). That is the expected reach if each person is seeded independently with probability x\_u. Its gradient has a closed form. Optimize it with:
    56|   - projected gradient ascent and Nesterov / momentum (class),
    57|   - Adam (outside class),
    58|   - Frank–Wolfe, also called "continuous greedy," which keeps the 1 − 1/e guarantee (outside class),
    59|   - SPSA using only values of F, no gradients (class, gradient-free). Then round x to k seeds (top-k, or randomized / pipage rounding as a stretch).
    60|4. **Black-box policy search with SPSA (the practical angle).** Real spread models are messier than any IP can capture: thresholds, people who only share once, time decay. Assume you only have a simulator. Score each person as θ₁·degree + θ₂·PageRank + θ₃·core number + θ₄·clustering, and seed the top k. Then use SPSA to tune the 4–6 θ's from simulated spread alone. This is the setting where SPSA is the right tool, and the low dimension is what makes it work.
    61|
    62|### "Different data" (topic 1's consistency question)
    63|
    64|The SNAP download also includes the **10 separate ego networks** (`facebook.tar.gz`, 50 to 1,000 people each) as well as the combined 4,039-person graph. Use them as 10 datasets, and vary k and p. Then answer "is any single method consistently best?" with a win/loss table across all settings. For the policy-search method, train θ on some ego networks and test it on the others. That shows whether a learned seeding rule transfers to a new community.
    65|
    66|### Pilot of the combined version (synthetic 4,039-node stand-in, p = 0.01, R = 50, k = 25)
    67|
    68|| Method | In-sample reach | Reach on 500 fresh cascades | Time |
    69|| --- | --- | --- | --- |
    70|| IP (exact, HiGHS) | 283.3 (optimal) | 277.8 | 35 s |
    71|| Projected gradient on F + top-k | 283.0 | 276.6 | 0.3 s |
    72|| Greedy | 281.7 | 276.9 | 0.3 s |
    73|| Frank–Wolfe (continuous greedy) + top-k | 277.6 | 280.3 | 0.1 s |
    74|| Top-k by degree | 277.5 | 280.6 | 0 s |
    75|| Adam on F (lr 0.2, untuned) | 245.1 | 252.5 | 0.3 s |
    76|| SPSA on F, all 4,039 coordinates (untuned) | 87.6 | 97.8 | 4 s |
    77|
    78|**What the pilot already shows, and why it makes a good report:**
    79|
    80|- **The relaxation works.** Plain projected gradient got within 0.1% of the IP optimum, about 100 times faster.
    81|- **Optimizer choice matters.** Adam's per-coordinate scaling did not suit this constrained problem as set up, and SPSA in 4,039 dimensions barely moved from its starting point. In topic 1's language: gradient-free methods break down in high dimension. The low-dimensional SPSA policy search (method 4) is the fix to test. Step-size tuning was minimal here, so a proper tuning study is part of the project.
    82|- **In-sample winners aren't out-of-sample winners.** With only R = 50 scenarios, the "optimal" IP seeds did no better on fresh cascades than simple degree ranking. Sweeping R (SAA convergence) turns that into a clean finding.
    83|
    84|### Experiments (keep the grid small)
    85|
    86|1. Combined graph: k ∈ {10, 25, 50}, p ∈ {0.005, 0.01, 0.02}, R ∈ {50, 200}. All methods; in-sample value, fresh-cascade reach, runtime, and the IP's optimality gap.
    87|2. Optimizer study on F: convergence curves (F vs iterations and vs function evaluations) for PGD, Nesterov, Adam, Frank–Wolfe and SPSA, with 2–3 step sizes each and 3 seeds.
    88|3. SPSA policy search: train on 5 ego networks, test on the other 5. Compare against greedy run directly on each test network.
    89|4. Robustness: evaluate everything under a different spread model (e.g., linear threshold) that the IP did not optimize for.
    90|
    91|### Who does what (for a group of 3–6)
    92|
    93|- Data and cascade simulator, plus the 10 ego networks.
    94|- IP / LP and greedy / CELF.
    95|- Continuous relaxation: gradient methods and Frank–Wolfe.
    96|- SPSA (both versions) and the tuning study.
    97|- Figures, report, video (everyone reviews).
    98|
    99|### How it maps to the grading
   100|
   101|- **Problem setup:** one clear formulation (the max-coverage IP and its SAA version) with a real use case.
   102|- **Methodology:** class methods (IP, LP relaxation, projected gradient, Nesterov, SPSA) plus outside-class methods (greedy/CELF and submodularity, multilinear extension, Frank–Wolfe, Adam, policy search).
   103|- **Results:** a "which method wins when" table, convergence plots, and the in-sample vs out-of-sample gap.
   104|- **Video:** network picture with each method's seeds highlighted, then one convergence plot.
   105|
   106|## Option A (recommended): influence maximization on ego-Facebook
   107|
   108|**Data.** SNAP ego-Facebook, `facebook_combined.txt.gz`: 4,039 people, 88,234 undirected friendships, average clustering 0.61. One edge list file, no cleaning needed.
   109|
   110|**Model 1, deterministic 1-hop coverage (warm-up).** A seed reaches itself and its friends. Variables x\_u = 1 if u is a seed, y\_v = 1 if v is reached.
   111|
   112|max Σ\_v y\_v  s.t.  y\_v ≤ Σ\_{u ∈ N\[v\]} x\_u for all v,  Σ\_u x\_u = k,  x binary, 0 ≤ y ≤ 1.
   113|
   114|Size: 8,078 variables, about 180k nonzeros.
   115|
   116|**Model 2, stochastic cascade (main model).** Independent cascade: each friendship passes the message with probability p. Sample R scenarios (keep each edge with probability p). In each scenario a seed reaches its whole connected component. Maximize the average reach over scenarios: a sample average approximation (SAA) of expected spread, which is still a max-coverage IP.
   117|
   118|**Key modeling trick (worth a paragraph in the report).** Write one y variable per (scenario, component), weighted by component size, instead of one per (scenario, person). In the pilot this cut the IP from 23.8 million nonzeros (unsolvable) to 81 thousand (solved in about 2 seconds).
   119|
   120|**Methods to compare.**
   121|
   122|- From class: the IP solved by branch and bound (Gurobi or HiGHS), and its LP relaxation (bound and integrality gap).
   123|- Outside class: the greedy algorithm with its (1 − 1/e) guarantee from submodularity, and lazy greedy (CELF), which gives the same answer much faster.
   124|- Simple baselines: top-k by degree, top-k by PageRank, random.
   125|- Optional stretch: reverse-reachable-set sampling (RIS / IMM), or the 1-hop IP with different branching or cut settings.
   126|
   127|**Experiments.**
   128|
   129|1. k ∈ {5, 10, 25, 50, 100}, p ∈ {0.005, 0.01, 0.02}, R ∈ {20, 50, 200}.
   130|2. For each: in-sample value and runtime of IP, LP, greedy, CELF, heuristics; IP gap at a time limit.
   131|3. Out-of-sample: score every seed set on 1,000 fresh simulated cascades. This shows whether the "optimal" IP seeds really beat greedy, or only overfit the R sampled scenarios.
   132|4. How does the answer change as R grows (SAA convergence)?
   133|
   134|**Metrics.** Expected reach (people), % of IP optimum, runtime, LP gap, out-of-sample reach with 95% CI, overlap between IP and greedy seed sets.
   135|
   136|**Pilot results (synthetic stand-in).** SNAP is blocked from my sandbox, so I used a synthetic graph with the same node and edge counts (4,039 / 87,941). Its clustering is 0.10, lower than the real 0.61, so rerun on the real file. HiGHS solver, time limit 60–300 s.
   137|
   138|| Model | k | Greedy | IP optimum | LP bound | Greedy / IP | IP time |
   139|| --- | --- | --- | --- | --- | --- | --- |
   140|| 1-hop | 5 | 2530 | 2530 | 2580 | 100% | 11 s |
   141|| 1-hop | 10 | 3207 | 3207 | 3420 | 100% | 293 s |
   142|| IC p=0.02, R=20 | 10 | 1129.5 | 1133.4 | 1133.4 | 99.7% | 1.3 s |
   143|| IC p=0.02, R=20 | 50 | 1239.7 | 1246.2 | 1246.2 | 99.5% | 2.5 s |
   144|| IC p=0.01, R=50 | 10 | 183.0 | 183.0 | 186.9 | 100% | 18 s |
   145|| IC p=0.01, R=50 | 50 | 380.3 | 380.4 | 380.7 | 99.96% | 29 s |
   146|
   147|What this tells you: (a) the scenario IP is very solvable with the aggregation trick; (b) the 1-hop IP is the hard one (5 minutes at k = 10, with a 7% LP gap), so k ≥ 25 needs Gurobi with an academic license or a time limit; (c) greedy is within 0.5% of optimal, far above its 63% worst-case guarantee. That gap between theory and practice is a good discussion point. Use Gurobi (free academic license) for the real runs; it will be much faster than HiGHS.
   148|
   149|**Story for the report and video.** "Is exact optimization worth it for picking influencers?" The IP proves how good greedy is; greedy scales; the SAA view explains when the IP's optimum is real versus noise.
   150|
   151|## Option B (backup): gradient methods vs. SPSA for training ML models
   152|
   153|**Pilot.** L2-regularized logistic regression on three datasets, 3 seeds each. SPSA got about 20× more loss evaluations than GD got gradients.
   154|
   155|| Dataset | GD | Nesterov | SGD | Adam | SPSA |
   156|| --- | --- | --- | --- | --- | --- |
   157|| Breast cancer (d = 30), loss | 0.067 | 0.060 | 0.076 | 0.061 | 0.078 |
   158|| Digits 0–4 vs 5–9 (d = 64), loss | 0.249 | 0.248 | 0.248 | 0.252 | 0.264 |
   159|| Synthetic (d = 200), loss | 0.299 | 0.299 | 0.302 | 0.319 | 0.305 |
   160|
   161|Takeaway: on a smooth convex model every method lands in nearly the same place, so the comparison is dull. To make it interesting:
   162|
   163|- **Models:** logistic regression (convex) and a small MLP (nonconvex), optionally a linear SVM (nonsmooth hinge loss).
   164|- **Datasets:** breast cancer, digits or MNIST, covertype or adult (larger n), and one synthetic dataset where you control the dimension d.
   165|- **Methods:** from class GD, SGD, momentum/Nesterov; outside class Adam, AdaGrad/RMSProp, L-BFGS; gradient-free SPSA, plus a variant such as averaged-SPSA or one-sided SPSA.
   166|- **Key experiment:** fix a budget of function evaluations and plot loss vs. budget, then sweep d. SPSA's error grows with dimension, which is the main finding to show.
   167|- **Metrics:** final training loss, test accuracy, wall-clock time, sensitivity to the step-size choice, variance across seeds.
   168|
   169|The formulation is just empirical risk minimization, so most of the grade rides on experiments and analysis. That is why Option A is safer.
   170|
   171|## How Option A maps to the grading
   172|
   173|- **Problem setup:** viral marketing or public-health messaging with a fixed number of seeds; formulation as max-coverage IP and its SAA version.
   174|- **Methodology:** IP and LP relaxation (class); greedy and CELF with the submodularity guarantee (outside class); component-aggregation formulation (custom).
   175|- **Results:** in-sample optimality gap, runtime scaling in k, out-of-sample spread, what you would do next (RIS for larger graphs, directed or weighted edges).
   176|- **Video:** network picture with seeds highlighted, plus one plot of reach vs. k for each method.
   177|
   178|## Suggested schedule (9 days)
   179|
   180|- Dec 7–8: download data, code the IP, greedy, and the cascade simulator.
   181|- Dec 9–11: run the experiment grid on Gurobi.
   182|- Dec 12–13: out-of-sample evaluation and figures.
   183|- Dec 14–15: write the report and record the video.
   184|- Dec 16: submit.
   185|