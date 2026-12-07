"""Code for the INDENG 240 group final project (combined project, see docs/project_plan.md).

Choosing who to tell: exact, greedy, gradient and gradient-free optimization for
influence maximization on Facebook.

One problem, the sample-average (SAA) influence-maximization problem: pick exactly k
seeds that maximize the average number of people reached over R sampled
independent-cascade scenarios. Four ways to solve it:

1. exact_ip     max-coverage IP (Gurobi, with a HiGHS fallback) and its LP relaxation bound
2. greedy       greedy and lazy greedy (CELF)
3. relaxation   multilinear extension F(x) with projected gradient, Nesterov, Adam,
                Frank-Wolfe and SPSA, then round to k seeds
4. policy       SPSA tunes a low-dimensional scoring rule theta . features

Modules
-------
data        load the combined SNAP graph and the 10 ego networks
cascades    live-edge scenarios, component aggregation, reach, linear threshold
exact_ip    aggregated max-coverage IP and LP relaxation
greedy      greedy, CELF
relaxation  multilinear extension value and gradient, capped-simplex projection, optimizers
policy      node features and SPSA policy search over scoring weights
baselines   top-k degree, top-k PageRank, random
evaluate    in-sample value, out-of-sample reach with 95% CI, seed overlap
plots       figures
"""

__version__ = "0.2.0"
