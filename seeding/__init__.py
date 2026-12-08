"""Part 2 (seeding) code for the IEOR 240 project.

Modules
-------
config   shared settings (p placeholder, k, scenario counts, solver)
data     load the SNAP ego-Facebook graphs
probs    flat p placeholder and the loader for Person 1's learned p_uv
cascade  independent-cascade simulator via live-edge scenarios (SAA)
ip       max-coverage IP / LP in Gurobi or HiGHS
greedy   greedy, CELF, and baseline heuristics
relax    multilinear relaxation + PGD, Nesterov, Adam, Frank-Wolfe, SPSA
spsa     generic SPSA and the low-dimensional seeding-rule search
"""
from . import cascade, config, data, greedy, ip, probs, relax, spsa  # noqa: F401
