"""Max-coverage IP for the SAA seeding problem.

    max  (1/S) sum_{s,c} size_{s,c} * y_{s,c}
    s.t. y_{s,c} <= sum_{u in c} x_u      for every scenario s, component c
         sum_u x_u = k,  x binary,  0 <= y <= 1

Budget mode (costs and budget given): the cardinality constraint is replaced
by the knapsack constraint  sum_u c_u x_u <= B,  so the solver may pick any
affordable headcount, and every selected person is returned. An optional
max_seeds adds the headcount cap  sum_u x_u <= max_seeds.

Size reductions (all exact):
 1. One y per (scenario, component), weighted by component size, instead of
    one per (scenario, person). This is the trick from the pilot.
 2. A component with exactly one candidate u needs no y: at the optimum
    y = x_u, so its size is added to x_u's objective coefficient. At small p
    most components are singletons, so most y's disappear.
 3. Components (in any scenario) with the same candidate member set share
    one y whose weight is the sum of their sizes.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from . import config
from .cascade import Scenarios


@dataclass
class CoverageModel:
    cand: np.ndarray          # candidate node indices (x variables)
    a: np.ndarray             # objective coefficient on each x (already / S)
    w: np.ndarray             # objective coefficient on each y (already / S)
    A: csr_matrix             # (n_y, n_cand) membership: y_j <= A_j x
    stats: dict = field(default_factory=dict)


def naive_size(sc: Scenarios) -> dict:
    """Size of the formulation with one y per (scenario, person)."""
    nnz = int((sc.size ** 2).sum()) + sc.n
    return dict(n_vars=sc.S * sc.n + sc.n, nnz=nnz)


def build_model(sc: Scenarios, cand=None) -> CoverageModel:
    cand = np.arange(sc.n) if cand is None else np.asarray(cand, dtype=np.int64)
    S = sc.S
    sub = sc.cid[:, cand]                           # (S, nc) component of each candidate
    flat = sub.ravel()
    col = np.tile(np.arange(len(cand)), S)
    cnt = np.bincount(flat, minlength=sc.n_components)
    single = cnt[flat] == 1
    a = np.bincount(col[single], weights=sc.size[flat[single]], minlength=len(cand)) / S

    multi = ~single
    order = np.lexsort((col[multi], flat[multi]))
    comp_m, col_m = flat[multi][order], col[multi][order]
    groups = {}
    if len(comp_m):
        starts = np.flatnonzero(np.r_[True, comp_m[1:] != comp_m[:-1]])
        ends = np.r_[starts[1:], len(comp_m)]
        for st, en in zip(starts, ends):
            key = col_m[st:en].tobytes()
            groups[key] = groups.get(key, 0.0) + sc.size[comp_m[st]]
    rows, cols, w = [], [], []
    for j, (key, wt) in enumerate(groups.items()):
        members = np.frombuffer(key, dtype=np.int64)
        rows.extend([j] * len(members))
        cols.extend(members.tolist())
        w.append(wt / S)
    A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(w), len(cand)))
    stats = dict(n_x=len(cand), n_y=len(w), nnz=A.nnz + len(cand),
                 naive_nnz=naive_size(sc)["nnz"],
                 component_only_nnz=int(cnt[cnt > 0].sum()) + len(cand))
    return CoverageModel(cand, a, np.asarray(w), A, stats)


def solve_ip(sc: Scenarios, k: int | None = None, cand=None, solver: str | None = None,
             relax: bool = False, time_limit: float | None = None,
             mip_gap: float | None = None, verbose: bool = False, model: CoverageModel | None = None,
             costs=None, budget: float | None = None, max_seeds: int | None = None) -> dict:
    """Solve the SAA max-coverage IP (or its LP relaxation with relax=True).

    Cardinality mode (default): exactly k seeds, sum_u x_u = k.
    Budget mode: pass `costs` (one fee per node index, length sc.n) and
    `budget`; the constraint becomes sum_u c_u x_u <= budget, k is ignored,
    and every person the solver selects is returned (variable headcount),
    with total_cost and headcount added to the result. With max_seeds the
    headcount cap sum_u x_u <= max_seeds is added as well.

    Returns seeds (node indices), objective (= in-sample reach), best bound,
    gap, solve time, and model size."""
    if (costs is None) != (budget is None):
        raise ValueError("costs and budget must be given together")
    if costs is None and k is None:
        raise ValueError("give k, or costs and budget")
    if max_seeds is not None and costs is None:
        raise ValueError("max_seeds is only used with costs and budget")
    solver = (solver or config.SOLVER).lower()
    time_limit = time_limit or config.IP_TIME_LIMIT
    mip_gap = config.IP_MIP_GAP if mip_gap is None else mip_gap
    t0 = time.perf_counter()
    M = model or build_model(sc, cand)
    build_t = time.perf_counter() - t0
    c = None
    if costs is not None:
        costs = np.asarray(costs, dtype=float)
        if costs.shape != (sc.n,):
            raise ValueError("costs needs one entry per node index")
        c = costs[M.cand]              # fee of each x variable
    if solver == "gurobi":
        out = _solve_gurobi(M, k, relax, time_limit, mip_gap, verbose, c, budget, max_seeds)
    elif solver == "highs":
        out = _solve_highs(M, k, relax, time_limit, mip_gap, verbose, c, budget, max_seeds)
    else:
        raise ValueError(solver)
    out.update(build_time=build_t, **M.stats)
    xval = out.pop("x")
    out["x"] = xval
    if c is None:
        out["seeds"] = M.cand[np.argsort(-xval)[:k]]
    else:
        pick = np.flatnonzero(xval > 0.5)
        pick = pick[np.lexsort((M.cand[pick], -xval[pick]))]   # by x value, then node index
        out["seeds"] = M.cand[pick]
        out["total_cost"] = float(c[pick].sum())
        out["headcount"] = int(len(pick))
        out["budget"] = float(budget)
        out["max_seeds"] = max_seeds
    return out


def _solve_gurobi(M, k, relax, time_limit, mip_gap, verbose, fee=None, budget=None, max_seeds=None):
    import gurobipy as gp
    from gurobipy import GRB

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", int(verbose))
    env.start()
    m = gp.Model(env=env)
    m.Params.TimeLimit = time_limit
    m.Params.MIPGap = mip_gap
    vt = GRB.CONTINUOUS if relax else GRB.BINARY
    x = m.addMVar(len(M.cand), lb=0, ub=1, vtype=vt, name="x")
    y = m.addMVar(len(M.w), lb=0, ub=1, name="y")
    m.setObjective(M.a @ x + M.w @ y, GRB.MAXIMIZE)
    if len(M.w):
        m.addConstr(y - M.A @ x <= 0)
    if fee is None:
        m.addConstr(x.sum() == k)
    else:
        m.addConstr(fee @ x <= budget)   # knapsack: total fees within the budget
        if max_seeds is not None:
            m.addConstr(x.sum() <= max_seeds)   # headcount cap
    t0 = time.perf_counter()
    m.optimize()
    t = time.perf_counter() - t0
    bound = m.ObjVal if relax else m.ObjBound
    res = dict(solver="gurobi", relax=relax, objective=m.ObjVal, bound=bound,
               gap=0.0 if relax else m.MIPGap, solve_time=t,
               status=m.Status, nodes=0 if relax else m.NodeCount, x=x.X.copy())
    m.dispose(); env.dispose()
    return res


def _solve_highs(M, k, relax, time_limit, mip_gap, verbose, fee=None, budget=None, max_seeds=None):
    from scipy.sparse import eye, hstack, vstack
    nx_, ny = len(M.cand), len(M.w)
    c = -np.r_[M.a, M.w]
    if fee is None:
        cons = [LinearConstraint(hstack([csr_matrix(np.ones((1, nx_))), csr_matrix((1, ny))]), k, k)]
    else:  # knapsack: total fees within the budget
        cons = [LinearConstraint(hstack([csr_matrix(np.asarray(fee, float)[None, :]), csr_matrix((1, ny))]),
                                 -np.inf, budget)]
        if max_seeds is not None:  # headcount cap
            cons.append(LinearConstraint(hstack([csr_matrix(np.ones((1, nx_))), csr_matrix((1, ny))]),
                                         -np.inf, max_seeds))
    if ny:
        cons.append(LinearConstraint(hstack([-M.A, eye(ny)]).tocsr(), -np.inf, 0))
    integ = np.r_[np.zeros(nx_) if relax else np.ones(nx_), np.zeros(ny)]
    t0 = time.perf_counter()
    r = milp(c, constraints=cons, integrality=integ, bounds=Bounds(0, 1),
             options=dict(time_limit=time_limit, mip_rel_gap=mip_gap, disp=verbose))
    t = time.perf_counter() - t0
    obj = -r.fun
    bound = obj if relax else -getattr(r, "mip_dual_bound", r.fun)
    return dict(solver="highs", relax=relax, objective=obj, bound=bound,
                gap=0.0 if relax else (bound - obj) / max(abs(obj), 1e-9),
                solve_time=t, status=r.status, nodes=getattr(r, "mip_node_count", 0),
                x=r.x[:nx_].copy())
