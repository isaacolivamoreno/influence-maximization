"""Method 1: the exact max-coverage IP and its LP relaxation bound.

Formulation (SAA of influence maximization, component aggregation):

    maximize    (1/R) sum_s sum_{C in scenario s} |C| y_{s,C}
    subject to  y_{s,C} <= sum_{u in C} x_u        for every (scenario s, component C)
                sum_u x_u = k
                x_u binary,   0 <= y_{s,C} <= 1

y_{s,C} = 1 means "component C of scenario s contains a seed", i.e. all |C| of its
people are reached. y can be continuous: with binary x the best y is 0 or 1.
Singleton components are folded into the objective coefficients of x (see
cascades.ip_form), which keeps the model much smaller at small p.

Solvers: Gurobi (gurobipy) if it is installed and licensed for the model size,
otherwise HiGHS through ``scipy.optimize.milp``. The pip gurobipy ships with a
size-limited trial license (about 2,000 variables and constraints); when Gurobi
rejects a model as too large we print a clear message and fall back to HiGHS.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix, eye, hstack, vstack

from .cascades import Scenarios, ip_form, reach


@dataclass
class IPResult:
    seeds: list  # node indices
    value: float  # SAA objective of the returned seeds
    bound: float  # best upper bound on the optimal SAA value (MIP dual bound)
    gap: float  # relative optimality gap (bound - value) / bound
    status: str
    solver: str
    time: float
    lp_bound: float = float("nan")  # LP relaxation optimum (upper bound)
    messages: list = field(default_factory=list)

    @property
    def lp_gap(self) -> float:
        """(LP bound - IP value) / LP bound."""
        return (self.lp_bound - self.value) / self.lp_bound if self.lp_bound else float("nan")


def _restrict(B, cols):
    return B[:, cols].tocsr()


def _gurobi_available():
    try:
        import gurobipy  # noqa: F401
        return True
    except Exception:
        return False


def _solve_gurobi(B, w, cx, k, time_limit, relax, log):
    import gurobipy as gp
    from gurobipy import GRB

    m_rows, n = B.shape
    env = gp.Env(params={"OutputFlag": 1 if log else 0})
    model = gp.Model("saa_influence_max", env=env)
    x = model.addMVar(n, vtype=GRB.CONTINUOUS if relax else GRB.BINARY, lb=0, ub=1, name="x")
    obj = cx @ x
    if m_rows:
        y = model.addMVar(m_rows, lb=0, ub=1, name="y")
        model.addConstr(y <= B @ x)
        obj = obj + w @ y
    model.addConstr(x.sum() == k)
    model.setObjective(obj, GRB.MAXIMIZE)
    model.Params.TimeLimit = time_limit
    model.optimize()
    status = {GRB.OPTIMAL: "optimal", GRB.TIME_LIMIT: "time_limit"}.get(model.Status, f"status_{model.Status}")
    xv = np.asarray(x.X)
    val = model.ObjVal if model.SolCount > 0 else float("nan")
    bound = model.ObjBound
    return xv, val, bound, status


def _solve_highs(B, w, cx, k, time_limit, relax):
    m_rows, n = B.shape
    c = -np.r_[cx, w]
    if m_rows:
        M = hstack([-B, eye(m_rows)]).tocsr()
        cons = [LinearConstraint(M, -np.inf, 0.0)]
    else:
        cons = []
    card = np.r_[np.ones(n), np.zeros(m_rows)]
    cons.append(LinearConstraint(csr_matrix(card.reshape(1, -1)), k, k))
    bounds = Bounds(np.zeros(n + m_rows), np.ones(n + m_rows))
    if relax:
        res = linprog(c, A_ub=M if m_rows else None, b_ub=np.zeros(m_rows) if m_rows else None,
                      A_eq=card.reshape(1, -1), b_eq=[k], bounds=(0, 1), method="highs")
        return res.x, -res.fun, -res.fun, "optimal" if res.success else res.message
    integ = np.r_[np.ones(n), np.zeros(m_rows)]
    res = milp(c, constraints=cons, integrality=integ, bounds=bounds,
               options={"time_limit": time_limit, "mip_rel_gap": 1e-6})
    if res.x is None:
        return None, float("nan"), float("nan"), res.message
    status = "optimal" if res.status == 0 else ("time_limit" if res.status == 1 else res.message)
    bound = -res.mip_dual_bound if getattr(res, "mip_dual_bound", None) is not None else float("nan")
    return res.x, -res.fun, bound, status


def solve_ip(
    scen: Scenarios,
    k: int,
    time_limit: float = 60.0,
    solver: str = "auto",
    lp_bound: bool = True,
    candidates=None,
    verbose: bool = True,
) -> IPResult:
    """Solve the aggregated SAA max-coverage IP.

    solver: "auto" (Gurobi, fall back to HiGHS if Gurobi is missing or size-limited),
            "gurobi" or "highs".
    candidates: optional list of node indices allowed to be seeds (restricts the IP).
    """
    t0 = time.perf_counter()
    B, w, cx = ip_form(scen)
    n = scen.n
    messages = []
    if candidates is not None:
        cand = np.asarray(sorted(set(int(c) for c in candidates)))
        keep_cols = np.zeros(n, dtype=bool)
        keep_cols[cand] = True
        # forbid non-candidates by removing them from B and zeroing their singleton term
        B = B.tolil()
        B[:, ~keep_cols] = 0
        B = B.tocsr()
        cx = cx * keep_cols
    else:
        cand = None

    used = None
    xv = None
    if solver in ("auto", "gurobi") and _gurobi_available():
        try:
            xv, val, bound, status = _solve_gurobi(B, w, cx, k, time_limit, relax=False, log=False)
            used = "gurobi"
        except Exception as e:  # includes size-limited license errors
            msg = f"Gurobi could not solve this model ({type(e).__name__}: {e})."
            if "size-limited" in str(e).lower() or "too large" in str(e).lower():
                msg += (" The pip gurobipy trial license is size-limited (about 2,000 variables and"
                        " constraints). Get a free academic license at https://www.gurobi.com/academia/"
                        "academic-program-and-licenses/ and activate it on the campus network or VPN.")
            if solver == "gurobi":
                raise RuntimeError(msg) from e
            msg += " Falling back to HiGHS (scipy.optimize.milp)."
            messages.append(msg)
    elif solver == "gurobi":
        raise ImportError("gurobipy is not installed")
    if xv is None:
        xv, val, bound, status = _solve_highs(B, w, cx, k, time_limit, relax=False)
        used = "highs"
    t_ip = time.perf_counter() - t0

    if xv is None:
        seeds = []
        value = float("nan")
    else:
        xs = xv[:n]
        seeds = list(np.argsort(-xs, kind="stable")[:k])
        if cand is not None:
            seeds = [s for s in seeds if s in set(cand.tolist())]
        value = reach(seeds, scen)
    lp = float("nan")
    if lp_bound:
        try:
            if used == "gurobi":
                _, lp, _, _ = _solve_gurobi(B, w, cx, k, time_limit, relax=True, log=False)
            else:
                _, lp, _, _ = _solve_highs(B, w, cx, k, time_limit, relax=True)
        except Exception as e:
            messages.append(f"LP relaxation failed: {e}")
    upper = np.nanmax([bound, value]) if not np.isnan(bound) else value
    gap = (upper - value) / upper if upper else float("nan")
    if verbose:
        for msg in messages:
            print("[exact_ip]", msg)
    return IPResult(seeds=seeds, value=value, bound=float(upper), gap=float(gap), status=status,
                    solver=used, time=t_ip, lp_bound=float(lp), messages=messages)
