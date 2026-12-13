"""K People, One Message: interactive budget dashboard (FastAPI).

Serves a static frontend from dashboard/static and a small JSON API that runs
the three budget methods from the report live:

  * Knapsack IP           seeding.ip.solve_ip (HiGHS), sum c_u x_u <= B, optional sum x_u <= cap
  * Budget-aware greedy   seeding.greedy.budget_greedy
  * Most friends first    seeding.greedy.budget_degree_seeds

Each ego network's 200 training and 1,000 fresh scenarios are rebuilt from
dashboard/data/networks.json.gz with the same random seeds as Notebook 11,
then cached in memory with the IP model, so a solve only has to change the
fees, budget, and cap.

Run:  uvicorn dashboard.app:app --host 0.0.0.0 --port 8505   (from the repo root)
"""
from __future__ import annotations

import gzip
import json
import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from seeding import cascade, config, greedy, ip  # noqa: E402
from seeding.data import Net  # noqa: E402

DATA_FILE = HERE / "data" / "networks.json.gz"
STATIC = HERE / "static"
EGO_IDS = list(config.EGO_IDS)
S_TRAIN = config.S_TRAIN          # 200 scenarios to choose
S_TEST = config.S_TEST            # 1,000 fresh scenarios to score
SHARES = (0.10, 0.30)             # top 10%, next 30%, remaining 60%
IP_TIME_LIMIT = float(os.environ.get("IP_TIME_LIMIT", "15"))
IP_TIME_LIMIT_MAX = float(os.environ.get("IP_TIME_LIMIT_MAX", "60"))
MAX_DRAW_EDGES = 3500

with gzip.open(DATA_FILE, "rt") as _f:
    BUNDLE = json.load(_f)


@dataclass
class EgoCache:
    net: Net
    deg: np.ndarray
    rank: np.ndarray        # friend-count rank, 0 = most friends (stable, same as greedy.tier_costs)
    tier: np.ndarray        # 0 top 10%, 1 next 30%, 2 remaining 60%
    train: cascade.Scenarios
    test: cascade.Scenarios
    model: ip.CoverageModel
    layout: dict
    build_time: float


_cache: dict[int, EgoCache] = {}
_locks = {e: threading.Lock() for e in EGO_IDS}


def _net(eid: int) -> tuple[Net, np.ndarray, np.ndarray]:
    d = BUNDLE["networks"][str(eid)]
    nodes = np.asarray(d["nodes"], dtype=np.int64)
    edges = np.asarray(d["edges"], dtype=np.int64).reshape(-1, 2)
    G = nx.Graph()
    G.add_nodes_from(range(len(nodes)))
    G.add_edges_from(map(tuple, edges))
    xy = np.asarray(d["xy"], dtype=float).reshape(-1, 2)
    return Net(d["name"], nodes, edges, G), np.asarray(d["p"], dtype=float), xy


def get_ego(eid: int) -> EgoCache:
    if eid not in _locks:
        raise HTTPException(404, f"unknown ego network {eid}")
    c = _cache.get(eid)
    if c is not None:
        return c
    with _locks[eid]:
        if eid in _cache:
            return _cache[eid]
        t0 = time.perf_counter()
        net, p, xy = _net(eid)
        i = EGO_IDS.index(eid)
        # Same scenario seeds as Notebook 11 (config.SEED + network position).
        train = cascade.sample_scenarios(net, p, S_TRAIN, seed=config.SEED + i)
        test = cascade.sample_scenarios(net, p, S_TEST, seed=config.SEED + i + 10_000)
        model = ip.build_model(train)
        deg = np.bincount(net.edges.ravel(), minlength=net.n)
        order = greedy.top_k(deg, net.n)
        rank = np.empty(net.n, dtype=np.int64)
        rank[order] = np.arange(net.n)
        cut1 = int(np.ceil(SHARES[0] * net.n))
        cut2 = int(np.ceil((SHARES[0] + SHARES[1]) * net.n))
        tier = np.where(rank < cut1, 0, np.where(rank < cut2, 1, 2))
        # Drawable edges: all of them for small networks, a fixed random sample otherwise.
        m = net.m
        if m > MAX_DRAW_EDGES:
            pick = np.sort(np.random.default_rng(config.SEED).choice(m, MAX_DRAW_EDGES, replace=False))
        else:
            pick = np.arange(m)
        layout = dict(
            xy=[round(float(v), 4) for v in xy.ravel()],
            ids=net.nodes.tolist(),
            deg=deg.tolist(),
            tier=tier.tolist(),
            edges=net.edges[pick].ravel().tolist(),
            edges_total=int(m),
            edges_drawn=int(len(pick)),
            single_reach=[round(float(v), 2) for v in (train.size[train.cid].mean(0))],
        )
        c = EgoCache(net, deg, rank, tier, train, test, model, layout, time.perf_counter() - t0)
        _cache[eid] = c
        return c


def _warm():
    for e in EGO_IDS:
        try:
            get_ego(e)
        except Exception as exc:  # keep serving even if one network fails to warm
            print(f"warm-up failed for ego{e}: {exc}", flush=True)


def tier_counts(n: int) -> list[int]:
    cut1 = int(math.ceil(SHARES[0] * n))
    cut2 = int(math.ceil((SHARES[0] + SHARES[1]) * n))
    return [cut1, cut2 - cut1, n - cut2]


app = FastAPI(title="K People, One Message: budget dashboard", docs_url=None, redoc_url=None)


@app.on_event("startup")
def _startup():
    threading.Thread(target=_warm, daemon=True).start()


@app.get("/api/health")
def health():
    return {"status": "ok", "cached": sorted(_cache), "networks": len(EGO_IDS)}


@app.get("/api/networks")
def networks():
    out = []
    for e in EGO_IDS:
        d = BUNDLE["networks"][str(e)]
        n = len(d["nodes"])
        m = len(d["edges"]) // 2
        out.append(dict(ego=e, name=d["name"], people=n, friendships=m, tiers=tier_counts(n),
                        ready=e in _cache))
    return {"networks": out, "s_train": S_TRAIN, "s_test": S_TEST, "p_source": BUNDLE.get("p_source"),
            "ip_time_limit": IP_TIME_LIMIT}


@app.get("/api/network/{ego}")
def network(ego: int):
    c = get_ego(ego)
    return {"ego": ego, "people": c.net.n, "friendships": c.net.m, "tiers": tier_counts(c.net.n),
            "build_time": round(c.build_time, 2), **c.layout}


class SolveIn(BaseModel):
    ego: int = 0
    budget: float = Field(1000, ge=0, le=100_000)
    max_seeds: int | None = Field(9, ge=1, le=200)   # None means no headcount cap
    fees: list[float] = Field(default_factory=lambda: [500.0, 250.0, 100.0], min_length=3, max_length=3)
    time_limit: float | None = None


def _lineup(c: EgoCache, seeds, costs) -> dict:
    seeds = [int(s) for s in seeds]
    seeds.sort(key=lambda s: (int(c.rank[s])))
    people = [dict(id=int(c.net.nodes[s]), idx=s, friends=int(c.deg[s]), tier=int(c.tier[s]),
                   fee=float(costs[s]), rank=int(c.rank[s]) + 1) for s in seeds]
    mix = [0, 0, 0]
    spend = [0.0, 0.0, 0.0]
    for p in people:
        mix[p["tier"]] += 1
        spend[p["tier"]] += p["fee"]
    return dict(
        seeds=seeds, people=people, headcount=len(seeds), total_spend=float(sum(spend)),
        tier_mix=dict(top=mix[0], mid=mix[1], low=mix[2]),
        tier_spend=dict(top=spend[0], mid=spend[1], low=spend[2]),
        fresh_reach=round(c.test.reach(seeds), 3) if seeds else 0.0,
        in_sample=round(c.train.reach(seeds), 3) if seeds else 0.0,
    )


@app.post("/api/solve")
def solve(req: SolveIn):
    if any(f <= 0 for f in req.fees):
        raise HTTPException(422, "every tier fee must be above $0")
    c = get_ego(req.ego)
    costs = greedy.tier_costs(c.net, fees=tuple(req.fees), shares=SHARES)
    cap = req.max_seeds
    tl = min(max(req.time_limit or IP_TIME_LIMIT, 1.0), IP_TIME_LIMIT_MAX)
    out = {}

    if costs.min() > req.budget + 1e-9:
        empty = {m: dict(_lineup(c, [], costs), time=0.0) for m in ("ip", "greedy", "degree")}
        empty["ip"].update(status="nobody fits", gap=None, optimal=True, bound=0.0)
        return {"ego": req.ego, "budget": req.budget, "max_seeds": cap, "fees": req.fees,
                "methods": empty, "note": "The budget is below the cheapest fee, so nobody can be chosen."}

    t = time.perf_counter()
    try:
        r = ip.solve_ip(c.train, costs=costs, budget=req.budget, max_seeds=cap, solver="highs",
                        model=c.model, time_limit=tl)
    except TypeError:  # HiGHS stopped before it had any feasible lineup
        raise HTTPException(503, "The integer program found no lineup within the time limit. Try a longer limit.")
    t_ip = time.perf_counter() - t
    gap = float(max(r["gap"], 0.0)) if np.isfinite(r["gap"]) else None
    optimal = r["status"] == 0 and (gap is None or gap <= config.IP_MIP_GAP * 1.01)
    status = "optimal" if optimal else ("time limit" if r["status"] == 1 else f"status {r['status']}")
    out["ip"] = dict(_lineup(c, r["seeds"], costs), time=round(t_ip, 3), gap=gap, optimal=bool(optimal),
                     status=status, bound=round(float(r["bound"]), 3), time_limit=tl)

    t = time.perf_counter()
    g = greedy.budget_greedy(c.train, costs, req.budget, max_seeds=cap)
    out["greedy"] = dict(_lineup(c, g["seeds"], costs), time=round(time.perf_counter() - t, 4), rule=g["rule"])

    t = time.perf_counter()
    d = greedy.budget_degree_seeds(c.net, costs, req.budget, max_seeds=cap)
    out["degree"] = dict(_lineup(c, d, costs), time=round(time.perf_counter() - t, 4))

    return {"ego": req.ego, "budget": req.budget, "max_seeds": cap, "fees": req.fees, "methods": out}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.exception_handler(ValueError)
def _value_error(_, exc: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})
