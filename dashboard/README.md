# K People, One Message: budget dashboard

An interactive web app for the budget experiment in the final report. Pick one of the
10 SNAP ego-Facebook networks, set a budget, a headcount cap (or no cap) and the three
tier fees, and compare three lineups live:

| Method | Code |
| --- | --- |
| Knapsack IP (HiGHS) | `seeding.ip.solve_ip(..., costs, budget, max_seeds)` |
| Budget-aware greedy | `seeding.greedy.budget_greedy` |
| Most friends first | `seeding.greedy.budget_degree_seeds` |

Fees follow `seeding.greedy.tier_costs`: people are ranked by friend count inside the
network; the top 10% pay the first fee, the next 30% the second, the remaining 60% the third.

Each network's 200 training scenarios and 1,000 fresh scenarios are rebuilt with the same
random seeds as Notebook 11 and cached in memory together with the IP model, so the greedy
and most-friends-first lineups match `results/part2/11_budget_results.csv` exactly. The IP
runs with an interactive time limit (`IP_TIME_LIMIT`, default 15 seconds) instead of the
notebook's 120 seconds, and the app shows whether it proved optimality or the remaining MIP gap.

## Run locally

```bash
pip install -r dashboard/requirements.txt
uvicorn dashboard.app:app --host 127.0.0.1 --port 8505   # from the repo root
```

Open http://127.0.0.1:8505. Health check: `/api/health`.

## API

* `GET /api/networks`: the 10 networks with people, friendships and tier counts
* `GET /api/network/{ego}`: node layout, friend counts, tiers and drawable edges
* `POST /api/solve`: body `{"ego": 0, "budget": 1000, "max_seeds": 9, "fees": [500, 250, 100]}`
  (`"max_seeds": null` removes the headcount cap; optional `"time_limit"` up to 60 seconds)

## Data bundle

`dashboard/data/networks.json.gz` holds node ids, edges, the L-BFGS pass-on chance of every
edge and a fixed drawing layout. Rebuild it with `python dashboard/build_data.py` after
`python scripts/download_data.py`.

## Docker

```bash
docker build -f dashboard/Dockerfile -t kpeople-dashboard .
docker run --rm -p 8505:8505 kpeople-dashboard
```
