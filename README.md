# Who Should We Seed? Influence Maximization on Facebook

INDENG 240 (Optimization Analytics) final project, Fall 2026, UC Berkeley. Due Wed Dec 16, 2026 on Gradescope: a 3 to 6 page report plus appendix, and a 5 to 10 minute video.

## The question

If we can tell only k = 10 people a message, who should they be so it spreads the furthest? We answer that on the SNAP ego-Facebook data (4,039 people, 88,234 friendships, 10 ego networks) and compare several optimization methods along the way.

The project has two parts joined by a bridge:

1. **Part 1, training.** On each of the 10 ego networks we train logistic regression to predict whether two people are friends from the profile features they share. We train it with 9 optimizers: GD, SGD, momentum, Nesterov, AdaGrad, RMSProp, Adam, L-BFGS and SPSA, and compare loss, AUC and time.
2. **Bridge.** Each trained model becomes a pass-on probability for every friendship: p_uv = s * sigmoid(w . x_uv). Friends who share more get a higher chance of passing the message on.
3. **Part 2, influence maximization.** Using those probabilities we sample cascade scenarios and choose 10 seeds with:
   - an exact integer program (Gurobi, with HiGHS as a backup) and its LP relaxation as a bound,
   - greedy and CELF,
   - gradient methods on a smooth relaxation (projected gradient, Nesterov, Frank-Wolfe, Adam, SPSA), rounded to the top 10,
   - SPSA tuning a simple seeding rule over degree, PageRank, core number, a neighbour-penalized degree and clustering (plus a neighbour discount), trained on 5 ego networks and tested on the other 5.

   Every seed set is scored on 1,000 fresh cascades it was not chosen on.

**Key questions**

1. Which optimizer is best for training across the 10 ego networks?
2. Does the training optimizer change which seeds get picked, or how far they reach?
3. How close does greedy get to the IP, and how much faster is it?
4. Can gradient methods on the relaxation match the IP and greedy, and does SPSA only work when the problem is low-dimensional?

The full plan is in [docs/project_plan.md](docs/project_plan.md). All randomness uses seed 42.

## Who does what (2 people)

We split the work at the bridge, so each of us owns one half of the pipeline.

| | Person 1: training side | Person 2: seeding side |
| --- | --- | --- |
| Covers | Part 1 and the bridge | Part 2 |
| Tasks | Load the 10 ego networks; build friend pairs and shared profile features; train logistic regression with all 9 optimizers; compare loss, AUC, time; turn each model into pass-on probabilities p_uv | Cascade simulator and sampled scenarios (component trick); Gurobi IP and LP bound; greedy and CELF; gradient methods on the relaxation; SPSA seeding rule trained on 5 ego networks and tested on 5 |
| Notebooks | 01 EDA, 02 features and pairs, 03 training optimizers, 04 bridge probabilities | 05 cascades and SAA, 06 IP and greedy, 07 relaxation optimizers, 08 SPSA policy search |
| Output handed over | A table of p_uv for each ego network and each optimizer | Seed sets and fresh-cascade reach for every method |

**Together:** notebook 09 (the key experiment: does the Part 1 optimizer change the Part 2 seeds?), the final figures, the report and the video.

Person 2 does not have to wait for Person 1. Everything in Part 2 can be built and tested with one flat pass-on chance first, then switched to the learned probabilities when they are ready.

## Setup

```bash
git clone https://github.com/isaacolivamoreno/influence-maximization.git
cd influence-maximization
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py        # SNAP ego-Facebook into data/raw (git-ignored)
pytest -q                              # quick tests (Part 1 needs the SNAP data; Part 2 tests use a toy graph)
```

**Random seed:** every random draw uses seed **42** (`src/config.py` for Part 1, `seeding/config.py` for Part 2). Per-run and per-scenario seeds are derived from 42 with `derive_seed(...)`, and every notebook sets it in its first cell.

**Gurobi (Part 2):** the `gurobipy` installed by pip comes with a size-limited trial license (about 2,000 variables and constraints), which is too small for the seeding IP on a full ego network. The free academic license is at https://www.gurobi.com/academia/academic-program-and-licenses/ ; activate it with `grbgetkey <key>` while on the campus network or the Berkeley VPN. If Gurobi is not available, set `SOLVER = "highs"` in `seeding/config.py` to solve the same model with HiGHS through `scipy.optimize.milp` (slower: 20 to 120 s per ego network instead of 1 to 8 s, see `results/part2/06_solver_comparison.csv`).

## Notebooks (in order)

| Notebook | Content | Owner |
| --- | --- | --- |
| `notebooks/01_eda.ipynb` | graph statistics, degree distribution, components, the 10 ego networks, network picture | Person 1 |
| `notebooks/02_features_and_pairs.ipynb` | friend / non-friend pairs, shared profile features, train/test split | Person 1 |
| `notebooks/03_part1_training_optimizers.ipynb` | 9 optimizers on 10 ego networks: loss curves, final loss, AUC, time, ranks, step-size sensitivity, SPSA gap vs feature count | Person 1 |
| `notebooks/04_bridge_probabilities.ipynb` | p_uv per ego network per optimizer, how much they differ across optimizers, hand-off files | Person 1 |
| `notebooks/05_cascade_simulator.ipynb` | live-edge IC simulator (checked against explicit IC), learned p_uv summary, reach vs p, component sizes, SAA noise vs S | Person 2 |
| `notebooks/06_ip_greedy_celf.ipynb` | SAA max-coverage IP (Gurobi) and LP bound, greedy, CELF, baselines on all 10 ego networks; combined graph at k = 10, 25, 50; SAA convergence; HiGHS vs Gurobi | Person 2 |
| `notebooks/07_gradient_methods.ipynb` | multilinear relaxation: projected gradient, Nesterov, Adam, continuous greedy, Frank-Wolfe vs the IP; convergence curves and step-size sweeps; start point; why Adam struggles | Person 2 |
| `notebooks/08_spsa.ipynb` | SPSA on the relaxation as the dimension d grows; SPSA gain grid; SPSA tuning a 5-weight seeding rule on 5 ego networks, tested on the other 5 | Person 2 |
| `notebooks/09_key_experiment.ipynb` | seeds chosen under each of the 9 optimizers' p_uv (IP, CELF, Nesterov); flat-p baseline; five-draw CELF stability check | shared |

The notebooks are committed with their outputs. To rerun them: `jupyter nbconvert --to notebook --execute --inplace notebooks/0X_*.ipynb`.
The builder scripts `notebooks/make_0X_*.py` regenerate the Part 1 notebook sources. The Part 2 notebooks are generated from the percent-format scripts in `notebooks/py/` with `jupytext --to ipynb -o notebooks/05_cascade_simulator.ipynb notebooks/py/05_cascade_simulator.py`.

## How to run Part 2

Part 2 code is the `seeding/` package (settings in `seeding/config.py`). The Part 2 modules in `src/` are earlier sketches and are not used by notebooks 05 to 09.

* **Probabilities.** `P_SOURCE = "lbfgs"` reads Part 1's bridge files in `data/processed/`; any optimizer name works, and `None` gives a flat `P_FLAT = 0.02` on every edge. The combined graph has no learned p and uses flat `P_FLAT_COMBINED = 0.01` as a scale test.
* **Ego networks without the ego.** The ego is friends with everyone in its network, so Part 2 leaves it out (`INCLUDE_EGO = False`); otherwise seeding the ego reaches everyone.
* **Scenarios.** Seeds are chosen on `S_TRAIN = 200` scenarios and scored on `S_TEST = 1000` fresh ones. Randomness derives from seed 42.
* **Gurobi.** Needs the academic license (`grbgetkey`); `gurobipy` must match the license's major version (a Gurobi 13 license needs `pip install "gurobipy>=13,<14"`). Set `SOLVER = "highs"` to use HiGHS through `scipy.optimize.milp` instead. The IP stops at a 0.01% proven gap (`IP_MIP_GAP`).
* **Run times** (MacBook, one at a time): 05 under 1 min; 06 about 33 min (combined-graph IPs at the 300 s limit and the SAA-convergence IPs at S = 800 dominate); 07 about 8 min; 08 about 2 min; 09 about 12 min.

The IP uses one y variable per (scenario, live component), weighted by component size; a component holding a single candidate needs no y, and components with identical member sets share one. On ego 107 this shrinks the model from about 16 million nonzeros (one y per scenario and person) to about 0.1 million.

## How to run Part 1

```bash
python scripts/run_part1.py      # 10 egos x 9 optimizers x 4 step sizes x 3 runs, about 3 minutes
python scripts/run_bridge.py     # bridge hand-off files in data/processed/
```

Smaller check: `python scripts/run_part1.py --egos 0 3980 --iters 100 --seeds 1`.

## Part 1 results in brief (seed 42, 300 iterations, best step size per method)

* **Training loss:** L-BFGS is lowest on 9 of 10 ego networks (average rank 1.2), then AdaGrad, RMSProp, Adam.
* **Test AUC:** L-BFGS best on average (average rank 2.1); AdaGrad, RMSProp and Adam are within about 0.005 of it. The gradient-based methods reach similar models; they differ in speed.
* **Time:** minibatch methods (SGD, momentum, RMSProp, AdaGrad, Nesterov, Adam) about 0.25 to 0.3 s total over 10 ego networks; GD, SPSA and L-BFGS 10 to 25 times slower.
* **SPSA** is last on all 10 ego networks at 300 iterations; more iterations and a larger gain close much of the gap. No clear trend of its deficit with the number of feature columns.
* **Bridge:** with s = 0.1, learned p_uv are mostly 0.02 to 0.1. Gradient-based optimizers give nearly identical p_uv (Spearman vs L-BFGS about 0.98 to 1.00); SPSA's p_uv differ more (about 0.81).

Details and figures: `results/part1/` and notebooks 03 and 04.

## Part 2 results in brief (seed 42, learned p from L-BFGS, k = 10, S = 200, 1,000 fresh scenarios)

* **IP vs greedy (06):** every ego-network IP solves in 0.1 to 35 s (median 1.4 s). Greedy/CELF reaches 99.1 to 100% of the IP optimum in-sample, in about 1 ms. On fresh scenarios, greedy beats the IP's seeds on 8 of 10 networks (101.2% of the IP on average). This is SAA overfitting: the IP leaves the giant live component to luck, and the gap closes as S grows from 10 to 800. On the combined graph (flat p = 0.01), the IP hits the 300 s limit at k = 25 and 50 with a 0.7 to 1.3% gap. Greedy is within 1% of it.
* **Relaxation (07):** Nesterov is within 0.8% of the IP on every network (mean 99.7%), as good as greedy. Frank-Wolfe averages 99.6%. Fixed-step PGD is step-size sensitive (89% on ego 1684). Adam on the raw gradient barely moves (9 to 42% of the IP); feeding it the gradient minus its mean gets it to 96 to 99%.
* **SPSA (08):** on F, SPSA matches Nesterov for small candidate lists but gets only 44 to 76% of greedy over all people. Tuning a 6-number rule (5 feature weights plus a neighbour discount) with SPSA on 5 ego networks gives 97.7% of greedy on the 5 held-out networks, where top-k by degree, PageRank or core number alone gets 85 to 88% and random gets 91%.
* **Key experiment (09):** in the original single-batch comparison, the mean signed regret across networks for a different trained optimizer was within 0.5% of the L-BFGS reference for all three seeding methods. The flat-p baseline had 0.9% to 2.9% mean regret, depending on the seeding method.
* **CELF stability (09, Section 4):** across five independent batches of 200 selection scenarios per network, redrawing the cascades while keeping L-BFGS fixed left 3.57 of 10 seeds in common and changed mean reach by 0.37% in absolute terms. Switching training optimizers on matched scenarios left 4.92–7.60 seeds in common and changed mean reach by 0.17–0.30% in absolute terms. The flat-p model had 0.33% mean signed regret. These are descriptive results across ten networks, scored on independent simulated cascades under the L-BFGS probabilities. See [the figure](results/part2/figures/09_celf_stability.png) and [summary](results/part2/09_celf_stability_summary.csv).

## Repository layout

```
data/raw/          SNAP files (git-ignored), data/processed/ bridge hand-off files
docs/              final report (INDENG240_Final_Report.tex/.pdf), presentation/ (slides, speaker notes), project_plan.md, course guidelines, earlier pitch and guide
notebooks/         01 to 04 (Part 1), 05 to 09 (Part 2 and key experiment), executed; py/ = Part 2 notebook sources
results/part1/     Part 1 CSVs and figures
results/part2/     Part 2 CSVs and figures/
seeding/           Part 2 code: cascade, ip, greedy, relax, spsa, probs, data, evaluate, config
scripts/           download_data.py, run_part1.py, run_bridge.py, nbtools.py
src/               data, logreg (Part 1), bridge, experiments_part1, plots; Part 2 modules (cascades, exact_ip, greedy, relaxation, policy, baselines, evaluate)
tests/             pytest tests for Part 1 (test_part1.py) and Part 2 (test_seeding.py)
```

`docs/project_plan.md` is the current plan (merged plan). The earlier `docs/INDENG240_Project_Pitch.pdf` and `docs/INDENG240_Project_Guide.pdf` describe the group guide that the merged plan builds on; where they differ, the merged plan wins.

## Deliverables and grading

Due **Wed Dec 16, 2026** on Gradescope (no time of day stated; check Gradescope). Report 3 to 6 pages plus appendix (code, extra figures), video 5 to 10 minutes with its link at the top of the PDF. Grading dimensions: problem description and motivation; methodology and technical contributions; discussion of results; video.
