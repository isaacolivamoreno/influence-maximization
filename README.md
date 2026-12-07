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
   - SPSA tuning a simple seeding rule over degree, PageRank, core number and degree-discount, trained on 5 ego networks and tested on the other 5.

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

## Status

The code, notebooks and results are being added next. This README will be updated with setup and run instructions.
