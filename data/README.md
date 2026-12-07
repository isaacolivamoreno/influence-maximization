# Data

## data/raw (not committed)

SNAP ego-Facebook, https://snap.stanford.edu/data/ego-Facebook.html

    python scripts/download_data.py

downloads and extracts:

* `facebook.tar.gz`: the 10 ego networks (ego ids 0, 107, 348, 414, 686, 698, 1684, 1912, 3437, 3980), each with
  `<ego>.edges` (friendships among the ego's friends), `<ego>.feat` (binary profile features of the friends),
  `<ego>.egofeat` (the ego's own features), `<ego>.featnames`, `<ego>.circles`.
* `facebook_combined.txt.gz`: all ego networks merged into one graph (4,039 nodes, 88,234 edges).

## data/processed (committed): bridge hand-off for Person 2

`bridge_p_uv_ego<ego>.csv.gz`, one per ego network, produced by `python scripts/run_bridge.py` (scale s = 0.1, seed 42).
Columns: `u, v, p_adagrad, p_adam, p_gd, p_lbfgs, p_momentum, p_nesterov, p_rmsprop, p_sgd, p_spsa`,
one row per friendship, p_uv = s * sigmoid(w . x_uv) from the Part 1 model trained with that optimizer
(each at its best step size from the Part 1 grid, 300 iterations).

```python
import pandas as pd
df = pd.read_csv("data/processed/bridge_p_uv_ego0.csv.gz")
P = {(int(u), int(v)): p for u, v, p in zip(df.u, df.v, df.p_lbfgs)}
```
