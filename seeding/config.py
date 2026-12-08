"""Shared settings for the Part 2 (seeding) notebooks 05 to 09.

Change values here, not inside the notebooks, so every notebook stays in sync.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"                # python scripts/download_data.py
BRIDGE_DIR = ROOT / "data" / "processed"        # Part 1 hand-off: bridge_p_uv_ego<ID>.csv.gz
P_UV_DIR = ROOT / "data" / "p_uv"               # optional extra p_uv files: <source>/ego<ID>.csv
RESULTS = ROOT / "results" / "part2"
FIGURES = RESULTS / "figures"

# The 10 SNAP ego networks (file prefixes inside facebook.tar.gz)
EGO_IDS = [0, 107, 348, 414, 686, 698, 1684, 1912, 3437, 3980]

# ---- pass-on probabilities --------------------------------------------------
# P_SOURCE picks the probabilities used on the ego networks:
#   a Part 1 optimizer name ("lbfgs", "adam", "gd", ...) -> learned
#       p_uv = s * sigmoid(w . x_uv) from data/processed/bridge_p_uv_ego<ID>.csv.gz
#   None -> flat P_FLAT on every edge (the placeholder used before Part 1 was done)
# L-BFGS is the reference: it had the lowest training loss on 9 of 10 ego networks.
P_SOURCE = "lbfgs"
P_FLAT = 0.02
P_FLAT_COMBINED = 0.01   # the 4,039-node graph has no learned p; it is a scale test only
TRAIN_OPTIMIZERS = ["gd", "sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "lbfgs", "spsa"]

# ---- seeding problem ---------------------------------------------------------
K = 10                   # seeds per network (the group guide uses k = 10)
S_TRAIN = 200            # SAA scenarios used to choose seeds
S_TEST = 1000            # fresh, held-out scenarios used to score seed sets
INCLUDE_EGO = False      # the ego is friends with everyone in its network,
                         # so leaving it out keeps the problem nontrivial
SEED = 42                # random seed 42 everywhere (project convention)

# ---- solver ------------------------------------------------------------------
SOLVER = "gurobi"        # "gurobi" (needs the academic license) or "highs"
IP_TIME_LIMIT = 300      # seconds
IP_MIP_GAP = 1e-4        # stop at a 0.01% proven gap (exact proofs cost minutes)

for _d in (RESULTS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)
