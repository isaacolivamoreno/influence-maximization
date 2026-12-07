"""Global settings. Isaac asked for random seed 42 everywhere.

Every random draw in the project comes from ``numpy.random.default_rng`` seeded with a
child seed derived deterministically from ``SEED`` and a few integer tags (for example
the scenario set, the run index, the method id). Use :func:`derive_seed` for that, so
results are reproducible and independent runs get independent streams.
"""
from __future__ import annotations

import random

import numpy as np

SEED = 42

# Default experiment settings (small enough to finish in minutes; the notebooks say
# which settings they used).
DEFAULT_K = 10
DEFAULT_P = 0.01
DEFAULT_R = 50          # scenarios used to choose seeds (SAA sample)
DEFAULT_EVAL = 1000     # fresh cascades used to evaluate seeds


def derive_seed(*tags: int, base: int = SEED) -> int:
    """Deterministic 32-bit child seed from the base seed and integer tags."""
    ss = np.random.SeedSequence([int(base)] + [int(t) for t in tags])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def set_global_seed(seed: int = SEED) -> None:
    """Seed Python's ``random`` and the legacy numpy RNG (numpy generators are seeded
    explicitly through :func:`derive_seed`)."""
    random.seed(seed)
    np.random.seed(seed)
