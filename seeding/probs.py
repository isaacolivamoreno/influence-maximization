"""Pass-on probabilities p_uv, one per undirected edge.

Three sources:

* Part 1's bridge hand-off (the default): data/processed/bridge_p_uv_ego<ID>.csv.gz
  with columns u, v, p_<optimizer> for the 9 training optimizers. Use the
  optimizer name as the source, e.g. get_probs(net, "lbfgs").
* A flat p on every edge (source None and config.P_SOURCE None).
* Any other learned p_uv: one CSV per network at

    data/p_uv/<source>/<network>.csv      e.g. data/p_uv/adam/ego107.csv

with columns  u,v,p  where u and v are ORIGINAL SNAP node ids and
p = s * sigmoid(w . x_uv). Each undirected pair needs one row (either order).
If both (u,v) and (v,u) appear, their mean is used. Edges missing from the
file fall back to `default` (raise an error if default is None).

`<source>` is a free label (one folder per Part 1 optimizer works well:
"gd", "nesterov", "adam", ...) so the key experiment can loop over them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .data import Net


def flat_probs(net: Net, p: float | None = None) -> np.ndarray:
    return np.full(net.m, config.P_FLAT if p is None else p, dtype=float)


def available_sources() -> list[str]:
    """Optimizer names in the bridge files, plus any folders under data/p_uv."""
    out = []
    f = next(iter(sorted(config.BRIDGE_DIR.glob("bridge_p_uv_ego*.csv.gz"))), None)
    if f is not None:
        out += [c[2:] for c in pd.read_csv(f, nrows=1).columns if c.startswith("p_")]
    if config.P_UV_DIR.exists():
        out += sorted(d.name for d in config.P_UV_DIR.iterdir() if d.is_dir() and not d.name.startswith("_"))
    return out


def _read_source(net: Net, source) -> tuple[pd.DataFrame, Path]:
    path = Path(str(source))
    if path.suffix:
        return pd.read_csv(path), path
    bridge = config.BRIDGE_DIR / f"bridge_p_uv_{net.name}.csv.gz"
    if bridge.exists():
        cols = pd.read_csv(bridge, nrows=0).columns
        if f"p_{source}" in cols:
            df = pd.read_csv(bridge, usecols=["u", "v", f"p_{source}"])
            return df.rename(columns={f"p_{source}": "p"}), bridge
    path = config.P_UV_DIR / str(source) / f"{net.name}.csv"
    return pd.read_csv(path), path


def load_probs(net: Net, source: str | Path, default: float | None = None) -> np.ndarray:
    df, path = _read_source(net, source)
    idx = net.index()
    a = df["u"].map(idx)
    b = df["v"].map(idx)
    ok = a.notna() & b.notna()
    lo = np.minimum(a[ok], b[ok]).astype(np.int64)
    hi = np.maximum(a[ok], b[ok]).astype(np.int64)
    key = lo * net.n + hi
    s = pd.Series(df.loc[ok, "p"].to_numpy(float), index=key).groupby(level=0).mean()
    ekey = net.edges[:, 0] * net.n + net.edges[:, 1]
    p = s.reindex(ekey).to_numpy()
    miss = np.isnan(p)
    if miss.any():
        if default is None:
            raise ValueError(f"{miss.sum()} of {net.m} edges have no p in {path}")
        p[miss] = default
    if (p < 0).any() or (p > 1).any():
        raise ValueError("probabilities must lie in [0, 1]")
    return p


def get_probs(net: Net, source: str | None = None, p_flat: float | None = None) -> np.ndarray:
    """Learned p from config.P_SOURCE (or `source`); flat p when both are None.
    The combined graph has no learned p, so it always gets the flat value."""
    source = config.P_SOURCE if source is None else source
    if source is None or source == "flat" or net.name == "combined":
        return flat_probs(net, p_flat if p_flat is not None else
                          (config.P_FLAT_COMBINED if net.name == "combined" else None))
    return load_probs(net, source)
