"""Tiny helpers to write notebooks from Python and execute them (nbconvert)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO = Path(__file__).resolve().parents[1]

SETUP = '''import sys, random
from pathlib import Path
REPO = Path.cwd().resolve()
if REPO.name == "notebooks":
    REPO = REPO.parent
sys.path.insert(0, str(REPO))

import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline

# Random seed 42 everywhere (Isaac's request). Per-run seeds are derived from 42 with
# src.config.derive_seed, so every result in this notebook is reproducible.
from src.config import SEED, derive_seed, set_global_seed
set_global_seed(SEED)
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30)
print("seed =", SEED)'''


def build(path: Path, cells: list[tuple[str, str]]) -> None:
    nb = new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.cells = [new_code_cell(SETUP)]
    for kind, text in cells:
        nb.cells.append(new_markdown_cell(text.strip()) if kind == "md" else new_code_cell(text.strip()))
    nbformat.write(nb, path)


def execute(path: Path, timeout: int = 1800) -> None:
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                    "--inplace", f"--ExecutePreprocessor.timeout={timeout}", str(path)], check=True,
                   cwd=str(path.parent))
