"""Shared helpers of the aggregation steps: finding the stage records and the lead indices of the summary days."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..io.results import load_npz


def load(path):
    """npz record with "/" keys (the aggregation scripts' ``load``)."""
    return load_npz(path)


def inits(run_dir: Path) -> list[str]:
    """Start dates that have an ERA5 record in run_a/per_file, sorted (time order)."""
    return sorted({p.name.split("_")[1] for p in Path(run_dir).glob("era5_*.npz")})


def files(run_dir: Path, model: str, init: str) -> list[Path]:
    """Records of all members of one forecast, m000 first (incomplete '.partial.npz' files are ignored)."""
    return sorted(p for p in Path(run_dir).glob(f"{model}_{init}_m*.npz") if not p.name.endswith(".partial.npz"))


def day_index(lead_hours, days) -> list[int]:
    L = list(lead_hours)
    return [L.index(24 * d) for d in days]


def as_float(x):
    return np.asarray(x, dtype=float)
