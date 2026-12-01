"""Ensemble scores (numpy)."""
from __future__ import annotations

import numpy as np


def crps_fair(members: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Fair (finite-member unbiased) CRPS per grid point; members: (M, ...). Ferro (2013)."""
    M = members.shape[0]
    t1 = np.mean(np.abs(members - obs[None]), axis=0)
    xs = np.sort(members, axis=0)
    i = np.arange(1, M + 1, dtype=np.float64).reshape((M,) + (1,) * obs.ndim)
    t2 = 2 * np.sum((2 * i - M - 1) * xs, axis=0) / (M * (M - 1))   # = E|X - X'| with fair weights
    return t1 - 0.5 * t2
