"""Uncertainty over start dates (manuscript Methods, "Uncertainty").

Plain date means use 90% percentile intervals from a moving-block bootstrap over the start dates in time order (block
3, so overlapping 15-day verification windows stay together; Kunsch 1989), 2000 resamples, the same resamples for
every forecast (paired). Nonlinear statistics of date means use a delete-one-block jackknife over the same blocks.
With fewer than 9 start dates the block is shortened to a third of the dates (``effective_block``), so a small cohort
still has at least three blocks; the paper's 30 dates use blocks of 3.
"""
from __future__ import annotations

import numpy as np

NBOOT, BLOCK, SEED = 2000, 3, 20261023


def effective_block(n: int, block: int = BLOCK) -> int:
    """The block length used for n dates: the setting, but at most a third of the dates (so a cohort of a few start
    dates still has at least three blocks; with the paper's 30 dates the setting of 3 is used unchanged)."""
    return max(1, min(int(block), int(n) // 3)) if n else int(block)


def block_bootstrap_indices(n, nboot=NBOOT, block=BLOCK, seed=SEED):
    """(nboot, n) indices of moving-block bootstrap resamples of n dates."""
    block = effective_block(n, block)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(nboot, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(nboot, -1)[:, :n]
    return idx


def ci90(samples):
    """5th and 95th percentiles over the first axis (NaNs ignored)."""
    return np.nanpercentile(samples, [5, 95], axis=0)


def jackknife_ci90(stat, n, block=BLOCK):
    """Delete-one-block jackknife for nonlinear statistics of date means (spectral ratios, SFI, SII, balance ratios).

    The percentile block bootstrap is biased low for these, because resamples with duplicated dates add noise to
    |log R|. Returns (lo, hi) = theta_hat -/+ 1.645 SE_jack; ``stat(idx)`` evaluates the statistic on dates idx."""
    block = effective_block(n, block)
    full = np.asarray(stat(np.arange(n)), dtype=float)
    blocks = [np.arange(s, min(s + block, n)) for s in range(0, n, block)]
    g = len(blocks)
    reps = np.stack([np.asarray(stat(np.setdiff1d(np.arange(n), b)), dtype=float) for b in blocks])
    se = np.sqrt((g - 1) / g * np.sum((reps - reps.mean(0)) ** 2, axis=0))
    return np.stack([full - 1.645 * se, full + 1.645 * se])
