"""Uncertainty over start dates (manuscript Methods, "Uncertainty").

Every 90% interval over the start dates is a delete-one-block jackknife over the dates in time order (blocks of 3, so
that overlapping 15-day verification windows stay together), with the Student-t quantile for (number of blocks - 1)
degrees of freedom (1.833 for the paper's ten blocks), because the jackknife variance is itself estimated from that
many deleted blocks. For a plain mean over dates this is the classical t interval of the block means; for a nonlinear
statistic of date means (spectral ratios, SFI, SII, balance ratios) it is the delta-method interval. With ten blocks a
percentile moving-block bootstrap covers about 85% for a nominal 90% (it has neither the t quantile nor the
small-sample variance correction), so it is no longer used for intervals; ``block_bootstrap_indices`` remains for
resampling tests.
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


# 0.95 quantile of Student's t for 1..30 degrees of freedom (kept as constants so that only numpy is needed); above 30
# the Cornish-Fisher series in 1/dof is exact to 1e-8.
_T95 = (6.313751514675037, 2.9199855803537242, 2.3533634348018233, 2.1318467863266495, 2.0150483733330233,
        1.9431802805153042, 1.8945786050900062, 1.8595480375308973, 1.833112932656237, 1.8124611228116756,
        1.7958848187040433, 1.782287555649319, 1.7709333959868725, 1.761310135774891, 1.753050355692572,
        1.7458836762762495, 1.7396067260750725, 1.7340636066175388, 1.7291328115213682, 1.7247182429207866,
        1.720742902811878, 1.7171443743802424, 1.713871527747048, 1.710882079909428, 1.7081407612518986,
        1.7056179197592727, 1.7032884457221265, 1.7011309342659313, 1.6991270265334972, 1.697260886593957)
_Z95 = 1.6448536269514722


def t95(dof) -> float:
    """0.95 quantile of Student's t (the multiplier of a two-sided 90% interval); 0 when there is no degree of freedom."""
    dof = int(dof)
    if dof < 1:
        return 0.0
    if dof <= len(_T95):
        return _T95[dof - 1]
    z, v = _Z95, float(dof)
    return (z + (z ** 3 + z) / (4 * v) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * v ** 2)
            + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * v ** 3)
            + (79 * z ** 9 + 776 * z ** 7 + 1482 * z ** 5 - 1920 * z ** 3 - 945 * z) / (92160 * v ** 4))


def n_blocks(n: int, block: int = BLOCK) -> int:
    """Number of delete-one blocks for n start dates."""
    return len(range(0, n, effective_block(n, block))) if n else 0


def jackknife_quantile(n: int, block: int = BLOCK) -> float:
    """The multiplier of SE_jack in a 90% jackknife interval over n start dates: t95(blocks - 1)."""
    return t95(n_blocks(n, block) - 1)


def ci90(samples):
    """5th and 95th percentiles over the first axis (NaNs ignored)."""
    return np.nanpercentile(samples, [5, 95], axis=0)


def mean_ci90(x, block=BLOCK, func=None):
    """90% interval of a mean over start dates: x has the dates on its first axis; ``func`` (optional) maps the date
    mean to the statistic (e.g. a lead-time horizon). NaNs are ignored in the mean. Returns (lo, hi) stacked."""
    x = np.asarray(x, dtype=float)
    f = func or (lambda m: m)
    return jackknife_ci90(lambda ix: f(np.nanmean(x[ix], axis=0)), len(x), block)


def jackknife_ci90(stat, n, block=BLOCK):
    """Delete-one-block jackknife interval of a statistic of the start dates (means and nonlinear statistics of date
    means alike).

    Returns (lo, hi) = theta_hat -/+ t SE_jack with t = t95(g - 1) for g blocks (1.833 for g = 10; the normal 1.645
    would make the intervals 11% too narrow); ``stat(idx)`` evaluates the statistic on dates idx."""
    block = effective_block(n, block)
    full = np.asarray(stat(np.arange(n)), dtype=float)
    blocks = [np.arange(s, min(s + block, n)) for s in range(0, n, block)]
    g = len(blocks)
    reps = np.stack([np.asarray(stat(np.setdiff1d(np.arange(n), b)), dtype=float) for b in blocks])
    se = np.sqrt((g - 1) / g * np.sum((reps - reps.mean(0)) ** 2, axis=0))
    q = t95(g - 1)
    return np.stack([full - q * se, full + q * se])
