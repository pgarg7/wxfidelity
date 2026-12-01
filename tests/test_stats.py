"""Resampling and rank statistics."""
import numpy as np
import pytest

from wxfidelity.stats import block_bootstrap_indices, jackknife_ci90, kendall_w, rank, spearman


def test_block_bootstrap_is_deterministic_and_blocked():
    a, b = block_bootstrap_indices(30), block_bootstrap_indices(30)
    assert a.shape == (2000, 30) and np.array_equal(a, b)
    assert np.all(np.diff(a[:, :3], axis=1) == 1)          # the first block is 3 consecutive dates


def test_jackknife_of_a_constant_has_zero_width():
    lo, hi = jackknife_ci90(lambda ix: 2.0, 30)
    assert lo == hi == 2.0


def test_kendall_w():
    r = np.tile(np.arange(1, 15), (5, 1))
    assert kendall_w(r) == 1.0
    assert abs(kendall_w(np.array([[1, 2, 3], [3, 2, 1]]))) < 1e-12


def test_rank_and_spearman():
    assert list(rank([10, 20, 20, 5])) == [2, 3.5, 3.5, 1]
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0 and spearman([1, 2, 3], [3, 2, 1]) == -1.0


def test_t95_quantile():
    from wxfidelity.stats import jackknife_quantile, n_blocks, t95
    assert t95(9) == pytest.approx(1.8331129, abs=1e-6) and t95(1) == pytest.approx(6.3137515, abs=1e-6)
    assert t95(31) == pytest.approx(1.6955188, abs=1e-6)                # first value from the series beyond the table
    assert t95(10 ** 6) == pytest.approx(1.6448536, abs=1e-5) and t95(0) == 0.0
    q = [t95(d) for d in range(1, 200)]
    assert all(a > b for a, b in zip(q, q[1:]))                         # decreasing towards the normal quantile
    assert n_blocks(30) == 10 and jackknife_quantile(30) == t95(9)      # the paper: ten blocks of three start dates
    assert n_blocks(3) == 3 and jackknife_quantile(3) == t95(2)         # a three-date cohort: blocks of one


def test_jackknife_interval_uses_the_t_quantile():
    from wxfidelity.stats import t95
    x = np.random.default_rng(0).normal(size=30)
    lo, hi = jackknife_ci90(lambda ix: x[ix].mean(), 30)
    blocks = x.reshape(10, 3).mean(1)                                   # for a mean, SE_jack is the standard error of the block means
    se = blocks.std(ddof=1) / np.sqrt(10)
    assert (hi - lo) / 2 == pytest.approx(t95(9) * se, rel=1e-10) and (lo + hi) / 2 == pytest.approx(x.mean())


def test_interval_of_a_mean_is_the_t_interval_of_the_block_means():
    from wxfidelity.stats import mean_ci90, t95
    rng = np.random.default_rng(3); x = rng.normal(0, 1, (30, 4))
    lo, hi = mean_ci90(x)
    blocks = x.reshape(10, 3, 4).mean(1); se = blocks.std(0, ddof=1) / np.sqrt(10)
    assert np.allclose(lo, x.mean(0) - t95(9) * se) and np.allclose(hi, x.mean(0) + t95(9) * se)
    lo2, hi2 = mean_ci90(x, func=lambda m: m ** 2)                   # a function of the date mean
    assert lo2.shape == (4,) and np.all(lo2 <= x.mean(0) ** 2) and np.all(hi2 >= x.mean(0) ** 2)
    x[3, 0] = np.nan; assert np.isfinite(mean_ci90(x)).all()          # a missing date is left out of the mean


def test_block_jackknife_covers_a_mean_better_than_the_percentile_block_bootstrap():
    """Ten blocks of three dates: the nominal 90% percentile block bootstrap covers about 85%, the jackknife about 90%."""
    from wxfidelity.stats import mean_ci90
    rng = np.random.default_rng(8); hit_j = hit_b = 0; reps = 600
    for _ in range(reps):
        y = rng.standard_normal(30)
        lo, hi = mean_ci90(y); hit_j += lo <= 0 <= hi
        m = y[block_bootstrap_indices(30, 400, seed=int(rng.integers(1 << 30)))].mean(1)
        lo, hi = np.quantile(m, [0.05, 0.95]); hit_b += lo <= 0 <= hi
    assert 0.86 < hit_j / reps < 0.94 and hit_b / reps < hit_j / reps - 0.02
