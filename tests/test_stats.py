"""Resampling and rank statistics."""
import numpy as np

from hmas.stats import block_bootstrap_indices, jackknife_ci90, kendall_w, rank, spearman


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
