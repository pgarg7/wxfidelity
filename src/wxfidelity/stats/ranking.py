"""Rank statistics."""
from __future__ import annotations

import numpy as np


def kendall_w(ranks):
    """Kendall's coefficient of concordance W for ranks of shape (k schemes, n forecasts); no tie correction
    (as in the paper, where ties do not occur)."""
    ranks = np.asarray(ranks, float)
    k, n = ranks.shape
    R = ranks.sum(0)
    S = np.sum((R - R.mean()) ** 2)
    return 12 * S / (k ** 2 * (n ** 3 - n))


def rank(x):
    """Ranks 1..n of x (1 = smallest); tied values get the average of their ranks."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        tie = x == v
        if tie.sum() > 1:
            r[tie] = r[tie].mean()
    return r


def spearman(a, b):
    """Spearman rank correlation (Pearson correlation of average ranks)."""
    return float(np.corrcoef(rank(a), rank(b))[0, 1])
