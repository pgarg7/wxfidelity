"""Grid-point scores with exact cell-area weights (numpy). GPU twins: ``wxfidelity.backends.torch_ops``."""
from __future__ import annotations

import numpy as np

from ..sphere.grid import area_mean


def rmse(f: np.ndarray, a: np.ndarray, mask_rows=None) -> np.ndarray:
    return np.sqrt(area_mean((f - a) ** 2, mask_rows))


def acc(f: np.ndarray, a: np.ndarray, clim: np.ndarray, mask_rows=None) -> np.ndarray:
    """Uncentred anomaly correlation against the climatology at the valid time."""
    fa, aa = f - clim, a - clim
    return area_mean(fa * aa, mask_rows) / np.sqrt(area_mean(fa ** 2, mask_rows) * area_mean(aa ** 2, mask_rows))


def bonavita_geer(f: np.ndarray, a: np.ndarray, clim: np.ndarray, mask_rows=None) -> dict:
    """Bonavita & Geer (2026) debiased, area-weighted FI, IE, NE, SDAF, SDAV, ACC (their Appendix A, A1-A12).

    STDE^2 = IE^2 + NE^2 holds exactly for each single forecast."""
    fa, aa = f - clim, a - clim
    df = fa - area_mean(fa, mask_rows)[..., None, None]
    da = aa - area_mean(aa, mask_rows)[..., None, None]
    p = area_mean(df * da, mask_rows)
    sdaf = np.sqrt(area_mean(df ** 2, mask_rows))
    sdav = np.sqrt(area_mean(da ** 2, mask_rows))
    fi = p / sdav ** 2
    ie = np.abs(1 - fi) * sdav
    ne = np.sqrt(area_mean((df - fi[..., None, None] * da) ** 2, mask_rows))
    stde = np.sqrt(area_mean((df - da) ** 2, mask_rows))
    return {"FI": fi, "IE": ie, "NE": ne, "SDAF": sdaf, "SDAV": sdav, "ACC": p / (sdaf * sdav), "STDE": stde}
