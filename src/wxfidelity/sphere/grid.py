"""Area weights and grid normalisation on the 721 x 1440 equiangular grid (90N -> 90S, 0 -> 359.75E)."""
from __future__ import annotations

import numpy as np

from ..constants import BANDS, LAT, NLAT


def cell_area_weights(lat_deg: np.ndarray = LAT) -> np.ndarray:
    """Exact area fraction of each latitude row on an equiangular grid (difference of sin of the cell edges).

    Rows at the poles are half-cells. Weights sum to 1 over the sphere when broadcast over longitude and divided by
    the number of longitudes (cell areas, not cos(lat) applied after interpolation)."""
    half = 0.5 * abs(lat_deg[1] - lat_deg[0])
    top = np.clip(lat_deg + half, -90, 90)
    bot = np.clip(lat_deg - half, -90, 90)
    w = np.sin(np.deg2rad(top)) - np.sin(np.deg2rad(bot))
    return w / w.sum()


W_ROW = cell_area_weights()


def to_721(x: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Place a field on the 721-row grid, north to south. Fields stored south to north (-90 -> 90, e.g. GraphCast)
    are flipped; Aurora's 720 rows (90 -> -89.75) get a NaN south-pole row."""
    if x.shape[-2] == NLAT:
        if np.allclose(lat, LAT):
            return x
        if np.allclose(lat[::-1], LAT):
            return np.ascontiguousarray(x[..., ::-1, :])
        raise ValueError(f"unexpected 721-row latitudes {lat[0]}..{lat[-1]}")
    if x.shape[-2] == NLAT - 1 and np.isclose(lat[0], 90.0) and np.isclose(lat[-1], -89.75):
        pad = np.full(x.shape[:-2] + (1, x.shape[-1]), np.nan, dtype=x.dtype)
        return np.concatenate([x, pad], axis=-2)
    raise ValueError(f"unexpected latitude grid {x.shape}, {lat[0]}..{lat[-1]}")


def area_mean(x: np.ndarray, mask_rows: np.ndarray | None = None) -> np.ndarray:
    """Area-weighted mean over the last two axes, ignoring NaNs (Aurora's missing pole row)."""
    w = np.broadcast_to(W_ROW[:, None], x.shape[-2:]).astype(np.float64)
    if mask_rows is not None:
        w = w * mask_rows[:, None]
    valid = np.isfinite(x)
    num = np.nansum(np.where(valid, x, 0.0) * w, axis=(-2, -1))
    den = np.sum(np.where(valid, w, 0.0), axis=(-2, -1))
    return num / den


def band_rows(band: str, lat: np.ndarray = LAT) -> np.ndarray:
    """0/1 row mask of a latitude band of the grid-point scores (``constants.BANDS``; bounds inclusive)."""
    lo, hi = BANDS[band]
    return ((lat >= lo) & (lat <= hi)).astype(float)
