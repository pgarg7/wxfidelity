"""Spherical-harmonic transforms with torch-harmonics (equiangular grid, orthonormal, lmax = 360).

Needs the [stages] extra (torch, torch-harmonics). With norm='ortho', the sum over m of |c_lm|^2 (m > 0 counted
twice) / (4 pi) equals the area-mean square of the band-limited field (Parseval ratio 0.999998 on ERA5 fields).
"""
from __future__ import annotations

import numpy as np
import torch
import torch_harmonics as th

from ..constants import LMAX, NLAT, NLON


class Spectral:
    """Per-degree energy and cross-energy of fields on the 721 x 1440 grid.

    ``dtype="float32"`` (default) reproduces the paper: fields are cast to float32 before the transform and the
    per-degree sums are returned in float64. ``dtype="float64"`` runs the transform in double precision."""

    def __init__(self, device: str = "cuda", dtype: str = "float32"):
        if dtype not in ("float32", "float64"):
            raise ValueError("dtype must be 'float32' or 'float64'")
        self.device = device
        self.dtype = dtype
        sht = th.RealSHT(NLAT, NLON, lmax=LMAX, mmax=LMAX, grid="equiangular", norm="ortho")
        if dtype == "float64":
            sht = sht.double()
        self.sht = sht.to(device)

    def coeffs(self, fields: np.ndarray) -> torch.Tensor:
        """fields: (..., 721, 1440) float, NaN allowed only in the south-pole row (set to the mean of the row above)."""
        x = np.array(fields, dtype=np.float32 if self.dtype == "float32" else np.float64, copy=True)
        if np.isnan(x[..., -1, :]).any():
            x[..., -1, :] = np.nanmean(x[..., -2, :], axis=-1, keepdims=True)
        if not np.isfinite(x).all():
            raise ValueError("non-finite values inside the grid")
        t = torch.from_numpy(x).to(self.device)
        return self.sht(t)

    @staticmethod
    def _mweight(c: torch.Tensor) -> torch.Tensor:
        w = torch.full((c.shape[-1],), 2.0, device=c.device)
        w[0] = 1.0
        return w

    def energy(self, c: torch.Tensor) -> np.ndarray:
        """Per-degree energy E(l) = sum_m |c_lm|^2 (m > 0 doubled) / (4 pi); shape (..., LMAX)."""
        e = (c.abs() ** 2 * self._mweight(c)).sum(-1) / (4 * np.pi)
        return e.double().cpu().numpy()

    def cross(self, c1: torch.Tensor, c2: torch.Tensor) -> np.ndarray:
        """Per-degree cross-energy C(l) = sum_m Re(c1 conj(c2)) (m > 0 doubled) / (4 pi)."""
        e = ((c1 * c2.conj()).real * self._mweight(c1)).sum(-1) / (4 * np.pi)
        return e.double().cpu().numpy()
