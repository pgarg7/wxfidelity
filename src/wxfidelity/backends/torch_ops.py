"""GPU (torch, float64) versions of the grid-point and balance scores in ``wxfidelity.scores``. Same definitions,
batched over leading dimensions; the tests check agreement with the numpy versions to 1e-10 relative.
All inputs are torch tensors (..., 721, 1440) on one device."""
from __future__ import annotations

import numpy as np
import torch

from ..constants import EPSILON, G, LAT, NLAT, NLON, OMEGA, RADIUS, RD
from ..scores.balance import LEVELS
from ..sphere.grid import W_ROW

_cache = {}


def _w(device, rows=None):
    key = (str(device), None if rows is None else rows.tobytes())
    if key not in _cache:
        w = torch.tensor(W_ROW, dtype=torch.float64, device=device)
        if rows is not None:
            w = w * torch.tensor(rows, dtype=torch.float64, device=device)
        _cache[key] = w[:, None].expand(NLAT, NLON).contiguous()
    return _cache[key]


def area_mean(x: torch.Tensor, rows=None) -> torch.Tensor:
    w = _w(x.device, rows)
    valid = torch.isfinite(x)
    num = torch.where(valid, x, 0.0).mul(w).sum((-2, -1))
    den = torch.where(valid, w, 0.0).sum((-2, -1))
    return num / den


def rmse(f, a, rows=None):
    return area_mean((f - a) ** 2, rows).sqrt()


def acc(f, a, clim, rows=None):
    fa, aa = f - clim, a - clim
    return area_mean(fa * aa, rows) / (area_mean(fa ** 2, rows) * area_mean(aa ** 2, rows)).sqrt()


def bonavita_geer(f, a, clim, rows=None) -> dict:
    fa, aa = f - clim, a - clim
    df = fa - area_mean(fa, rows)[..., None, None]
    da = aa - area_mean(aa, rows)[..., None, None]
    p = area_mean(df * da, rows)
    sdaf = area_mean(df ** 2, rows).sqrt()
    sdav = area_mean(da ** 2, rows).sqrt()
    fi = p / sdav ** 2
    return {"FI": fi, "IE": (1 - fi).abs() * sdav, "NE": area_mean((df - fi[..., None, None] * da) ** 2, rows).sqrt(),
            "SDAF": sdaf, "SDAV": sdav, "ACC": p / (sdaf * sdav), "STDE": area_mean((df - da) ** 2, rows).sqrt()}


def _ddx(a, coslat, dlam):
    return (torch.roll(a, -1, dims=-1) - torch.roll(a, 1, dims=-1)) / (2 * dlam * RADIUS * coslat.clamp_min(1e-10))


def _ddy(a, latr):
    return torch.gradient(a, spacing=(latr,), dim=-2, edge_order=2)[0] / RADIUS


def balance_residuals(z500, u500, v500, extra: dict | None = None, thermal_wind_temperature: str = "T") -> dict:
    """Batched over leading dims. Same formulas as ``wxfidelity.scores.balance.balance_residuals``."""
    if thermal_wind_temperature not in ("T", "Tv"):
        raise ValueError("thermal_wind_temperature must be 'T' or 'Tv'")
    dev = z500.device
    latr = torch.tensor(np.deg2rad(LAT), dtype=torch.float64, device=dev)
    coslat = torch.cos(latr)[:, None]
    fcor = 2 * OMEGA * torch.sin(latr)[:, None]
    dlam = float(np.deg2rad(0.25))
    rows = ((np.abs(LAT) >= 30) & (np.abs(LAT) <= 60)).astype(float)
    m = lambda x: area_mean(x, rows)
    phi = z500 * G
    ax, ay, bx, by = fcor * v500, -fcor * u500, _ddx(phi, coslat, dlam), _ddy(phi, latr)
    out = {"geostrophy": m((ax - bx) ** 2 + (ay - by) ** 2) / (m(ax ** 2 + ay ** 2) + m(bx ** 2 + by ** 2))}
    div = _ddx(u500, coslat, dlam) + _ddy(v500 * coslat, latr) / coslat.clamp_min(1e-10)
    vor = _ddx(v500, coslat, dlam) - _ddy(u500 * coslat, latr) / coslat.clamp_min(1e-10)
    out["divergence"] = m(div ** 2) / m(vor ** 2)
    if extra is not None:
        logp = torch.log(torch.tensor(LEVELS, dtype=torch.float64, device=dev))
        T = torch.stack([extra["t500"], extra["t600"], extra["t700"], extra["t850"]])
        Q = torch.stack([extra["q500"], extra["q600"], extra["q700"], extra["q850"]])
        tv = T * (1 + (1 / EPSILON - 1) * Q)
        tbar = torch.trapezoid(T if thermal_wind_temperature == "T" else tv, logp, dim=0) / np.log(850 / 500)
        ex, ey = RD * np.log(850 / 500) * _ddy(tbar, latr), -RD * np.log(850 / 500) * _ddx(tbar, coslat, dlam)
        sx, sy = fcor * (extra["u850"] - u500), fcor * (extra["v850"] - v500)
        out["thermal_wind"] = m((sx - ex) ** 2 + (sy - ey) ** 2) / (m(sx ** 2 + sy ** 2) + m(ex ** 2 + ey ** 2))
        hb = RD * torch.trapezoid(tv, logp, dim=0)
        ha = (z500 - extra["z850"]) * G
        out["hydrostatic"] = m((ha - hb) ** 2) / (m(ha ** 2) + m(hb ** 2))
    return out
