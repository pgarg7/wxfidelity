"""Physical-balance residuals at 500 hPa over 30-60 degrees N and S, with cell-area weights (manuscript Methods).

R_i = <|A - B|^2> / (<|A|^2> + <|B|^2>), bounded in [0, 2]; 0 is exact balance.
  geostrophy:   A = f k x v (500 hPa),        B = grad Phi500
  divergence:   NDR = <div^2> / <vort^2> at 500 hPa (ratio of mean squares)
  thermal wind: A = f (v850 - v500),          B = Rd ln(850/500) k x grad Tbar   (needs the snapshot levels)
  hydrostatic:  A = Phi500 - Phi850,          B = Rd int Tv dln p over 500-850   (needs the snapshot levels)

Tbar is the 500-850 hPa layer mean of the temperature T, as in the computation behind the paper's numbers
(``thermal_wind_temperature="T"``, the default). ``"Tv"`` uses the layer-mean virtual temperature instead, as the
Methods text describes; results then differ slightly from the published ones.
"""
from __future__ import annotations

import numpy as np

from ..constants import EPSILON, G, LAT, LON, OMEGA, RADIUS, RD
from ..sphere.grid import area_mean

LEVELS = (500.0, 600.0, 700.0, 850.0)


def _ddx(a, coslat, dlam):
    return (np.roll(a, -1, axis=-1) - np.roll(a, 1, axis=-1)) / (2 * dlam * RADIUS * np.maximum(coslat, 1e-10))


def _ddy(a, latr):
    return np.gradient(a, latr, axis=-2, edge_order=2) / RADIUS


def balance_residuals(z500, u500, v500, extra: dict | None = None, lat=LAT, lon=LON,
                      thermal_wind_temperature: str = "T") -> dict:
    """Normalised residuals (see module docstring). ``z500`` is geopotential height in m; ``extra`` holds the
    snapshot fields t500, t600, t700, t850, q500, q600, q700, q850, u850, v850, z850."""
    if thermal_wind_temperature not in ("T", "Tv"):
        raise ValueError("thermal_wind_temperature must be 'T' or 'Tv'")
    latr = np.deg2rad(lat)
    coslat = np.cos(latr)[:, None]
    fcor = 2 * OMEGA * np.sin(latr)[:, None]
    dlam = np.deg2rad(lon[1] - lon[0])
    rows = ((np.abs(lat) >= 30) & (np.abs(lat) <= 60)).astype(float)
    m = lambda x: area_mean(x, rows)
    phi = z500 * G
    ax, ay, bx, by = fcor * v500, -fcor * u500, _ddx(phi, coslat, dlam), _ddy(phi, latr)
    out = {"geostrophy": m((ax - bx) ** 2 + (ay - by) ** 2) / (m(ax ** 2 + ay ** 2) + m(bx ** 2 + by ** 2))}
    div = _ddx(u500, coslat, dlam) + _ddy(v500 * coslat, latr) / np.maximum(coslat, 1e-10)
    vor = _ddx(v500, coslat, dlam) - _ddy(u500 * coslat, latr) / np.maximum(coslat, 1e-10)
    out["divergence"] = m(div ** 2) / m(vor ** 2)
    if extra is not None:
        logp = np.log(np.array(LEVELS))
        T = np.stack([extra["t500"], extra["t600"], extra["t700"], extra["t850"]])
        Q = np.stack([extra["q500"], extra["q600"], extra["q700"], extra["q850"]])
        tv = T * (1 + (1 / EPSILON - 1) * Q)
        tbar = np.trapezoid(T if thermal_wind_temperature == "T" else tv, logp, axis=0) / np.log(850 / 500)
        ex, ey = RD * np.log(850 / 500) * _ddy(tbar, latr), -RD * np.log(850 / 500) * _ddx(tbar, coslat, dlam)
        sx, sy = fcor * (extra["u850"] - u500), fcor * (extra["v850"] - v500)
        out["thermal_wind"] = m((sx - ex) ** 2 + (sy - ey) ** 2) / (m(sx ** 2 + sy ** 2) + m(ex ** 2 + ey ** 2))
        hyd_b = RD * np.trapezoid(tv, logp, axis=0)
        hyd_a = (z500 - extra["z850"]) * G
        out["hydrostatic"] = m((hyd_a - hyd_b) ** 2) / (m(hyd_a ** 2) + m(hyd_b ** 2))
    return out


def balance_from_moments(mom: dict) -> dict:
    """The same normalised residuals from archived balance moments (keys <name>_a2, <name>_b2, <name>_residual2,
    divergence2, vorticity2, kinetic_energy500), as written by the inference diagnostics at every lead."""
    out = {}
    for k in ("geostrophy", "thermal_wind", "hydrostatic"):
        a2, b2, r2 = mom[f"{k}_a2"], mom[f"{k}_b2"], mom[f"{k}_residual2"]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[k] = np.where(a2 + b2 > 0, r2 / (a2 + b2), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["divergence"] = mom["divergence2"] / mom["vorticity2"]
    out["kinetic_energy500"] = mom["kinetic_energy500"]
    return out
