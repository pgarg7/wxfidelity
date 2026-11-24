"""Extreme-event maps stage: T2M crops of the six temperature cases -> maps_a/crops/{init}_{region}.npz.

Each case is drawn in its pre-declared region; the valid day is the observed peak day (starts are 3 days before the
peak, so leads 72-90 h). For each forecast (m000) and ERA5, a crop over the region +/- 8 degrees of the daily-mean
anomaly of the peak day (four 6-hourly times) relative to the trend-aware expectation mu, and sigma, so maps can be
drawn in K or in sigma units.
"""
from __future__ import annotations

import datetime as dt
import json

import netCDF4 as nc
import numpy as np

from ..config import Config
from ..constants import LAT, NLON
from ..io.results import save_npz
from ..io.storage import open_store
from ..sphere.grid import to_721
from .events import Context, _dataset

MARGIN = 8.0
LEADS = [72, 78, 84, 90]


def crop_index(box):
    la0, la1, lo0, lo1 = box
    rows = np.where((LAT >= la0 - MARGIN) & (LAT <= la1 + MARGIN))[0]
    lons = np.arange(lo0 - MARGIN, lo1 + MARGIN + 0.001, 0.25) % 360
    cols = np.round(lons / 0.25).astype(int) % NLON
    return rows, cols, np.arange(lo0 - MARGIN, lo1 + MARGIN + 0.001, 0.25)


def reference(ctx: Context, init, rows, cols):
    t0 = dt.datetime.strptime(init, "%Y%m%dT%H%M%SZ")
    mus, sig = [], []
    for h in LEADS:
        mu, s, _, _ = ctx.t2m_reference(t0 + dt.timedelta(hours=h))
        mus.append(mu[np.ix_(rows, cols)]); sig.append(s[np.ix_(rows, cols)])
    return np.stack(mus), np.mean(sig, 0)


def run(cfg: Config, store=None) -> list:
    store = store or open_store(cfg.forecasts)
    ctx = Context(cfg)
    written = []
    for init, reg, sign in cfg.registry.temperature_cases:
        rows, cols, lon_axis = crop_index(ctx.regions[reg])
        mu, sigma = reference(ctx, init, rows, cols)
        with nc.Dataset(cfg.era5.verification.format(init=init)) as d:
            L = list(np.array(d["lead_hours"][:], dtype=int))
            era = np.stack([np.array(d["t2m"][L.index(h)], dtype=np.float64)[np.ix_(rows, cols)] for h in LEADS])
        out = {"lat": LAT[rows], "lon": lon_axis, "sigma": sigma, "era5_anom": (era - mu).mean(0),
               "lsm": ctx.land[np.ix_(rows, cols)].astype(np.float32)}
        for m in cfg.registry.forecasts:
            with _dataset(store.read(m, init, "m000")) as d:
                L = list(np.array(d["lead_hours"][:], dtype=int)); lat = np.array(d["latitude"][:], float)
                f = np.stack([to_721(np.array(d["t2m"][L.index(h)], dtype=np.float64), lat)[np.ix_(rows, cols)] for h in LEADS])
            out[f"{m}_anom"] = (f - mu).mean(0)
        name = f"{init}_{reg}"
        p = save_npz(cfg.layout.maps_crops / f"{name}.npz", out,
                     {"init": init, "region": reg, "sign": sign, "box": ctx.regions[reg], "leads": LEADS})
        written.append(p)
        print(f"{name}: crop {len(rows)}x{len(cols)} saved", flush=True)
    return written
