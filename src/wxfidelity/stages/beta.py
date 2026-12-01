"""Forecast-selected tail calibration stage: per forecast (member m000) -> events_b/per_file/{name}.npz.

The calibration slope beta = <z_f z_a>/<z_f^2> measures reliability only on a set selected by the FORECAST
(z_f >= 2): there a conditional-mean forecast scores 1 and an ideal sampler P. (On the set selected by the observation
it mixes calibration with information.) Sufficient statistics for T2M (warm/cold, 21 regions, trend-aware reference)
and 10 m wind (ERA5 99th-percentile threshold per region and valid time), with the helpers of the extremes stage.
"""
from __future__ import annotations

import datetime as dt
import time

import netCDF4 as nc
import numpy as np

from ..config import Config
from ..io.results import save_npz
from ..io.storage import open_store
from ..sphere.grid import to_721
from ._runner import Runner
from .events import W2D, Context, _dataset, era_fields, tail_stats


def beta_stats(fc_t2m, era_t2m, fu, fv, eu, ev, init_dt, leads, ctx: Context):
    out = {}
    for i, h in enumerate(leads):
        if h == 0 or h > 240 or h % 24:
            continue
        valid = init_dt + dt.timedelta(hours=int(h))
        mu, sig, _, _ = ctx.t2m_reference(valid)
        za = (era_t2m[i] - mu) / sig
        zf = (fc_t2m[i] - mu) / sig
        for sign, name in ((1.0, "warm"), (-1.0, "cold")):
            a, f = sign * za, sign * zf
            for reg, mask in ctx.masks.items():
                out[f"t2m_ftail2/{name}/{reg}/d{h // 24}"] = tail_stats(a, f, W2D, mask & (f >= 2))
        sf = np.hypot(fu[i], fv[i]); se = np.hypot(eu[i], ev[i])
        for reg, mask in ctx.mask_region_only.items():
            thr = np.quantile(se[mask], 0.99)
            out[f"wind_ftail99/{reg}/d{h // 24}"] = tail_stats(se, sf, W2D, mask & (sf >= thr))
    return out


def analyse(source, init, era, ctx: Context):
    init_dt = dt.datetime.strptime(init, "%Y%m%dT%H%M%SZ")
    with _dataset(source) as d:
        leads = np.array(d["lead_hours"][:], dtype=int)
        lat = np.array(d["latitude"][:], float)
        n = int((leads <= 240).sum())
        fc = {v: to_721(np.array(d[v][:n], dtype=np.float64), lat) for v in ("t2m", "u10m", "v10m")}
    return beta_stats(fc["t2m"], era["t2m"][:n], fc["u10m"], fc["v10m"], era["u10m"][:n], era["v10m"][:n], init_dt, leads[:n], ctx)


def run(cfg: Config, inits, models=None, store=None, overwrite=False) -> int:
    models = models or cfg.registry.forecasts
    store = store or open_store(cfg.forecasts)
    ctx = Context(cfg)
    runner = Runner(cfg, "beta")
    for init in inits:
        era = era_fields(cfg, init)
        for model, member in store.jobs(init, models):
            if member != "m000":
                continue
            name = f"{model}_{init}_{member}"
            path = cfg.layout.events_b_files / f"{name}.npz"
            if runner.done(path, overwrite):
                continue
            t0 = time.time()
            try:
                src = store.read(model, init, member); t1 = time.time()
                res = analyse(src, init, era, ctx); del src
                runner.mirror(save_npz(path, res, {"model": model, "init": init, "member": member}))
                print(f"[{init}] beta {name}: read {t1 - t0:.0f}s analyse {time.time() - t1:.0f}s", flush=True)
            except Exception as e:                                     # noqa: BLE001 - logged, the run carries on
                runner.failed(name, e)
    return runner.summary()
