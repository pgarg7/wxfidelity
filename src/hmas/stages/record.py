"""Out-of-record temperatures, matched: per forecast (member m000) -> events_c/per_file/{name}.npz.

Where ERA5 exceeds the local 1990-2023 record of 2 m temperature, every imperfect forecast falls short of it. Those
points are selected on the observed outcome, so the shortfall is expected whether or not a forecast can extrapolate
beyond the range it was trained on (the regression to the mean behind the tail attenuation alpha). The test of
extrapolation is a matched comparison: the error at the points beyond the record against the error at points that are
equally anomalous (the same standardised anomaly z_a of ERA5, in bins of 0.25 sigma, in the same region and at the
same lead) but within the record. A forecast that only regresses to the mean has the same error in both sets; one
that cannot leave its training range falls short by more beyond the record.

Per daily lead to 240 h, sign (warm: z, cold: -z) and region (the 21 land regions and all land), with the trend-aware
reference and the cell-area weights of the extremes stage:
  t2m_zbins/{sign}/{region}/d{k}    (2, 5, NB): for the points within the record [0] and beyond it [1], per bin of
        z_a >= 0: sum of weights, sum w z_a, sum w (z_f - z_a), sum w (F - A) in K (negative: too mild), count
  t2m_frecord/{sign}/{region}/d{k}  (6,): area and count of the points where ERA5 is beyond the record, where the
        forecast is, and where both are (does the forecast itself go beyond the record, and in the right places?)
``hmas.aggregate.record`` pools the start dates and forms the matched comparison.
"""
from __future__ import annotations

import datetime as dt
import time

import numpy as np

from ..config import Config
from ..constants import RECORD_STATS as STATS, RECORD_ZBINS as ZBINS
from ..io.results import save_npz
from ..io.storage import ForecastFields, open_store
from ..sphere.grid import to_721
from ._runner import Runner
from .events import W2D, Context, _dataset, era_fields

NB = len(ZBINS)


def zbin_stats(a, f, err, w, mask, rec):
    """(2, 5, NB) sufficient statistics per z_a bin for the points of ``mask`` within the record [0] and beyond it [1];
    a, f: signed standardised anomalies of ERA5 and the forecast, err: signed error in K, rec: beyond-record flag."""
    m = mask & np.isfinite(a) & np.isfinite(f) & (a >= 0)
    am, fm, ww = a[m], f[m], w[m]
    idx = np.clip(np.digitize(am, ZBINS) - 1, 0, NB - 1) + NB * rec[m]
    cols = (ww, ww * am, ww * (fm - am), ww * err[m], np.ones_like(ww))
    return np.stack([np.bincount(idx, weights=c, minlength=2 * NB).reshape(2, NB) for c in cols], axis=1)


def record_stats(fc_t2m, era_t2m, init_dt, leads, ctx: Context) -> dict:
    out = {}
    for i, h in enumerate(leads):
        if h == 0 or h > 240 or h % 24:
            continue
        valid = init_dt + dt.timedelta(hours=int(h))
        mu, sig, tmin, tmax = ctx.t2m_reference(valid)
        za = (era_t2m[i] - mu) / sig
        zf = (fc_t2m[i] - mu) / sig
        for sign, name in ((1.0, "warm"), (-1.0, "cold")):
            a, f = sign * za, sign * zf
            rec_a = era_t2m[i] > tmax if sign > 0 else era_t2m[i] < tmin
            rec_f = fc_t2m[i] > tmax if sign > 0 else fc_t2m[i] < tmin
            err = sign * (fc_t2m[i] - era_t2m[i])
            ok = np.isfinite(a) & np.isfinite(f)
            for reg, mask in ctx.masks.items():
                key = f"{name}/{reg}/d{h // 24}"
                out[f"t2m_zbins/{key}"] = zbin_stats(a, f, err, W2D, mask, rec_a)
                m = mask & ok; ma, mf, mb = m & rec_a, m & rec_f, m & rec_a & rec_f
                out[f"t2m_frecord/{key}"] = np.array([W2D[ma].sum(), W2D[mf].sum(), W2D[mb].sum(), ma.sum(), mf.sum(), mb.sum()], float)
    return out


def analyse(source, init, era, ctx: Context) -> dict:
    init_dt = dt.datetime.strptime(init, "%Y%m%dT%H%M%SZ")
    if isinstance(source, ForecastFields):
        leads = np.asarray(source.lead_hours, dtype=int); n = int((leads <= 240).sum())
        t2m = to_721(np.asarray(source.fields["t2m"][:n], np.float64), source.lat)
    else:
        with _dataset(source) as d:
            leads = np.array(d["lead_hours"][:], dtype=int); n = int((leads <= 240).sum())
            t2m = to_721(np.array(d["t2m"][:n], dtype=np.float64), np.array(d["latitude"][:], float))
    return record_stats(t2m, era["t2m"][:n], init_dt, leads[:n], ctx)


def run(cfg: Config, inits, models=None, store=None, overwrite=False) -> int:
    models = models or cfg.registry.forecasts
    store = store or open_store(cfg.forecasts)
    ctx = Context(cfg)
    runner = Runner(cfg, "record")
    for init in inits:
        era = None
        for model, member in store.jobs(init, models):
            if member != "m000":
                continue
            name = f"{model}_{init}_{member}"
            path = cfg.layout.events_c_files / f"{name}.npz"
            if runner.done(path, overwrite):
                continue
            t0 = time.time()
            try:
                era = era or era_fields(cfg, init)
                src = store.read(model, init, member); t1 = time.time()
                res = analyse(src, init, era, ctx); del src
                runner.mirror(save_npz(path, res, {"model": model, "init": init, "member": member}))
                print(f"[{init}] record {name}: read {t1 - t0:.0f}s analyse {time.time() - t1:.0f}s", flush=True)
            except Exception as e:                                     # noqa: BLE001 - logged, the run carries on
                runner.failed(name, e)
    return runner.summary()
