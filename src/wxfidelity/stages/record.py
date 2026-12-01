"""Out-of-record temperatures, matched: per forecast (member m000) -> events_c/per_file/{name}.npz.

Where ERA5 exceeds the local 1990-2023 record of 2 m temperature, every imperfect forecast falls short of it. Those
points are selected on the observed outcome, so the shortfall is expected whether or not a forecast can extrapolate
beyond the range it was trained on (the regression to the mean behind the tail attenuation alpha). The test of
extrapolation is a matched comparison: the error at the points beyond the record against the error at points that are
equally anomalous (the same standardised anomaly z_a of ERA5, in bins of 0.25 sigma, in the same region and at the
same lead) but within the record. The regions are used as disjoint strata here: a cell in two regions is counted in the
first. A forecast that only regresses to the mean has the same error in both sets; one
that cannot leave its training range falls short by more beyond the record.

Per daily lead to 240 h, sign (warm: z, cold: -z) and region (the 21 land regions and all land), with the trend-aware
reference and the cell-area weights of the extremes stage:
  t2m_zbins/{sign}/{region}/d{k}    (2, 5, NB): for the points within the record [0] and beyond it [1], per bin of
        z_a >= 0: sum of weights, sum w z_a, sum w (z_f - z_a), sum w (F - A) in K (negative: too mild), count
  t2m_frecord/{sign}/{region}/d{k}  (6,): area and count of the points where ERA5 is beyond the record, where the
        forecast is, and where both are (does the forecast itself go beyond the record, and in the right places?)

The record above is the reference's (1990-2023). A model has seen only its training years, so where the reference
folder holds records over other periods (``wxfidelity prepare reference records --periods ...``, e.g. the training
periods of the models) the same statistics are written for each of them, with the period as the leading axis:
  periods                                   (P, 2) first and last year
  t2m_zbins_periods/{sign}/{region}/d{k}    (P, 2, 5, NB)
  t2m_frecord_periods/{sign}/{region}/d{k}  (P, 6)
``wxfidelity.aggregate.record`` pools the start dates and forms the matched comparisons.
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


def _points(ctx: Context) -> dict:
    """Flat grid indices and weights of each region's points (kept on the context). A cell that lies in two regions
    is counted in the first of them (the order of the regions file), so the regions are disjoint strata and their sum
    is the union of the regions with no point counted twice; ``global_land`` is all land."""
    pts = getattr(ctx, "_record_points", None)
    if pts is None:
        taken = np.zeros(W2D.shape, bool); pts = {}
        for reg, mask in ctx.masks.items():
            if reg == "global_land":
                ix = np.flatnonzero(mask)
            else:
                ix = np.flatnonzero(mask & ~taken); taken |= mask
            pts[reg] = (ix, W2D.ravel()[ix])
        try:
            ctx._record_points = pts
        except AttributeError:                                 # a context without attributes to set (tests)
            pass
    return pts


def _stats(a, f, err, w, rec_a, rec_f):
    """The statistics of one region, day and sign for R record definitions: a, f, err, w are the region's points (1-d),
    rec_a and rec_f (R, n) flag where ERA5 and the forecast are beyond each record. Returns (R, 2, 5, NB) and (R, 6),
    equal to ``zbin_stats`` and the area/count line of each record."""
    ok = np.isfinite(a) & np.isfinite(f)
    m = ok & (a >= 0)
    am, fm, ww, em = a[m], f[m], w[m], err[m]
    bins = np.clip(np.digitize(am, ZBINS) - 1, 0, NB - 1)
    cols = (ww, ww * am, ww * (fm - am), ww * em, np.ones_like(ww))
    wo, ra, rf = w[ok], rec_a[:, ok], rec_f[:, ok]
    Z = np.empty((len(rec_a), 2, 5, NB)); F = np.empty((len(rec_a), 6))
    for r in range(len(rec_a)):
        idx = bins + NB * rec_a[r][m]
        Z[r] = np.stack([np.bincount(idx, weights=c, minlength=2 * NB).reshape(2, NB) for c in cols], axis=1)
        both = ra[r] & rf[r]
        F[r] = (wo[ra[r]].sum(), wo[rf[r]].sum(), wo[both].sum(), ra[r].sum(), rf[r].sum(), both.sum())
    return Z, F


def record_stats(fc_t2m, era_t2m, init_dt, leads, ctx: Context) -> dict:
    out = {}
    pts = _points(ctx)
    periods = None
    for i, h in enumerate(leads):
        if h == 0 or h > 240 or h % 24:
            continue
        valid = init_dt + dt.timedelta(hours=int(h))
        mu, sig, tmin, tmax = ctx.t2m_reference(valid)
        other = ctx.t2m_records(valid) if hasattr(ctx, "t2m_records") else None
        lo, hi = [tmin], [tmax]
        if other is not None:
            if periods is not None and not np.array_equal(periods, other[0]):
                raise ValueError("the record files of the reference folder hold different periods; rebuild them with one --periods list")
            periods = other[0]; lo += list(other[1]); hi += list(other[2])
        A, Fc = era_t2m[i].ravel(), fc_t2m[i].ravel()
        za = ((era_t2m[i] - mu) / sig).ravel(); zf = ((fc_t2m[i] - mu) / sig).ravel()
        for sign, name in ((1.0, "warm"), (-1.0, "cold")):
            a, f = sign * za, sign * zf
            err = sign * (Fc - A)
            thr = [x.ravel() for x in (hi if sign > 0 else lo)]
            rec_a = np.stack([A > t if sign > 0 else A < t for t in thr])
            rec_f = np.stack([Fc > t if sign > 0 else Fc < t for t in thr])
            for reg, (ix, w) in pts.items():
                Z, F = _stats(a[ix], f[ix], err[ix], w, rec_a[:, ix], rec_f[:, ix])
                key = f"{name}/{reg}/d{h // 24}"
                out[f"t2m_zbins/{key}"] = Z[0]; out[f"t2m_frecord/{key}"] = F[0]
                if other is not None:
                    out[f"t2m_zbins_periods/{key}"] = Z[1:]; out[f"t2m_frecord_periods/{key}"] = F[1:]
    if periods is not None:
        out["periods"] = np.asarray(periods, dtype=np.int32)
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
