"""Out-of-record temperatures, matched -> aggregate_b/record_tables.json.

Every imperfect forecast falls short where ERA5 exceeds the local 1990-2023 record, because those points are selected
on the observed outcome. This table asks whether a forecast falls short by MORE beyond the record than at points that
are equally anomalous but within it (records of ``hmas.stages.record``). For each forecast, sign (warm, cold) and
daily lead, with the start dates pooled:

  error_record    mean of z_f - z_a over the points beyond the record (standardised; negative: too mild)
  error_matched   the same mean over points within the record, weighted so that they have the z_a distribution of the
                  record points (bins of 0.25 sigma), within each of the 21 land regions ('region', the headline) or
                  over all land ('land'). Bins without points on both sides are left out ('coverage' is the share of
                  the record area that is kept).
  penalty         error_record - error_matched: 0 for a forecast that regresses to the mean and nothing more,
                  negative for one that falls short by more beyond the record
  ratio           error_record / error_matched
  *_K             the same in kelvin (the two sets can differ in sigma, so the standardised values are the test)
  z_a_record, z_a_matched   mean anomaly of the two sets (equal up to the bin width if the matching works)
  forecast_record_ratio     area where the forecast itself is beyond the record / area where ERA5 is
  hit_rate                  share of the ERA5 record area where the forecast is beyond the record as well

90% intervals: delete-one-block jackknife over the start dates. 'classes' gives the mean penalty of the
point-estimate, distributional and all AI forecasts and of the physics-based forecast, and 'ai_minus_nwp' their
difference, on the dates common to all.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import Config
from ..constants import RECORD_STATS as STATS, RECORD_ZBINS as ZBINS
from ..io.results import write_text
from ..stats.resampling import jackknife_ci90

NB = len(ZBINS)

DAYS = list(range(1, 11))
OUT_STATS = ("error_record", "error_matched", "penalty", "ratio", "error_record_K", "error_matched_K", "penalty_K",
             "z_a_record", "z_a_matched", "coverage", "n_record")
MATCHING = {"region": "z_a bin within each of the 21 land regions", "land": "z_a bin over all land"}


def matched(X) -> np.ndarray:
    """The matched comparison (OUT_STATS) from pooled bin statistics X (..., groups, 2, 5, NB): groups are the units
    within which the bins are matched (regions, or one group for all land); the leading axes are kept."""
    X = np.asarray(X, float)
    W_in, W_rec = X[..., 0, 0, :], X[..., 1, 0, :]
    ok = (W_in > 0) & (W_rec > 0)
    w = np.where(ok, W_rec, 0.0); tot = w.sum((-2, -1))
    safe_in = np.where(W_in > 0, W_in, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        def pair(k):                # mean over the record points, and the in-record mean at the same z_a
            return np.where(ok, X[..., 1, k, :], 0.0).sum((-2, -1)) / tot, (w * X[..., 0, k, :] / safe_in).sum((-2, -1)) / tot
        za_r, za_m = pair(1); dz_r, dz_m = pair(2); k_r, k_m = pair(3)
        cover = tot / W_rec.sum((-2, -1))
        return np.stack([dz_r, dz_m, dz_r - dz_m, dz_r / dz_m, k_r, k_m, k_r - k_m, za_r, za_m, cover,
                         np.where(ok, X[..., 1, 4, :], 0.0).sum((-2, -1))], axis=-1)


def _load(path) -> dict:
    with np.load(path) as z:
        return {k.replace("__", "/"): z[k] for k in z.files if k != "meta"}


def record_tables(cfg: Config) -> dict | None:
    C, OUT, reg, block = cfg.layout.events_c_files, cfg.layout.aggregate_b, cfg.registry, cfg.numerics.bootstrap_block
    have = sorted({p.name.split("_")[0] for p in Path(C).glob("*_m000.npz")})
    models = [m for m in reg.forecasts if m in have]
    if not models:
        print("record_tables: no out-of-record records (hmas record), nothing written"); return None
    out = {"days": DAYS, "z_bins": ZBINS.tolist(), "bin_statistics": list(STATS), "statistics": list(OUT_STATS), "matching": MATCHING,
           "tables": {}, "inits": {}}
    zero = np.zeros((2, len(STATS), NB)); pooled = {}
    for m in models:
        inits = sorted(p.name.split("_")[1] for p in Path(C).glob(f"{m}_*_m000.npz"))
        recs = [_load(C / f"{m}_{i}_m000.npz") for i in inits]; n = len(recs)
        out["inits"][m] = inits; t = {}; pooled[m] = {"inits": inits}
        for sign in ("warm", "cold"):
            regs = sorted({k.split("/")[2] for r in recs for k in r if k.startswith(f"t2m_zbins/{sign}/") and "/global_land/" not in k})
            get = lambda r, g, d, kind="t2m_zbins", z=zero: r.get(f"{kind}/{sign}/{g}/d{d}", z)      # a day a shorter forecast does not reach: zeros
            S = np.array([[[get(r, g, d) for g in regs] for d in DAYS] for r in recs])               # (dates, days, regions, 2, 5, NB)
            G = np.array([[[get(r, "global_land", d)] for d in DAYS] for r in recs])                 # (dates, days, 1, 2, 5, NB)
            F = np.array([[get(r, "global_land", d, "t2m_frecord", np.zeros(6)) for d in DAYS] for r in recs])   # (dates, days, 6)
            pooled[m][sign] = S
            ts = {}
            for name, X in (("region", S), ("land", G)):
                stat = lambda ix, X=X: matched(X[ix].sum(0))
                full = stat(np.arange(n)); ci = jackknife_ci90(stat, n, block)
                ts[name] = {q: full[:, k].tolist() for k, q in enumerate(OUT_STATS)} | \
                           {f"{q}_ci": ci[:, :, k].tolist() for k, q in enumerate(OUT_STATS) if q in ("error_record", "error_matched", "penalty", "ratio", "penalty_K")}
            with np.errstate(invalid="ignore", divide="ignore"):
                fr = lambda ix: F[ix].sum(0)[:, 1] / F[ix].sum(0)[:, 0]
                hr = lambda ix: F[ix].sum(0)[:, 2] / F[ix].sum(0)[:, 0]
                ts["forecast_record_ratio"] = fr(np.arange(n)).tolist(); ts["forecast_record_ratio_ci"] = jackknife_ci90(fr, n, block).tolist()
                ts["hit_rate"] = hr(np.arange(n)).tolist(); ts["hit_rate_ci"] = jackknife_ci90(hr, n, block).tolist()
            ts["n_record_points"] = F.sum(0)[:, 3].tolist()
            t[sign] = ts
        out["tables"][m] = t
    # class means on the dates common to every forecast
    common = sorted(set.intersection(*(set(pooled[m]["inits"]) for m in models)))
    classes = {"point": [m for m in reg.point if m in models], "distributional": [m for m in reg.distributional if m in models],
               "ai": [m for m in reg.ai if m in models], "nwp": [m for m in reg.nwp if m in models]}
    out["classes"] = {"members": classes, "n_dates": len(common)}; out["ai_minus_nwp"] = {}
    if common:
        n = len(common); k_pen, k_rec, k_mat = OUT_STATS.index("penalty"), OUT_STATS.index("error_record"), OUT_STATS.index("error_matched")
        for sign in ("warm", "cold"):
            sel = {m: np.array([pooled[m]["inits"].index(i) for i in common]) for m in models}
            per = lambda ix, ms: np.mean([matched(pooled[m][sign][sel[m][ix]].sum(0)) for m in ms], axis=0)      # (days, stats)
            for c, ms in classes.items():
                if not ms:
                    continue
                full = per(np.arange(n), ms); ci = jackknife_ci90(lambda ix, ms=ms: per(ix, ms), n, block)
                out["classes"].setdefault(c, {})[sign] = {q: full[:, k].tolist() for q, k in (("penalty", k_pen), ("error_record", k_rec), ("error_matched", k_mat))} | \
                    {f"{q}_ci": ci[:, :, k].tolist() for q, k in (("penalty", k_pen), ("error_record", k_rec), ("error_matched", k_mat))}
            if classes["ai"] and classes["nwp"]:
                diff = lambda ix: per(ix, classes["ai"])[:, k_pen] - per(ix, classes["nwp"])[:, k_pen]
                out["ai_minus_nwp"][sign] = {"penalty": diff(np.arange(n)).tolist(), "penalty_ci": jackknife_ci90(diff, n, block).tolist()}
    write_text(OUT / "record_tables.json", json.dumps(out, default=float))
    if 5 in DAYS:
        j = DAYS.index(5); q = lambda m, s, k: out["tables"][m][s]["region"][k][j]
        print(f"record_tables.json: {len(models)} forecasts; warm records at day 5, error beyond the record / matched within it (sigma): "
              + ", ".join(f"{m} {q(m, 'warm', 'error_record'):+.2f}/{q(m, 'warm', 'error_matched'):+.2f}" for m in models))
    return out
