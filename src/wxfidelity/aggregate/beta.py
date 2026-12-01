"""Forecast-selected tail calibration -> aggregate_b/beta_tables.json.

beta_fc = sum_dates <z_f z_a> / sum_dates <z_f^2> on the forecast-selected tail (z_f >= 2, land, 21 regions), pooled
over regions and dates; 90% interval from a delete-one-block jackknife over the start dates. 1 = reliable; a
conditional-mean forecast scores 1 and an ideal sampler P. Same for the 10 m wind tail (forecast >= the ERA5 99th
percentile of the region at that valid time). This is the paper's beta_tail.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import Config
from ..io.results import write_text
from ..stats.resampling import jackknife_ci90

DAYS = list(range(1, 11))


def beta_tables(cfg: Config) -> dict:
    B, OUT = cfg.layout.events_b_files, cfg.layout.aggregate_b
    MODELS, block = cfg.registry.forecasts, cfg.numerics.bootstrap_block
    inits = sorted({p.name.split("_")[1] for p in Path(B).glob("gfs_*.npz")})
    out = {"inits": inits, "days": DAYS, "tables": {}}
    for m in MODELS:
        recs = []
        for i in inits:
            with np.load(B / f"{m}_{i}_m000.npz") as z:
                recs.append({k.replace("__", "/"): z[k] for k in z.files if k != "meta"})
        t = {}
        for sign in ("warm", "cold"):
            regs = sorted({k.split("/")[2] for k in recs[0] if k.startswith(f"t2m_ftail2/{sign}/") and "global_land" not in k})
            # days a shorter forecast does not reach have no record: zeros, so the ratios below are NaN there
            get = lambda r, k, g: r[k] if k in r else np.zeros_like(r[f"t2m_ftail2/{sign}/{g}/d1"])
            S = np.array([[sum(get(r, f"t2m_ftail2/{sign}/{g}/d{d}", g) for g in regs) for d in DAYS] for r in recs])   # (dates, days, 7)
            stat = lambda ix: S[ix].sum(0)[:, 5] / S[ix].sum(0)[:, 4]
            t[f"t2m_{sign}_beta_fc"] = stat(np.arange(len(recs))).tolist()
            t[f"t2m_{sign}_beta_fc_ci"] = jackknife_ci90(stat, len(recs), block).tolist()
            t[f"t2m_{sign}_n_fc"] = S.sum(0)[:, 6].tolist()
        regs = sorted({k.split("/")[1] for k in recs[0] if k.startswith("wind_ftail99/")})
        getw = lambda r, k, g: r[k] if k in r else np.zeros_like(r[f"wind_ftail99/{g}/d1"])
        W = np.array([[sum(getw(r, f"wind_ftail99/{g}/d{d}", g) for g in regs) for d in DAYS] for r in recs])
        stat = lambda ix: W[ix].sum(0)[:, 5] / W[ix].sum(0)[:, 4]
        t["wind99_beta_fc"] = stat(np.arange(len(recs))).tolist(); t["wind99_beta_fc_ci"] = jackknife_ci90(stat, len(recs), block).tolist()
        out["tables"][m] = t
    write_text(OUT / "beta_tables.json", json.dumps(out))
    print(f"beta_tables.json: {len(MODELS)} forecasts x {len(inits)} dates")
    return out
