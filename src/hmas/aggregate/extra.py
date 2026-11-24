"""Further tables read by the figures (from the reduced per-file records only).

  skill_daily.json   daily (1..15 d) RMSE and ACC for 9 variables x 4 regions, member m000, every forecast, with 90%
                     moving-block bootstrap intervals over start dates (block 3); RMSE relative to GFS (%) per day
  case_tables.json   the six temperature extremes: per forecast and lead day 1..10, the binned mean error (forecast -
                     obs, in the extreme direction, sigma units) vs observed exceedance and each bin's area (equatorial-
                     cell equivalents), alpha_obs = 1 - FI_tail and the tail sample size, in the event's own region
  ke_spectra.json    date-mean 500 hPa kinetic-energy spectra 0.5 (E_u + E_v) of every forecast and ERA5 at 1, 5, 10, 15 d
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import Config
from ..io.results import write_text
from ..stats.resampling import block_bootstrap_indices, ci90

VARS = ["z500", "t850", "t2m", "u500", "v500", "q700", "msl", "u10m", "v10m"]
REGS = ["global", "nhx", "tropics", "shx"]
BIN_CENTRES = np.append(np.arange(0.25, 6.0, 0.5), 6.25)
W_EQ = 0.0021816598343367697          # W_ROW.max(): area weight of one equatorial 0.25-degree cell (rows sum to 1)


def _load(p, prefixes=None):
    with np.load(p) as z:
        return {k.replace("__", "/"): z[k] for k in z.files
                if k != "meta" and (prefixes is None or k.startswith(prefixes) or k == "lead_hours")}


def _inits(RA):
    return sorted({p.name.split("_")[1] for p in Path(RA).glob("era5_*.npz")})


def skill_daily(cfg: Config) -> dict:
    RA, A, MODELS, num = cfg.layout.run_a_files, cfg.layout.aggregate_a, cfg.registry.forecasts, cfg.numerics
    inits = _inits(RA)
    out = {"days": list(range(1, 16)), "models": MODELS, "inits": inits}
    boot = block_bootstrap_indices(len(inits), num.bootstrap_resamples, num.bootstrap_block, num.bootstrap_seed)
    cur = {}
    for m in MODELS:
        recs = [_load(RA / f"{m}_{i}_m000.npz", ("rmse__", "acc__")) for i in inits]
        L = list(recs[0]["lead_hours"]); di = [L.index(24 * d) for d in range(1, 16)]
        cur[m] = {}
        for v in VARS:
            for reg in REGS:
                for s in ("rmse", "acc"):
                    k = f"{s}/{v}/{reg}"
                    if k not in recs[0]:
                        continue
                    x = np.stack([r[k][di] for r in recs])
                    cur[m][k] = x
                    out.setdefault(k, {})[m] = {"mean": x.mean(0).tolist(), "ci": ci90(np.stack([x[b].mean(0) for b in boot])).tolist()}
    for v in VARS:
        for reg in REGS:
            k = f"rmse/{v}/{reg}"
            if k in cur["gfs"]:
                g = cur["gfs"][k]
                for m in MODELS:
                    x = cur[m][k]
                    rel = 100 * (x.mean(0) / g.mean(0) - 1)
                    relb = np.stack([100 * (x[b].mean(0) / g[b].mean(0) - 1) for b in boot])
                    out[k][m]["rel_gfs_pct"] = rel.tolist(); out[k][m]["rel_gfs_ci"] = ci90(relb).tolist()
    write_text(A / "skill_daily.json", json.dumps(out))
    print("skill_daily.json written")
    return out


def case_tables(cfg: Config) -> dict:
    EV, A, MODELS = cfg.layout.events_a_files, cfg.layout.aggregate_a, cfg.registry.forecasts
    out = {}
    for init, reg, sign in cfg.registry.temperature_cases:
        c = {"init": init, "region": reg, "sign": sign, "bin_centres": BIN_CENTRES.tolist(), "models": {}}
        for m in MODELS:
            r = _load(EV / f"{m}_{init}_m000.npz", ("t2m_bins__", "t2m_tail2__"))
            cur, alpha, n, nb = [], [], [], []
            for d in range(1, 11):
                b = r[f"t2m_bins/{sign}/{reg}/d{d}"]
                with np.errstate(invalid="ignore", divide="ignore"):
                    cur.append(np.where(b[1] > 0, b[0] / b[1], np.nan).tolist())
                nb.append((b[1] / W_EQ).round(1).tolist())     # area in equatorial 0.25-degree cell equivalents
                s = r[f"t2m_tail2/{sign}/{reg}/d{d}"]
                alpha.append(float(1 - s[5] / s[3]) if s[3] > 0 else np.nan); n.append(int(s[6]))
            c["models"][m] = {"binned_error": cur, "bin_cells_eq": nb, "alpha_obs": alpha, "n_tail": n}
        out[f"{init}_{reg}"] = c
    write_text(A / "case_tables.json", json.dumps(out, default=float))
    print("case_tables.json written")
    return out


def ke_spectra(cfg: Config) -> dict:
    RA, A, MODELS = cfg.layout.run_a_files, cfg.layout.aggregate_a, cfg.registry.forecasts
    inits = _inits(RA)
    days = [1, 5, 10, 15]
    out = {"days": days}
    e = []
    for i in inits:
        z = _load(RA / f"era5_{i}_m000.npz", ("spec__u500__Ea", "spec__v500__Ea"))
        L = list(z["lead_hours"]); di = [L.index(24 * d) for d in days]
        e.append(0.5 * (z["spec/u500/Ea"][di] + z["spec/v500/Ea"][di]))
    out["era5"] = np.mean(e, 0).tolist()
    for m in MODELS:
        f = []
        for i in inits:
            z = _load(RA / f"{m}_{i}_m000.npz", ("spec__u500__Ef", "spec__v500__Ef"))
            L = list(z["lead_hours"]); di = [L.index(24 * d) for d in days]
            f.append(0.5 * (z["spec/u500/Ef"][di] + z["spec/v500/Ef"][di]))
        out[m] = np.mean(f, 0).tolist()
    write_text(A / "ke_spectra.json", json.dumps(out))
    print("ke_spectra.json written")
    return out
