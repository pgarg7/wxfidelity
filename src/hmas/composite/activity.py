"""Activity position Q and the RMSE-rank vs HMAS-rank correlation -> aggregate_a/activity_rank.json.

  * Activity position (manuscript Methods): Q = (R - FI) / (1 - FI), 0 for the conditional mean and 1 for an ideal
    sampler. For each forecast (member m000, all start dates), from the date-mean spectra exactly as the model tables:
    per SH degree l = 1..200 from R(l) = <E_f>/<E_a> and FI(l) = <C>/<E_a>, and as a band value
    Q_band = (R_band - FI_band) / (1 - FI_band) with R_band = sum <E_f> / sum <E_a> and FI_band = sum <C> / sum <E_a>
    over l = 1..200. Q is undefined where FI = 1 and noisy where FI is close to 1, so the band value is the one to quote.
  * Spearman rank correlation across the forecasts (member m000) between the global Z500 RMSE rank (1 = lowest RMSE)
    and the HMAS rank (1 = highest HMAS-7), at the HMAS days. Day 5 is the main-text value (-0.60). Ties: average ranks.
"""
from __future__ import annotations

import json

import numpy as np

from ..aggregate._common import day_index, inits, load
from ..config import Config
from ..io.results import read_json, write_text
from ..scores.spectral import activity_position, band_sum, info_scores
from ..stats.ranking import rank, spearman

LBAND = 200
VARS = ["u500", "z500", "t850", "v500"]
RMSE_KEY = "rmse_z500_global"


def activity_rank(cfg: Config) -> dict:
    A, R, reg = cfg.layout.aggregate_a, cfg.layout.run_a_files, cfg.registry
    T = read_json(A / "model_tables.json"); days = T["meta"]["days"]; tables = T["tables"]
    H = read_json(A / "hmas_tables.json")
    out = {"meta": {"days": days, "lband": LBAND, "rmse": RMSE_KEY, "spearman_days": list(reg.hmas_days)}, "Q": {}, "spearman": {}}
    I = inits(R)
    era = {i: load(R / f"era5_{i}_m000.npz") for i in I}
    di = day_index(era[I[0]]["lead_hours"], days)
    for m in reg.forecasts:
        recs = [load(R / f"{m}_{i}_m000.npz") for i in I]
        q = {}
        for v in VARS:
            if f"spec/{v}/Ef_anom" not in recs[0]:
                continue
            Ef = np.stack([r[f"spec/{v}/Ef_anom"][di] for r in recs]).astype(float).mean(0)
            C = np.stack([r[f"spec/{v}/C_anom"][di] for r in recs]).astype(float).mean(0)
            Ea = np.stack([era[i][f"spec/{v}/Ea_anom"][di] for i in I]).astype(float).mean(0)
            s = info_scores(Ef, Ea, C)
            R_band = band_sum(Ef) / band_sum(Ea)
            q[v] = {"Q_band": activity_position(R_band, s["FI_band"]).tolist(), "R_band": R_band.tolist(),
                    "FI_band": np.asarray(s["FI_band"]).tolist(),
                    "Q": activity_position(s["R"][:, 1:LBAND + 1], s["FI"][:, 1:LBAND + 1]).tolist()}
        out["Q"][f"{m}/m000"] = q
    for day in reg.hmas_days:
        rows = {r["model"]: r for r in H[str(day)]["rows"]}
        j = days.index(day)
        models = [m for m in rows if np.isfinite(rows[m]["HMAS7"]) and np.isfinite(tables[f"{m}/m000"][RMSE_KEY][j])]
        rmse = np.array([tables[f"{m}/m000"][RMSE_KEY][j] for m in models])
        hm = np.array([rows[m]["HMAS7"] for m in models])
        r_rmse, r_hmas = rank(rmse), rank(-hm)
        out["spearman"][str(day)] = {"rho": spearman(r_rmse, r_hmas), "n": len(models),
                                     "rmse_rank": dict(zip(models, r_rmse.tolist())), "hmas_rank": dict(zip(models, r_hmas.tolist()))}
        print(f"day {day:2d}: Spearman(Z500 RMSE rank, HMAS rank) = {out['spearman'][str(day)]['rho']:+.3f} over {len(models)} forecasts")
    write_text(A / "activity_rank.json", json.dumps(out, default=float))
    return out
