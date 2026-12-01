"""Two date-mean products of the streaming records (numpy only).

* ``era5_spectra``  -> aggregate_a/era5_spectra.json: ERA5 anomaly spectra E_a(l) averaged over the start dates at the
  summary days, degrees 0..359, for u500, z500, t850, v500 (the same date mean aggregate.model forms before taking
  ratios). Read by the SFS step and by Fig. 3 and Supp. Fig. S7.
* ``skill_curves``  -> aggregate_a/skill_curves_6h.json: per forecast (member m000), the plain date mean at every lead
  (0..360 h, 6-hourly) of the ACC of Z500 and T2M over the northern extratropics and the global RMSE of Z500 and T2M.
"""
from __future__ import annotations

import json

import numpy as np

from ..config import Config
from ..io.results import write_text
from ._common import day_index, inits, load

SPEC_VARS = ["u500", "z500", "t850", "v500"]
SKILL_KEYS = ["acc/z500/nhx", "rmse/z500/global", "rmse/t2m/global", "acc/t2m/nhx"]


def era5_spectra(cfg: Config) -> dict:
    R, OUT = cfg.layout.run_a_files, cfg.layout.aggregate_a
    I = inits(R)
    era = {i: load(R / f"era5_{i}_m000.npz") for i in I}
    di = day_index(era[I[0]]["lead_hours"], cfg.registry.days)
    out = {v: np.stack([era[i][f"spec/{v}/Ea_anom"][di] for i in I]).astype(float).mean(0).tolist() for v in SPEC_VARS}
    write_text(OUT / "era5_spectra.json", json.dumps(out))
    print(f"era5_spectra.json: {len(I)} start dates, days {list(cfg.registry.days)}")
    return out


def skill_curves(cfg: Config) -> dict:
    R, OUT = cfg.layout.run_a_files, cfg.layout.aggregate_a
    I = inits(R)
    out = {}
    for m in cfg.registry.forecasts:
        zs = [load(R / f"{m}_{i}_m000.npz") for i in I]
        d = {k.replace("/", "__"): np.stack([z[k] for z in zs]).astype(float).mean(0).tolist() for k in SKILL_KEYS}
        d["lead_hours"] = zs[0]["lead_hours"].astype(float).tolist()
        out[m] = d
    write_text(OUT / "skill_curves_6h.json", json.dumps(out))
    print(f"skill_curves_6h.json: {len(out)} forecasts x {len(I)} start dates")
    return out
