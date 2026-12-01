"""Ensemble tables from the ensemble records -> aggregate_a/ensemble_tables.json.

Per distributional model, over its dates (block-jackknife intervals for ratios):
  * ensemble-mean RMSE for M = 2, 5, 10 members; fair CRPS; spread/error ratio with the (M+1)/M correction;
    rank-histogram flatness (0 = flat)
  * per degree: the predictable fraction P_hat(l) = <cov_ij>/<E_a> (member agreement; ERA5 enters only as the
    normaliser), member information FI(l) = <C_member>/<E_a>, member and ensemble-mean activity and information, and
    the per-degree spread-error ratio <|f_i - a|^2> / <|f_i - f_j|^2>
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import Config
from ..io.results import write_text
from ..stats.resampling import jackknife_ci90


def _load(p):
    with np.load(p) as z:
        return {k.replace("__", "/"): z[k] for k in z.files if k != "meta"}


def ensemble_tables(cfg: Config) -> dict:
    EN, A = cfg.layout.ensemble_groups, cfg.layout.aggregate_a
    STOCH, DAYS, block = cfg.registry.distributional, list(cfg.registry.days), cfg.numerics.bootstrap_block
    out = {}
    for m in STOCH:
        fs = sorted(p for p in Path(EN).glob(f"{m}_*.npz") if not p.name.endswith(".partial.npz"))
        recs = [_load(f) for f in fs]
        if not recs:                                   # a distributional model run with a single member
            continue
        L = list(recs[0]["lead_hours"]); di = [L.index(24 * d) for d in DAYS]
        n = len(recs)
        t = {"model": m, "n_dates": n, "dates": [f.name.split("_")[1][:-4] for f in fs]}
        for v in ("z500", "t850", "t2m", "u500"):
            for reg in ("global", "nhx"):
                for M in (2, 5, 10):
                    k = f"ensmean_rmse/{v}/{reg}/M{M}"
                    if k not in recs[0]:                   # fewer members than M
                        continue
                    t[f"ensmean_rmse_{v}_{reg}_M{M}"] = np.sqrt(np.mean([r[k][di] ** 2 for r in recs], 0)).tolist()
                    k = f"crps/{v}/{reg}/M{M}"
                    t[f"crps_{v}_{reg}_M{M}"] = np.mean([r[k][di] for r in recs], 0).tolist()
                    k = f"spread/{v}/{reg}/M{M}"
                    sp = np.sqrt(np.mean([r[k][di] ** 2 for r in recs], 0))
                    t[f"spread_{v}_{reg}_M{M}"] = sp.tolist()
                    err = np.array(t[f"ensmean_rmse_{v}_{reg}_M{M}"])
                    t[f"spread_error_{v}_{reg}_M{M}"] = (np.sqrt((M + 1) / M) * sp / err).tolist()
            if f"rank_hist/{v}" in recs[0]:
                h = np.sum([r[f"rank_hist/{v}"][di] for r in recs], 0).astype(float)
                h = h / h.sum(-1, keepdims=True)
                t[f"rank_hist_{v}"] = h.tolist()
                t[f"rank_flatness_{v}"] = (np.abs(h - 1 / h.shape[-1]).sum(-1) / (2 * (1 - 1 / h.shape[-1]))).tolist()   # 0 = flat
        for v in ("u500", "z500"):
            Ea = np.stack([r[f"spec_ens/{v}/E_a"][di] for r in recs]).astype(float)
            cov = np.stack([r[f"spec_ens/{v}/cov_between"][di] for r in recs]).astype(float)
            Cm = np.stack([r[f"spec_ens/{v}/C_member"][di] for r in recs]).astype(float)
            Em = np.stack([r[f"spec_ens/{v}/E_member"][di] for r in recs]).astype(float)
            Eme = np.stack([r[f"spec_ens/{v}/E_mean"][di] for r in recs]).astype(float)
            Cme = np.stack([r[f"spec_ens/{v}/C_mean"][di] for r in recs]).astype(float)
            d1 = np.stack([r[f"spec_ens/{v}/dist_member_truth"][di] for r in recs]).astype(float)
            d2 = np.stack([r[f"spec_ens/{v}/dist_pairs"][di] for r in recs]).astype(float)
            t[f"P_hat_{v}"] = (cov.mean(0) / Ea.mean(0)).astype(np.float32).tolist()
            t[f"P_hat_{v}_ci"] = jackknife_ci90(lambda ix: cov[ix].mean(0) / Ea[ix].mean(0), n, block).astype(np.float32).tolist()
            t[f"FI_member_{v}"] = (Cm.mean(0) / Ea.mean(0)).astype(np.float32).tolist()
            t[f"R_member_{v}"] = (Em.mean(0) / Ea.mean(0)).astype(np.float32).tolist()
            t[f"R_ensmean_{v}"] = (Eme.mean(0) / Ea.mean(0)).astype(np.float32).tolist()
            t[f"FI_ensmean_{v}"] = (Cme.mean(0) / Ea.mean(0)).astype(np.float32).tolist()
            t[f"spread_error_deg_{v}"] = (d1.mean(0) / d2.mean(0)).astype(np.float32).tolist()
        out[m] = t
    res = {"meta": {"days": DAYS}, "tables": out}
    write_text(A / "ensemble_tables.json", json.dumps(res))
    print(f"ensemble tables for {len(out)} models -> {A / 'ensemble_tables.json'}")
    return res
