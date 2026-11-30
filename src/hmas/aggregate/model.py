"""Model-level tables from the streaming records -> aggregate_a/model_tables.json.

Conventions (manuscript Methods):
  * Prediction objects: deterministic models use m000. Stochastic models use member m000 ("single member") AND the
    member-pooled statistics (spectra and scores averaged over members), reported separately; ensemble means are a
    separate object (``hmas.aggregate.ensemble``). Mixing them is never done silently.
  * Spectral quantities use climatological anomalies on SH degrees 1..200 for SFI and SII and <= 300 for l_eff/l_info
    (first downward crossing), exactly as ``hmas.scores.info_scores``.
  * Spectra are averaged over dates BEFORE forming ratios: R(l) = <Ef>/<Ea>, FI(l) = <C>/<Ea>.
  * Uncertainty: plain date means (RMSE, ACC, ASI) use 90% intervals from a moving-block bootstrap over the start
    dates in time order (block 3), the same resamples for every model (paired). Nonlinear statistics of date means
    (SFI, SII, l_eff, l_info, FI_band, balance ratios) use a delete-one-block jackknife over the same blocks.
"""
from __future__ import annotations

import json

import numpy as np

from ..config import Config
from ..constants import RADIUS
from ..io.results import write_text
from ..scores.spectral import fit_position_sigma, info_scores
from ..stats.resampling import block_bootstrap_indices, ci90, jackknife_ci90, jackknife_quantile, n_blocks
from ._common import day_index, files, inits, load


def model_tables(cfg: Config) -> dict:
    """Build the tables (also returned) and write model_tables.json."""
    lay, reg, num = cfg.layout, cfg.registry, cfg.numerics
    R, OUT = lay.run_a_files, lay.aggregate_a
    DAYS, MODELS, FAMILY = list(reg.days), reg.forecasts, reg.family
    NBOOT, BLOCK = num.bootstrap_resamples, num.bootstrap_block
    boot_ix = lambda n: block_bootstrap_indices(n, NBOOT, BLOCK, num.bootstrap_seed)
    OUT.mkdir(parents=True, exist_ok=True)
    I = inits(R); n = len(I)
    era = {i: load(R / f"era5_{i}_m000.npz") for i in I}
    L = list(era[I[0]]["lead_hours"]); di = day_index(L, DAYS)
    # ---------------------------------------------------------------- per-date arrays
    store = {}
    for m in MODELS:
        per = {"m000": [], "pooled": [], "m000_dates": [], "pooled_dates": []}
        for i in I:
            fs = files(R, m, i)
            if not fs:
                raise SystemExit(f"missing {m} {i}")
            recs = [load(f) for f in fs]
            per["m000"].append(recs[0]); per["m000_dates"].append(i)
            if len(recs) > 1:
                pooled = {}
                for k in recs[0]:
                    if k in ("meta",) or not isinstance(recs[0][k], np.ndarray) or recs[0][k].dtype.kind not in "fi":
                        continue
                    pooled[k] = np.nanmean(np.stack([r[k] for r in recs]), axis=0)
                pooled["n_members"] = np.array(len(recs))
                per["pooled"].append(pooled); per["pooled_dates"].append(i)
        store[m] = per
    # ASI over the window every forecast reaches (all of 6..360 h unless a shorter forecast is in the cohort)
    last = len(L) - 1
    for m in MODELS:
        for r in store[m]["m000"] + store[m]["pooled"]:
            fin = np.flatnonzero(np.isfinite(np.asarray(r["ke500"], float)))
            if len(fin):
                last = min(last, int(fin[-1]))
    # ---------------------------------------------------------------- tables
    tab = {}
    for m in MODELS:
        for obj in ("m000", "pooled"):
            recs = store[m][obj]
            if not recs:
                continue
            dates = store[m][f"{obj}_dates"]
            boot = boot_ix(len(dates))     # bootstrap over this object's own dates, in time order
            key = f"{m}/{obj}"
            t = {"model": m, "family": FAMILY[m], "object": obj, "n_dates": len(recs), "dates": dates,
                 "n_members": int(recs[0].get("n_members", 1)) if obj == "pooled" else 1,
                 "jackknife_quantile": jackknife_quantile(len(recs), BLOCK)}      # multiplier of SE_jack in every jackknife interval below
            # RMSE and ACC by day and region; per-date stacks for the bootstrap
            for v in ["z500", "t850", "t2m", "u500", "msl", "u10m"]:
                for rg in ["global", "nhx", "tropics", "shx"]:
                    k = f"rmse/{v}/{rg}"
                    if k in recs[0]:
                        x = np.stack([r[k][di] for r in recs])
                        t[f"rmse_{v}_{rg}"] = x.mean(0).tolist()
                        t[f"rmse_{v}_{rg}_ci"] = ci90(np.stack([x[b].mean(0) for b in boot])).tolist()
                    k = f"acc/{v}/{rg}"
                    if k in recs[0]:
                        x = np.stack([r[k][di] for r in recs])
                        t[f"acc_{v}_{rg}"] = x.mean(0).tolist()
                        t[f"acc_{v}_{rg}_ci"] = ci90(np.stack([x[b].mean(0) for b in boot])).tolist()
            # Bonavita & Geer per region (debiased, area-weighted), mean over dates (their A13-A17)
            for v in ["z500", "t850", "t2m", "u500"]:
                for rg in ["nhx", "tropics", "shx"]:
                    for q in ["FI", "IE", "NE", "SDAF", "SDAV", "ACC", "STDE"]:
                        k = f"bg/{v}/{rg}/{q}"
                        if k in recs[0]:
                            t[f"bg_{v}_{rg}_{q}"] = np.stack([r[k][di] for r in recs]).mean(0).tolist()
            # spectra: date-mean energies then ratios (expectation form of the theorems)
            for v in ["u500", "z500", "t850", "v500"]:
                if f"spec/{v}/Ef_anom" not in recs[0]:
                    continue
                Ef = np.stack([r[f"spec/{v}/Ef_anom"][di] for r in recs]).astype(float)
                C = np.stack([r[f"spec/{v}/C_anom"][di] for r in recs]).astype(float)
                Ea = np.stack([era[i][f"spec/{v}/Ea_anom"][di] for i in dates]).astype(float)
                s = info_scores(Ef.mean(0), Ea.mean(0), C.mean(0))
                for q in ["SFI", "SII", "l_eff", "l_info", "FI_band"]:
                    t[f"{q}_{v}"] = np.asarray(s[q]).tolist()
                    t[f"{q}_{v}_ci"] = jackknife_ci90(lambda ix, q=q: info_scores(Ef[ix].mean(0), Ea[ix].mean(0), C[ix].mean(0))[q], len(recs), BLOCK).tolist()
                t[f"R_{v}"] = s["R"].astype(np.float32).tolist(); t[f"FI_{v}"] = s["FI"].astype(np.float32).tolist()
                t[f"rho2_{v}"] = (s["rho"] ** 2).astype(np.float32).tolist(); t[f"beta_{v}"] = s["beta"].astype(np.float32).tolist()
                t[f"IE2_{v}"] = s["IE2"].astype(np.float32).tolist(); t[f"NE2_{v}"] = s["NE2"].astype(np.float32).tolist()
                t[f"sigma_pos_km_{v}"] = [fit_position_sigma(s["R"][j]) * RADIUS / 1e3 for j in range(len(DAYS))]
                t[f"sigma_pos_info_km_{v}"] = [fit_position_sigma(np.clip(s["FI"][j], 1e-6, None)) * RADIUS / 1e3 for j in range(len(DAYS))]
                gone = [j for j in range(len(DAYS)) if not (np.isfinite(Ef.mean(0)[j]).all() and np.isfinite(C.mean(0)[j]).all())]
                for j in gone:                              # days a shorter forecast does not reach: not available
                    for q in ["SFI", "SII", "l_eff", "l_info", "FI_band", "sigma_pos_km", "sigma_pos_info_km"]:
                        t[f"{q}_{v}"][j] = float("nan")
                    for q in ["SFI", "SII", "l_eff", "l_info", "FI_band"]:
                        for b in t[f"{q}_{v}_ci"]:
                            b[j] = float("nan")
                    for q in ["R", "FI", "rho2", "beta", "IE2", "NE2"]:
                        t[f"{q}_{v}"][j] = [float("nan")] * len(t[f"{q}_{v}"][j])
            # energy (ASI per date, then mean), KE ratio to ERA5 and to the climatological-mean floor
            ke = np.stack([r["ke500"] for r in recs]); ke_e = np.stack([era[i]["ke500"] for i in dates])
            ke_floor = np.stack([era[i]["ke500_climmean"] for i in dates])
            hours = np.array(L, float)
            T = hours[last] - hours[1]

            def asi(k):
                g = np.polyfit(hours[1:last + 1], np.log(k[1:last + 1]), 1)[0]          # lead 0 excluded
                return max(0.0, 1 - abs(g) * T / np.log(2))
            t["ASI"] = float(np.mean([asi(k) for k in ke])); t["ASI_ci"] = ci90(np.array([np.mean([asi(k) for k in ke[b]]) for b in boot[:500]])).tolist()
            t["KE_ratio_era5"] = (ke[:, di] / ke_e[:, di]).mean(0).tolist()
            t["KE_ratio_init"] = (ke[:, di] / ke[:, [0]]).mean(0).tolist()
            t["KE_floor_fraction"] = ((ke[:, di] - ke_floor[:, di]) / (ke_e[:, di] - ke_floor[:, di])).mean(0).tolist()
            # balance residuals relative to ERA5 at the same valid time: ratio < 1 = more balanced than ERA5
            for b_ in ["geostrophy", "divergence"]:
                x = np.stack([r[f"balance/{b_}"][di] for r in recs]); e = np.stack([era[i][f"balance/{b_}"][di] for i in dates])
                t[f"bal_{b_}"] = x.mean(0).tolist(); t[f"bal_{b_}_rel_era5"] = (x.mean(0) / e.mean(0)).tolist()
                t[f"bal_{b_}_rel_era5_ci"] = jackknife_ci90(lambda ix, x=x, e=e: x[ix].mean(0) / e[ix].mean(0), len(recs), BLOCK).tolist()
            for h in (72, 120, 360):
                k = f"balance_snap/{h}"
                if k in recs[0]:
                    x = np.stack([r[k] for r in recs]); e = np.stack([era[i][k] for i in dates])
                    t[f"bal_snap_{h}"] = x.mean(0).tolist(); t[f"bal_snap_{h}_rel_era5"] = (x.mean(0) / e.mean(0)).tolist()
            # error-doubling time from a fixed early window (true leads 24-120 h), lead 0 excluded
            z = np.stack([r["rmse/z500/global"] for r in recs])
            w = [L.index(h) for h in range(24, 121, 6) if h in L]   # 6-hourly in the paper; daily leads also work
            slopes = [np.polyfit(hours[w], np.log(zz[w]), 1)[0] if np.isfinite(zz[w]).all() else np.nan for zz in z]
            t["tau_d_hours"] = float(np.log(2) / np.mean(slopes))
            tab[key] = t
    # ERA5 reference values
    tab["era5"] = {"model": "era5", "family": "reference",
                   "bal_geostrophy": np.stack([era[i]["balance/geostrophy"][di] for i in I]).mean(0).tolist(),
                   "bal_divergence": np.stack([era[i]["balance/divergence"][di] for i in I]).mean(0).tolist(),
                   "KE": np.stack([era[i]["ke500"][di] for i in I]).mean(0).tolist(),
                   "KE_climmean": np.stack([era[i]["ke500_climmean"][di] for i in I]).mean(0).tolist(),
                   **{f"bal_snap_{h}": np.stack([era[i][f"balance_snap/{h}"] for i in I]).mean(0).tolist() for h in (72, 120, 360)}}
    meta = {"inits": I, "days": DAYS, "nboot": NBOOT, "block": BLOCK, "models": MODELS, "family": FAMILY,
            "jackknife_blocks": n_blocks(n, BLOCK), "jackknife_quantile": jackknife_quantile(n, BLOCK)}
    if last < len(L) - 1:                        # recorded only when a shorter forecast set a common ASI window
        meta["asi_window_h"] = [float(L[1]), float(L[last])]
    out = {"meta": meta, "tables": tab}
    write_text(OUT / "model_tables.json", json.dumps(out))
    print(f"aggregated {len(tab)} tables (each forecast's m000, pooled ensemble members, ERA5) over {n} dates -> {OUT / 'model_tables.json'}")
    return out
