"""Ensemble means as forecasts, beside their members and the theory -> aggregate_b/ensemble_mean_tables.json.

For every stochastic model that has means in the registry (``<model>mean<M>``, records of
``wxfidelity.stages.ensmean``), the scores of member m000 and of each mean are read from the tables of the same results
folder, so both are over the same start dates. With M the number of members averaged:

  activity   the mean's spectrum is the members' common signal plus 1/M of their noise:
             R_M(l) = P_hat(l) + (R_1(l) - P_hat(l)) / M, with P_hat the member agreement of ``ensemble_tables`` and R_1
             the member's own ratio ('predicted': R, SFI and l_eff of the mean from the member alone)
  information  the cross-spectrum with ERA5 is linear in the forecast, so FI and SII of the mean equal the member's
  energy     KE_M / KE_a = KE_1 / KE_a - (1 - 1/M) N / KE_a, with N the kinetic energy of the member noise
             ('KE_ratio_own': N from R_1 - P_hat of U500 applied to both wind components); for a calibrated sampler
             1 - (1 - 1/M)(1 - P_bar) KE'/KE_a ('KE_ratio_calibrated', P_bar and KE'/KE_a of ``theory_tests``)
The mean of many members estimates the conditional mean, so its scores should approach those of a point-estimate
forecast trained to the lead: lower activity, a smaller divergence ratio, less kinetic energy, the same information.

Each entry gives, at the summary days: SFI, SII, l_eff, Q, R per degree (0..200) and band values of R, FI and rho^2
(U500, energy-weighted), the kinetic-energy ratio, the divergence, geostrophy and thermal-wind residuals relative to
ERA5, Z500 RMSE, ASI, tau_d, the tail scores of 2 m temperature and 10 m wind, and HMAS with its components at the
HMAS days.
"""
from __future__ import annotations

import json

import numpy as np

from ..config import Config
from ..io.results import read_json, write_text
from ..scores.spectral import first_crossing_res, sfi

BANDS = [(1, 20), (21, 60), (61, 200)]
LMAX = 200                                     # degrees kept of the per-degree curves
PER_DAY = ("SFI_u500", "SII_u500", "l_eff_u500", "KE_ratio_era5", "bal_divergence_rel_era5", "bal_geostrophy_rel_era5", "rmse_z500_global")
EVENT = ("t2m_warm_all_regions_alpha_obs", "t2m_cold_all_regions_alpha_obs", "t2m_warm_all_regions_FI", "t2m_cold_all_regions_FI", "wind99_alpha_obs")
BETA = ("t2m_warm_beta_fc", "t2m_cold_beta_fc", "wind99_beta_fc")
HMAS_KEYS = ("SFI", "SII", "l_eff", "tau_d", "EES", "PCS", "PCS_close", "ASI", "HMAS7")


def predicted_activity(R1, P_hat, size: int):
    """R of the mean of ``size`` exchangeable members: the common signal plus 1/size of the member noise."""
    R1, P_hat = np.asarray(R1, float), np.asarray(P_hat, float)
    return P_hat + (R1 - P_hat) / size


def _band(x, w, lo, hi) -> float:
    return float(np.sum(np.asarray(x)[lo:hi + 1] * w[lo:hi + 1]) / np.sum(w[lo:hi + 1]))


def _scores(key, T, H, Q, E, B, Ea, days, hmas_days, TT=None) -> dict:
    t = T[key]; m = key.split("/")[0]
    out = {q: t[q] for q in PER_DAY if q in t} | {f"{q}_ci": t[f"{q}_ci"] for q in PER_DAY if f"{q}_ci" in t}      # 90% intervals of the tables
    if TT is not None and m in TT.get("measured", {}):
        out["KE_ratio_of_means"] = TT["measured"][m]                       # ratio of date-mean energies, as the predictions
    out["ASI"] = t["ASI"]; out["tau_d_hours"] = t["tau_d_hours"]; out["n_dates"] = t.get("n_dates")
    out["thermal_wind_rel_era5"] = {str(h): t[f"bal_snap_{h}_rel_era5"][2] for h in (72, 120, 360) if f"bal_snap_{h}_rel_era5" in t}
    out["R_u500"] = np.array(t["R_u500"])[:, :LMAX + 1].astype(np.float32).tolist()
    out["bands"] = {f"l{lo}-{hi}": {q: [_band(np.array(t[f"{q}_u500"])[k], Ea[k], lo, hi) for k in range(len(days))] for q in ("R", "FI", "rho2")}
                    for lo, hi in BANDS}
    out["Q"] = Q.get(key, {}).get("u500", {}).get("Q_band")
    e = E["tables"].get(key, {})
    out["events"] = {"days": E["meta"]["days"]} | {q: e[q] for q in EVENT if q in e}
    out["tail_calibration"] = {"days": B.get("days")} | {q: B["tables"][m][q] for q in BETA if m in B.get("tables", {}) and q in B["tables"][m]}
    out["hmas"] = {}
    for d in hmas_days:
        row = next((r for r in H.get(str(d), {}).get("rows", []) if r["model"] == m), None)
        if row:
            out["hmas"][str(d)] = {q: row[q] for q in HMAS_KEYS}
    return out


def ensmean_tables(cfg: Config) -> dict | None:
    A, OUT, reg = cfg.layout.aggregate_a, cfg.layout.aggregate_b, cfg.registry
    if not reg.ensemble_means:                                             # no ensemble mean in the registry: nothing to do
        return None
    Tm = read_json(A / "model_tables.json"); T = Tm["tables"]; days = Tm["meta"]["days"]
    means = {n: p for n, p in reg.ensemble_means.items() if f"{n}/m000" in T}
    if not means:
        print("ensmean_tables: no ensemble mean in the tables (wxfidelity ensemble-mean), nothing written"); return None
    H = read_json(A / "hmas_tables.json"); E = read_json(A / "event_tables.json")
    Q = read_json(A / "activity_rank.json")["Q"] if (A / "activity_rank.json").exists() else {}
    B = read_json(OUT / "beta_tables.json") if (OUT / "beta_tables.json").exists() else {}
    ENS = read_json(A / "ensemble_tables.json")["tables"] if (A / "ensemble_tables.json").exists() else {}
    S = read_json(A / "era5_spectra.json"); Ea = np.array(S["u500"]); w = Ea + np.array(S["v500"])      # (days, 360)
    KEa = np.array(T["era5"]["KE"])
    TT = read_json(OUT / "theory_tests.json")["energy"] if (OUT / "theory_tests.json").exists() else None
    hmas_days = [d for d in reg.hmas_days if str(d) in H]
    args = (T, H, Q, E, B, Ea, days, hmas_days, TT)
    out = {"days": days, "hmas_days": hmas_days, "bands": [f"l{lo}-{hi}" for lo, hi in BANDS], "models": {}}
    for name, (base, size) in means.items():
        if f"{base}/m000" not in T:
            continue
        entry = out["models"].setdefault(base, {"n_dates": len(Tm["meta"]["inits"]), "member": _scores(f"{base}/m000", *args), "means": {}, "predicted": {}})
        entry["means"][str(size)] = _scores(f"{name}/m000", *args)
        pred = {}
        R1 = np.array(T[f"{base}/m000"]["R_u500"])
        if base in ENS and "P_hat_u500" in ENS[base]:
            P = np.array(ENS[base]["P_hat_u500"], float); RM = predicted_activity(R1, P, size)
            pred["SFI_u500"] = sfi(RM * Ea, Ea).tolist(); pred["l_eff_u500"] = first_crossing_res(RM).tolist()
            pred["R_u500"] = RM[:, :LMAX + 1].astype(np.float32).tolist()
            entry["P_hat_u500"] = P[:, :LMAX + 1].astype(np.float32).tolist()
            pred["bands"] = {f"l{lo}-{hi}": {"R": [_band(RM[k], Ea[k], lo, hi) for k in range(len(days))]} for lo, hi in BANDS}
            noise = 0.5 * ((R1 - P) * w).sum(-1)                           # kinetic energy of the member noise (both wind components)
            pred["KE_ratio_own"] = (np.array(T[f"{base}/m000"]["KE_ratio_era5"]) - (1 - 1 / size) * noise / KEa).tolist()
        if TT is not None:
            pred["KE_ratio_calibrated"] = (1 - (1 - 1 / size) * (1 - np.array(TT["P_bar"])) * np.array(TT["anomaly_fraction_KEprime_over_KEa"])).tolist()
        entry["predicted"][str(size)] = pred
    write_text(OUT / "ensemble_mean_tables.json", json.dumps(out, default=float))
    if 5 in days:
        j = days.index(5)
        for base, e in out["models"].items():
            big = str(max(int(s) for s in e["means"]))
            print(f"ensemble_mean_tables.json: {base} day 5, member -> mean of {big}: SFI {e['member']['SFI_u500'][j]:.2f} -> {e['means'][big]['SFI_u500'][j]:.2f}, "
                  f"KE/ERA5 {e['member']['KE_ratio_era5'][j]:.2f} -> {e['means'][big]['KE_ratio_era5'][j]:.2f}, "
                  f"divergence/ERA5 {e['member']['bal_divergence_rel_era5'][j]:.2f} -> {e['means'][big]['bal_divergence_rel_era5'][j]:.2f}")
    return out
