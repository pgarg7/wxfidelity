"""Tests of the theory that use no fitted parameter -> aggregate_b/theory_tests.json.

Each block compares a measured quantity with the value the theory gives from the predictable fraction P_hat(l, tau)
estimated from ensemble member agreement (``ensemble_tables``; median over the ensembles of the cohort, clipped to
[0, 0.999], with the single-ensemble values as the range). Reads only the tables and the per-file records.

1. energy    Kinetic energy of a point-estimate forecast. The conditional mean loses exactly the unpredictable part of
             the anomaly energy: KE_f = KE_a - (1 - Pbar) KE', with KE' the kinetic energy of the wind anomaly and Pbar
             its energy-weighted predictable fraction. Predicted ratio KE_f / KE_a = 1 - (1 - Pbar) KE'/KE_a ('exact'
             form; no assumption on the mean anomaly), and kappa + (1 - kappa) Pbar with kappa = KE(climatological
             mean)/KE_a ('floor' form, exact when the anomalies have zero mean over the sample). Pbar uses P_hat of
             U500 for both wind components (member agreement is kept for U500 and Z500 only) with the weights
             E_u'(l) + E_v'(l). Compared with the measured ratio of date-mean kinetic energies of every forecast. Also
             the ASI that the predicted curve itself would score, and ERA5's own ASI (the truth scored as a forecast),
             both over the window the cohort's ASI uses (6-360 h, or the common window when a shorter forecast is in
             the cohort; then recorded as 'asi_window_h').
2. members   Corollary 1 for the stochastic models: a member of an ideal sampler is exchangeable with the truth, so its
             information equals the member agreement (FI = P_hat), its activity is 1 and its squared correlation is
             P_hat^2, against P_hat for a conditional mean. Energy-weighted band values of R, FI and rho^2 for every
             forecast, with the two predictions, and where each forecast lies between them.
3. averaging Corollary 1 for the mean of M members: MSE_M = A + S/M with A the error that averaging cannot remove
             (unpredictable plus systematic) and S the member noise. A calibrated sampler has A = S, so the RMSE of an
             M-member mean is sqrt((1 + 1/M)/2) of a member's at every lead. A and S are fitted to the ensemble sizes
             that exist (1, 2, 5, 10 in the paper).
4. p_hat     What member agreement measures. For a calibrated ensemble agreement (P_hat) and skill (FI of a member)
             are equal; their ratio is the calibration of P_hat. By Theorem 1(b) applied to the ensemble's own
             conditional mean, FI^2 <= P_hat P, so FI^2 / P_hat is a lower bound on the true P. For Z500 the
             unpredictable energy implied by P_hat, sum (1 - P_hat) E_a, is compared with the error energy of the best
             combination of the AI forecasts (``shared_error``), which bounds it from above.
5. information  The information term of the SFS, I(tau)/I(1 day), counting each degree once (the paper's convention)
             and counting each of its 2l + 1 orders (the Gaussian mutual information of the field), for three values
             of the clip P_MAX.
A cohort without an ensemble has no member agreement, so nothing is written.
"""
from __future__ import annotations

import json

import numpy as np

from .aggregate._common import files, inits
from .config import Config
from .io.results import read_json, write_text

P_MAX = 0.999
BANDS = [(1, 20), (21, 60), (61, 200)]
LBAND = slice(1, 201)


def _load(path, keys):
    with np.load(path) as z:
        return {k: z[k.replace("/", "__")] for k in keys}


def asi(hours, ke, last=None) -> float:
    """ASI of one kinetic-energy series over leads 1..last (lead 0 excluded; default: to the final lead):
    max(0, 1 - |slope of log KE| T / ln 2), with T the length of that window."""
    last = len(hours) - 1 if last is None else int(last)
    g = np.polyfit(hours[1:last + 1], np.log(ke[1:last + 1]), 1)[0]
    return max(0.0, 1 - abs(g) * (hours[last] - hours[1]) / np.log(2))


def band_mean(x, w, lo, hi) -> float:
    """Mean of x over degrees lo..hi with weights w (the energy-weighted band value when w is E_a)."""
    return float(np.sum(np.asarray(x)[lo:hi + 1] * w[lo:hi + 1]) / np.sum(w[lo:hi + 1]))


def conditional_mean_energy(P_bar, anomaly_fraction):
    """Predicted KE_f / KE_a of a conditional mean: 1 - (1 - P_bar) KE'/KE_a."""
    return 1 - (1 - np.asarray(P_bar, float)) * np.asarray(anomaly_fraction, float)


def calibrated_rmse_ratio(M) -> float:
    """RMSE of the mean of M members of a calibrated sampler relative to one member: sqrt((1 + 1/M) / 2)."""
    return float(np.sqrt((1 + 1 / M) / 2))


def theory_tests(cfg: Config) -> dict | None:
    A, B, R, reg = cfg.layout.aggregate_a, cfg.layout.aggregate_b, cfg.layout.run_a_files, cfg.registry
    if not (A / "ensemble_tables.json").exists():
        print("theory_tests: no ensemble tables (a cohort without an ensemble), nothing written"); return None
    Tm = read_json(A / "model_tables.json"); days = Tm["meta"]["days"]; T = Tm["tables"]
    ENS = read_json(A / "ensemble_tables.json")["tables"]
    DIST = [m for m in reg.distributional if m in ENS]
    if not DIST:
        print("theory_tests: no ensemble in the tables, nothing written"); return None
    POINT = list(reg.point)
    MODELS = [m for m in reg.forecasts if f"{m}/m000" in T]
    ERA = {v: np.array(x) for v, x in read_json(A / "era5_spectra.json").items()}          # (days, 360) date-mean E_a
    I = inits(R)
    era = [_load(R / f"era5_{i}_m000.npz", ["lead_hours", "ke500", "ke500_climmean"]) for i in I]
    hours = era[0]["lead_hours"].astype(float); di = [list(hours).index(24.0 * d) for d in days]
    Ps = {v: np.stack([np.array(ENS[m][f"P_hat_{v}"]) for m in DIST]) for v in ("u500", "z500")}     # (ensembles, days, 360)
    Pmed = {v: np.clip(np.median(Ps[v], 0), 0.0, P_MAX) for v in Ps}
    out = {"days": days, "n_dates": len(I), "p_hat_source": DIST, "p_max": P_MAX}

    # ------------------------------------------------------------------ 1. kinetic energy of a point-estimate forecast
    ke_e = np.stack([e["ke500"] for e in era]); ke_c = np.stack([e["ke500_climmean"] for e in era])
    KEa, KEc = ke_e.mean(0), ke_c.mean(0)                                # date-mean ERA5 and climatological-mean KE, all leads
    w = ERA["u500"] + ERA["v500"]                                        # anomaly energy of both wind components per degree
    KEp = 0.5 * w.sum(-1)                                                # kinetic energy of the wind anomaly (days,)
    pbar = lambda P: (np.clip(P, 0.0, P_MAX) * w).sum(-1) / w.sum(-1)
    Pb = pbar(np.median(Ps["u500"], 0)); Pb_each = np.stack([pbar(Ps["u500"][k]) for k in range(len(DIST))])
    frac = KEp / KEa[di]; kappa = KEc[di] / KEa[di]
    exact = lambda P: 1 - (1 - P) * frac
    floor = lambda P: kappa + (1 - kappa) * P
    ratio = {}
    for m in MODELS:
        ke = np.stack([_load(R / f"{m}_{i}_m000.npz", ["ke500"])["ke500"] for i in I])
        ratio[m] = ke.mean(0)[di] / KEa[di]
    pred = exact(Pb)
    # the ASI that the predicted curve would score: P_bar and KE'/KE_a interpolated linearly in lead (P_bar = 1 at lead 0),
    # applied to each date's own ERA5 energy so that the truth's variability enters as it does for a forecast
    Pb_h = np.interp(hours, [0.0] + [24.0 * d for d in days], [1.0] + list(Pb))
    frac_h = np.interp(hours, [24.0 * d for d in days], frac)
    win = Tm["meta"].get("asi_window_h")                                 # present only when a shorter forecast set a common window
    last = int(np.argmin(np.abs(hours - win[1]))) if win else None
    asi_cm = float(np.mean([asi(hours, (1 - (1 - Pb_h) * frac_h) * k, last) for k in ke_e]))
    asi_era = [asi(hours, k, last) for k in ke_e]
    out["energy"] = {
        "kappa": kappa.tolist(), "anomaly_fraction_KEprime_over_KEa": frac.tolist(),
        "cross_term_over_KEa": (1 - kappa - frac).tolist(),                # KE_a - KE(clim) - KE' : zero if the anomalies have zero mean
        "P_bar": Pb.tolist(), "P_bar_each_ensemble": Pb_each.tolist(),
        "predicted_exact": pred.tolist(), "predicted_exact_range": [exact(Pb_each).min(0).tolist(), exact(Pb_each).max(0).tolist()],
        "predicted_floor_form": floor(Pb).tolist(),
        "measured": {m: ratio[m].tolist() for m in MODELS},
        "measured_minus_predicted": {m: (ratio[m] - pred).tolist() for m in MODELS},
        "rms_departure": {m: float(np.sqrt(np.nanmean((ratio[m] - pred) ** 2))) for m in MODELS},      # over the days a forecast reaches
        "ASI_of_predicted_curve": asi_cm, "ASI_of_ERA5": float(np.mean(asi_era)), "ASI_of_ERA5_range": [float(min(asi_era)), float(max(asi_era))],
    }
    if win:
        out["energy"]["asi_window_h"] = win

    # ------------------------------------------------------------------ 2. members are exchangeable with the truth
    Ea = ERA["u500"]; mem = {}
    for k, d in enumerate(days):
        for lo, hi in BANDS:
            key = f"day{d}/l{lo}-{hi}"; wE = Ea[k]
            p1 = band_mean(Pmed["u500"][k], wE, lo, hi); p2 = band_mean(Pmed["u500"][k] ** 2, wE, lo, hi)
            rows = {}
            for m in MODELS:
                t = T[f"{m}/m000"]
                r2 = band_mean(np.array(t["rho2_u500"])[k], wE, lo, hi)
                rows[m] = {"R": band_mean(np.array(t["R_u500"])[k], wE, lo, hi), "FI": band_mean(np.array(t["FI_u500"])[k], wE, lo, hi),
                           "rho2": r2, "position": (r2 - p2) / (p1 - p2)}       # 0 = ideal sampler, 1 = conditional mean
            cls = lambda ms, q: float(np.mean([rows[m][q] for m in ms])) if ms else float("nan")
            mem[key] = {"P_hat": p1, "P_hat_squared": p2, "share_of_anomaly_energy": float(wE[lo:hi + 1].sum() / wE[LBAND].sum()),
                        "forecasts": rows,
                        "class_mean": {c: {q: cls([m for m in ms if m in rows], q) for q in ("R", "FI", "rho2", "position")}
                                       for c, ms in (("point", POINT), ("distributional", list(reg.distributional)))}}
    out["members"] = mem

    # ------------------------------------------------------------------ 3. averaging M members
    avg = {}
    for v in ("z500", "t850", "t2m", "u500"):
        avg[v] = {}
        for m in DIST:
            mse1 = []
            for i in ENS[m]["dates"]:
                mse1.append(np.mean([_load(f, [f"rmse/{v}/global"])[f"rmse/{v}/global"][di] ** 2 for f in files(R, m, i)], axis=0))
            mse = {1: np.mean(mse1, axis=0)} | {M: np.array(ENS[m][f"ensmean_rmse_{v}_global_M{M}"]) ** 2
                                                for M in (2, 5, 10) if f"ensmean_rmse_{v}_global_M{M}" in ENS[m]}
            if len(mse) < 2:
                continue
            Ms = np.array(sorted(mse), float); X = np.column_stack([np.ones(len(Ms)), 1 / Ms]); Y = np.stack([mse[int(M)] for M in Ms])
            (a_, s_), *_ = np.linalg.lstsq(X, Y, rcond=None)
            row = {"floor_A": a_.tolist(), "member_noise_S": s_.tolist(), "A_over_S": (a_ / s_).tolist()}
            for M in (10, 5, 2):
                if M in mse:
                    row[f"rmse_ratio_M{M}"] = np.sqrt(mse[M] / mse[1]).tolist()
            row["fit_residual_max"] = float(np.abs(X @ np.stack([a_, s_]) - Y).max() / Y.max())
            avg[v][m] = row
    avg["calibrated_rmse_ratio"] = {str(M): calibrated_rmse_ratio(M) for M in (2, 5, 10)}
    out["averaging"] = avg

    # ------------------------------------------------------------------ 4. what member agreement measures
    cal = {}
    for v in ("u500", "z500"):
        wE = ERA[v]; cal[v] = {}
        for k, d in enumerate(days):
            for lo, hi in BANDS + [(1, 200)]:
                row = {}
                for q, m in enumerate(DIST):
                    ph = band_mean(Ps[v][q, k], wE[k], lo, hi); fi = band_mean(np.array(ENS[m][f"FI_member_{v}"])[k], wE[k], lo, hi)
                    row[m] = {"P_hat": ph, "FI_member": fi, "skill_over_agreement": fi / ph, "lower_bound_on_P": fi ** 2 / ph,
                              "error_over_spread": float(np.mean(np.array(ENS[m][f"spread_error_deg_{v}"])[k][lo:hi + 1]))}
                row["median"] = {q_: float(np.median([row[m][q_] for m in DIST])) for q_ in ("P_hat", "FI_member", "skill_over_agreement", "lower_bound_on_P", "error_over_spread")}
                cal[v][f"day{d}/l{lo}-{hi}"] = row
    # Z500: unpredictable energy implied by member agreement and by member skill, against the best-combination upper bound
    Ez = ERA["z500"]
    u_agree = np.stack([((1 - Ps["z500"][q]) * Ez).sum(-1) for q in range(len(DIST))])
    u_skill = np.stack([((1 - np.array(ENS[m]["FI_member_z500"])) * Ez).sum(-1) for m in DIST])
    zc = {"anomaly_energy": Ez.sum(-1).tolist(), "U_from_agreement_median": np.median(u_agree, 0).tolist(),
          "U_from_agreement_range": [u_agree.min(0).tolist(), u_agree.max(0).tolist()], "U_from_skill_median": np.median(u_skill, 0).tolist()}
    se = B / "shared_error.json"
    if se.exists():
        S = read_json(se); sd = S["days"]; b = S["z500/global"]["combo_bound"]
        if all(d in sd for d in days):
            ub = np.array([b["cross_validated"][sd.index(d)] for d in days])
            zc["U_upper_bound_best_combination"] = ub.tolist()
            zc["P_lower_bound_from_combination"] = (1 - ub / Ez.sum(-1)).tolist()
            zc["P_from_agreement_median"] = (1 - np.median(u_agree, 0) / Ez.sum(-1)).tolist()
            zc["P_from_agreement_range"] = [(1 - u_agree.max(0) / Ez.sum(-1)).tolist(), (1 - u_agree.min(0) / Ez.sum(-1)).tolist()]
            for name, key in (("best_combination", "cross_validated"), ("ensemble_means", "ensemble_means_equal_weight")):
                if key + "_ci" in b:                               # the bound with its 90% interval, and the tighter bound without member noise
                    u = np.array([b[key][sd.index(d)] for d in days]); ci = np.array(b[key + "_ci"])[:, [sd.index(d) for d in days]]
                    zc[f"U_upper_bound_{name}"] = u.tolist(); zc[f"U_upper_bound_{name}_ci"] = ci.tolist()
                    zc[f"P_lower_bound_from_{name}"] = (1 - u / Ez.sum(-1)).tolist(); zc[f"P_lower_bound_from_{name}_ci"] = (1 - ci[::-1] / Ez.sum(-1)).tolist()
    cal["z500_unpredictable_energy"] = zc
    out["p_hat"] = cal

    # ------------------------------------------------------------------ 5. conventions of the information term
    l = np.arange(Ps["u500"].shape[-1])[LBAND]; info = {}
    for pmax in (0.99, 0.999, 0.9999):
        P = np.clip(np.median(Ps["u500"], 0), 0.0, pmax)[:, LBAND]
        one = (-0.5 * np.log(1 - P)).sum(-1); allm = (-0.5 * (2 * l + 1) * np.log(1 - P)).sum(-1)
        info[str(pmax)] = {"once_per_degree": (one / one[0]).tolist(), "every_order": (allm / allm[0]).tolist(),
                           "degrees_at_the_clip_day1": int((np.median(Ps["u500"], 0)[0, LBAND] >= pmax).sum())}
    out["information"] = info

    write_text(B / "theory_tests.json", json.dumps(out, default=float))
    e = out["energy"]
    print(f"theory_tests.json: predicted KE/ERA5 of a conditional mean at days {days}: " + " ".join(f"{v:.3f}" for v in e["predicted_exact"])
          + f"; ASI of that curve {e['ASI_of_predicted_curve']:.3f}, of ERA5 {e['ASI_of_ERA5']:.3f}")
    return out
