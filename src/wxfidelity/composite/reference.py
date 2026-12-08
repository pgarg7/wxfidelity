"""What HMAS rewards: reference forecasts, alternative definitions and robustness
-> aggregate_b/hmas_reference.json and figures_a/table_hmas_reference_day{d}.csv.

HMAS scores a forecast as a single realisation against ERA5. Three reference forecasts show what that means, with the
component definitions and weights of ``hmas_tables``:
  conditional mean   the optimum of a point-estimate objective at every lead (Theorem 1a): R = FI = P_hat, so
                     SFI = SFI(P_hat), SII = SII(P_hat), l_eff = first degree with P_hat < 0.5; its kinetic energy
                     follows the predicted curve of ``theory_tests``, which fixes its ASI
  ideal sampler      one draw of a calibrated distribution (Corollary 1): R = 1 (SFI = 1, l_eff = 1), FI = P_hat
                     (SII = SII(P_hat)); statistically like the truth, so PCS = 0.5 and ASI = ERA5's own ASI
  ERA5 itself        the truth scored as a forecast: SFI = SII = l_eff = EES = 1, PCS = 0.5 by construction, ASI = its own
                     energy drift; tau_d is undefined for zero error, so HMAS is given for tau_d = 0 and tau_d = 1
The theory does not fix tau_d and EES of the two optima, nor the PCS of the conditional mean (it is more balanced than
ERA5 by an amount the spectra do not give). Those components are set to the median of the cohort, and the range of HMAS
when they run over the cohort's minimum and maximum is reported.

Alternative definitions (ranks and scores of the forecasts under each, and all together):
  no_tau_d         tau_d removed and the other weights renormalised. tau_d is the doubling time of the error between
                   days 1 and 5, so it rises with the day-1 error (correlations in 'tau_d').
  pcs_close        the companion PCS (closeness to ERA5) in place of the headline one.
  energy_envelope  ASI replaced by an energy score that is 1 while the kinetic energy stays between the curve predicted
                   for a conditional mean and ERA5's, and falls by the largest log-departure outside that envelope
                   (over ln 2) at the summary days: it penalises only drift that neither optimum would show.
  all              the three together.
Robustness of two correlations quoted in the paper: SFI-PCS across the forecasts (percentile bootstrap of
``hmas_tables``, Fisher-z interval, leave-one-forecast-out range) and the rank correlation between Z500 RMSE and HMAS
with and without the forecasts whose energy falls towards the regression floor (ASI below 0.5).
Needs the tables of ``theory_tests`` (so a cohort with an ensemble); otherwise nothing is written. A forecast that
is in ``hmas_tables`` but not in ``theory_tests`` (the two were built for different cohorts) is left out and named in
'left_out'; ``wxfidelity tables`` rebuilds both for one cohort.
"""
from __future__ import annotations

import csv
import io
import json

import numpy as np

from ..config import Config
from ..io.results import read_json, write_text
from .hmas import COMPONENTS as COMP, W7, hmas_score

LBAND = slice(1, 201); P_MAX = 0.999
FLOOR_ASI = 0.5          # forecasts whose ASI is below this have kinetic energy that falls towards the regression floor


def hmas(c, w=W7) -> float:
    """HMAS of a component dictionary under the weights w."""
    return float(hmas_score(c, w))


def rank_desc(x):
    """Rank 1 = largest; average ranks for ties."""
    x = np.asarray(x, float); o = np.argsort(-x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        t = x == v
        if t.sum() > 1:
            r[t] = r[t].mean()
    return r


def spearman(a, b) -> float:
    return float(np.corrcoef(rank_desc(a), rank_desc(b))[0, 1])


def energy_envelope_score(measured, predicted) -> float:
    """1 while the kinetic-energy ratio to ERA5 stays between the conditional-mean prediction and 1; lower by the
    largest log-departure outside that envelope, over ln 2."""
    r = np.asarray(measured, float); pred = np.asarray(predicted, float)
    dep = np.where(r < pred, np.log(pred / r), np.where(r > 1.0, np.log(r), 0.0))
    return float(max(0.0, 1 - dep.max() / np.log(2)))


def reference_components(P, Ea, asi_conditional_mean: float, asi_era5: float) -> dict:
    """The components that the theory fixes for the conditional mean, the ideal sampler and ERA5 itself, from the
    predictable fraction P(l) and the reference anomaly spectrum E_a(l) at one lead (None where it fixes nothing)."""
    P = np.clip(np.asarray(P, float), 0.0, P_MAX); Ea = np.asarray(Ea, float)
    fib = float(np.sum(P[LBAND] * Ea[LBAND]) / np.sum(Ea[LBAND]))
    sfi_cm = max(0.0, 1 - 0.5 * float(np.mean(np.abs(np.log10(np.clip(P[LBAND], 1e-6, None))))))
    sii = max(0.0, 1 - abs(1 - fib))
    below = P[1:301] < 0.5; leff_cm = float((below.argmax() if below.any() else 300) / 300)
    return {"conditional_mean": {"SFI": sfi_cm, "SII": sii, "l_eff": leff_cm, "tau_d": None, "EES": None, "PCS": None, "ASI": asi_conditional_mean},
            "ideal_sampler": {"SFI": 1.0, "SII": sii, "l_eff": 1.0, "tau_d": None, "EES": None, "PCS": 0.5, "ASI": asi_era5},
            "era5": {"SFI": 1.0, "SII": 1.0, "l_eff": 1.0, "tau_d": None, "EES": 1.0, "PCS": 0.5, "ASI": asi_era5}}


def hmas_reference(cfg: Config) -> dict | None:
    A, B, OUT = cfg.layout.aggregate_a, cfg.layout.aggregate_b, cfg.layout.figures_a
    if not (B / "theory_tests.json").exists():
        print("hmas_reference: no theory_tests.json (a cohort without an ensemble), nothing written"); return None
    Tm = read_json(A / "model_tables.json"); days = Tm["meta"]["days"]; T = Tm["tables"]
    H = read_json(A / "hmas_tables.json")
    ENS = read_json(A / "ensemble_tables.json")["tables"]
    Ea = np.array(read_json(A / "era5_spectra.json")["u500"])
    TT = read_json(B / "theory_tests.json"); en = TT["energy"]
    Ps = np.stack([np.array(ENS[m]["P_hat_u500"]) for m in TT["p_hat_source"]])
    Pmed = np.clip(np.median(Ps, 0), 0.0, P_MAX)
    hmas_days = [d for d in cfg.registry.hmas_days if str(d) in H]
    out = {"weights": W7, "days": hmas_days, "reference": {}, "variants": {}, "components_constant_across_days": ["tau_d", "EES", "ASI"],
           "weight_constant_across_days": W7["tau_d"] + W7["EES"] + W7["ASI"]}

    # energy score against the admissible envelope [conditional-mean curve, ERA5]
    pred = np.array(en["predicted_exact"])
    env = {m: energy_envelope_score(en["measured"][m], pred) for m in en["measured"]}
    out["energy_envelope_score"] = env
    known = lambda r: np.isfinite(r["HMAS7"]) and r["model"] in env and f"{r['model']}/m000" in T
    stale = sorted({r["model"] for d in hmas_days for r in H[str(d)]["rows"] if np.isfinite(r["HMAS7"]) and not known(r)})
    if stale:                                                            # the tables were built for different cohorts
        out["left_out"] = stale
        print(f"hmas_reference: {', '.join(stale)} left out (in hmas_tables.json but not in theory_tests.json or "
              "model_tables.json); `wxfidelity tables` rebuilds every table for one cohort")

    for day in hmas_days:
        rows = {r["model"]: r for r in H[str(day)]["rows"] if known(r)}; ms = list(rows); k = days.index(day)
        if not ms:
            continue
        fixed = reference_components(Pmed[k], Ea[k], en["ASI_of_predicted_curve"], en["ASI_of_ERA5"])
        med = {c: float(np.median([rows[m][c] for m in ms])) for c in COMP}
        lo = {c: float(min(rows[m][c] for m in ms)) for c in COMP}; hi = {c: float(max(rows[m][c] for m in ms)) for c in COMP}
        fill = lambda name, free: {c: (med[c] if c in free else fixed[name][c]) for c in COMP}
        cm, sm, tr = fill("conditional_mean", ["tau_d", "EES", "PCS"]), fill("ideal_sampler", ["tau_d", "EES"]), dict(fixed["era5"])

        def span(c, free):
            return [hmas(c | {f: lo[f] for f in free}), hmas(c | {f: hi[f] for f in free})]
        ref = {
            "conditional_mean": {"components": cm, "not_fixed_by_theory": ["tau_d", "EES", "PCS"], "HMAS": hmas(cm), "HMAS_range": span(cm, ["tau_d", "EES", "PCS"])},
            "ideal_sampler": {"components": sm, "not_fixed_by_theory": ["tau_d", "EES"], "HMAS": hmas(sm), "HMAS_range": span(sm, ["tau_d", "EES"])},
            "era5": {"components": tr, "not_fixed_by_theory": ["tau_d"], "HMAS_range": [hmas(tr | {"tau_d": 0.0}), hmas(tr | {"tau_d": 1.0})]},
        }
        base = np.array([rows[m]["HMAS7"] for m in ms])
        for name, r in ref.items():
            if "HMAS" in r:
                r[f"rank_among_{len(ms) + 1}"] = int(1 + (base > r["HMAS"]).sum())          # the rank it would take if added to the cohort
        ref["cohort"] = {"median": med, "min": lo, "max": hi, "best": float(base.max()), "worst": float(base.min())}
        out["reference"][str(day)] = ref

        # alternative definitions
        w_no_tau = {c: W7[c] / (1 - W7["tau_d"]) for c in COMP if c != "tau_d"}

        def score(m, drop_tau=False, close=False, envelope=False):
            c = {q: rows[m][q] for q in COMP}
            if close:
                c["PCS"] = rows[m]["PCS_close"]
            if envelope:
                c["ASI"] = env[m]
            return hmas(c, w_no_tau if drop_tau else W7)
        var = {}
        for name, kw in (("headline", {}), ("no_tau_d", {"drop_tau": True}), ("pcs_close", {"close": True}), ("energy_envelope", {"envelope": True}),
                         ("all", {"drop_tau": True, "close": True, "envelope": True})):
            s = np.array([score(m, **kw) for m in ms]); rk = rank_desc(s); order = [ms[i] for i in np.argsort(-s, kind="mergesort")]
            var[name] = {"score": dict(zip(ms, s.tolist())), "rank": dict(zip(ms, rk.tolist())), "order": order,
                         "spearman_with_headline": spearman(base, s), "top5": order[:5], "bottom2": order[-2:],
                         "n_distributional_in_top5": int(sum(rows[m]["family"] == "distributional" for m in order[:5]))}
        out["variants"][str(day)] = var

        buf = io.StringIO(newline=""); w = csv.writer(buf)
        w.writerow(["forecast"] + COMP + ["HMAS", "HMAS_no_tau_d", "HMAS_pcs_close", "HMAS_energy_envelope", "HMAS_all",
                                           "rank", "rank_no_tau_d", "rank_pcs_close", "rank_energy_envelope", "rank_all"])
        for name, r in ref.items():
            if name == "cohort":
                continue
            c = r["components"]
            w.writerow([f"reference: {name}"] + ["" if c[q] is None else round(c[q], 3) for q in COMP]
                       + [round(r["HMAS"], 3) if "HMAS" in r else f"{r['HMAS_range'][0]:.3f}-{r['HMAS_range'][1]:.3f}"] + [""] * 9)
        for m in var["headline"]["order"]:
            w.writerow([m] + [round(rows[m][q], 3) for q in COMP] + [round(var[v_]["score"][m], 3) for v_ in ("headline", "no_tau_d", "pcs_close", "energy_envelope", "all")]
                       + [int(var[v_]["rank"][m]) for v_ in ("headline", "no_tau_d", "pcs_close", "energy_envelope", "all")])
        write_text(OUT / f"table_hmas_reference_day{day}.csv", buf.getvalue())

    # tau_d and short-range accuracy; robustness of two quoted correlations (day 5)
    if "5" in H and 1 in days and 5 in days:
        rows = {r["model"]: r for r in H["5"]["rows"] if known(r)}; ms = list(rows); ai = [m for m in ms if m != "gfs"]
        tau = np.array([rows[m]["tau_d_hours"] for m in ms]); j1, j5 = days.index(1), days.index(5)
        r1 = np.array([T[f"{m}/m000"]["rmse_z500_global"][j1] for m in ms]); r5 = np.array([T[f"{m}/m000"]["rmse_z500_global"][j5] for m in ms])
        sel = np.array([m in ai for m in ms])
        out["tau_d"] = {"hours": dict(zip(ms, tau.tolist())), "rmse_z500_day1": dict(zip(ms, r1.tolist())), "rmse_z500_day5": dict(zip(ms, r5.tolist())),
                        "corr_with_day1_rmse": float(np.corrcoef(tau, r1)[0, 1]), "corr_with_day1_rmse_ai_only": float(np.corrcoef(tau[sel], r1[sel])[0, 1]),
                        "corr_with_day5_rmse": float(np.corrcoef(tau, r5)[0, 1]),
                        "corr_with_EES": float(np.corrcoef(tau, [rows[m]["EES"] for m in ms])[0, 1]),
                        "corr_with_SII": float(np.corrcoef(tau, [rows[m]["SII"] for m in ms])[0, 1]),
                        "two_point_doubling_time_hours": dict(zip(ms, (96 * np.log(2) / np.log(r5 / r1)).tolist()))}
        x = np.array([rows[m]["SFI"] for m in ms]); y = np.array([rows[m]["PCS"] for m in ms]); n = len(ms)
        r = float(np.corrcoef(x, y)[0, 1]); z = np.arctanh(r); se = 1 / np.sqrt(n - 3) if n > 3 else float("nan")
        loo = [float(np.corrcoef(np.delete(x, i), np.delete(y, i))[0, 1]) for i in range(n)]
        out["sfi_pcs_day5"] = {"r": r, "percentile_bootstrap_ci90": H["corr_day5"]["SFI_PCS_ci90_over_models"],
                               "fisher_z_ci90": [float(np.tanh(z - 1.6448536269514722 * se)), float(np.tanh(z + 1.6448536269514722 * se))],
                               "leave_one_out_range": [min(loo), max(loo)], "spearman": spearman(x, y)}
        sp = {}; floor = [m for m in ms if rows[m]["ASI"] < FLOOR_ASI]
        for day in hmas_days:
            rows_d = {r_["model"]: r_ for r_ in H[str(day)]["rows"] if known(r_)}; ms_d = list(rows_d); j = days.index(day)
            rm = np.array([T[f"{m}/m000"]["rmse_z500_global"][j] for m in ms_d]); hm = np.array([rows_d[m]["HMAS7"] for m in ms_d])
            keep = np.array([m not in floor for m in ms_d])
            # rank 1 = lowest RMSE and rank 1 = highest HMAS, as activity_rank
            sp[str(day)] = {"all": spearman(-rm, hm), "without_floor_models": spearman(-rm[keep], hm[keep]) if keep.sum() > 2 else float("nan"),
                            "n": int(len(ms_d)), "n_without": int(keep.sum())}
        out["spearman_rmse_hmas"] = {"excluded": floor, **sp}

    write_text(B / "hmas_reference.json", json.dumps(out, indent=1, default=float))
    for day in hmas_days:
        ref = out["reference"].get(str(day))
        if ref:
            print(f"hmas_reference day {day}: conditional mean {ref['conditional_mean']['HMAS']:.3f}, ideal sampler {ref['ideal_sampler']['HMAS']:.3f}, "
                  f"ERA5 {ref['era5']['HMAS_range'][0]:.3f}-{ref['era5']['HMAS_range'][1]:.3f}, cohort {ref['cohort']['worst']:.3f}-{ref['cohort']['best']:.3f}")
    return out
