"""Spectral Feasibility Score (SFS) and the Pareto front -> aggregate_a/sfs_pareto_day{d}_{var}_{pcs}.json.

PART 1 - pre-training feasibility ceilings, from data alone (no model needs to be trained):
  P(l, tau)  predictable fraction per spherical-harmonic degree, estimated by member agreement of a calibrated ensemble,
             P_hat = <cov(f_i, f_j)>/<E_a>: the MEDIAN over the five 10-member ensembles, with the between-ensemble range
             as uncertainty (the median because a defect shared by all members of one ensemble counts as
             'predictable'), clipped to [0, P_MAX], P_MAX = 0.999.
  Ceilings by objective class (Theorem 1, Corollary 1):
     point-estimate objective   R(l) = P(l),  FI(l) = P(l)     -> SFI_ceiling(point) = SFI(R = P)
     distributional objective   R(l) = 1,     FI(l) = P(l)     -> SFI_ceiling(distributional) = 1
     information ceiling rho^2(l) <= P(l), hence FI(l) <= sqrt(P(l) R(l));
     SII_ceiling = 1 - |1 - sum_l P E_a / sum_l E_a| (the SII of the conditional mean or ideal sampler).
  Predictability information (Gaussian, per degree): I(l) = -1/2 ln(1 - P(l)) nats, summed over degrees 1..200 and
  expressed relative to day 1.
  SFS(objective, tau) = (SFI_ceiling + SII_ceiling + I(tau)/I(1)) / 3.

PART 2 - realised position and the Pareto front over the seven HMAS components (higher = better): a forecast is
Pareto-dominated if another is at least as good on every component and strictly better on one. Reported in 7-D and in
the (SFI, PCS) projection, with the probability of being non-dominated when every component is perturbed within its
90% interval (2000 draws, seed 1; tau_d and PCS by 0.02).
"""
from __future__ import annotations

import json

import numpy as np

from .config import Config
from .io.results import read_json, write_text

LBAND = (1, 200)
P_MAX = 0.999
DAYS_ALL = (3, 5, 10, 15)


def sfi_from_ratio(R):
    r = np.clip(np.asarray(R)[LBAND[0]:LBAND[1] + 1], 1e-6, None)
    return max(0.0, 1.0 - 0.5 * float(np.mean(np.abs(np.log10(r)))))


def sii_from_fi_band(fi_band):
    return max(0.0, 1.0 - abs(1.0 - fi_band))


def ceilings(P, Ea):
    """Theorem-1 ceilings for one lead from P(l) and the reference energy spectrum E_a(l)."""
    sl = slice(LBAND[0], LBAND[1] + 1)
    P = np.clip(np.asarray(P, float), 0.0, P_MAX)
    fi_band = float(np.sum(P[sl] * Ea[sl]) / np.sum(Ea[sl]))
    info = float(np.sum(-0.5 * np.log(1 - P[sl])))
    rho2_band = fi_band                                  # energy-weighted rho^2 ceiling (rho^2 <= P per degree)
    return {"SFI_point": sfi_from_ratio(P), "SFI_distributional": 1.0, "SII": sii_from_fi_band(fi_band),
            "rho2_band_ceiling": rho2_band, "info_nats": info}


def pareto_front(X, names):
    """X: (n_models, n_components), higher is better. Returns the names of the non-dominated models."""
    keep = []
    for i in range(len(X)):
        dom = any(np.all(X[j] >= X[i]) and np.any(X[j] > X[i]) for j in range(len(X)) if j != i)
        if not dom:
            keep.append(names[i])
    return keep


def sfs_pareto(cfg: Config, day: int = 5, var: str = "u500", pcs: str = "monotone") -> dict:
    if pcs not in ("monotone", "close"):
        raise ValueError("pcs must be 'monotone' or 'close'")
    A = cfg.layout.aggregate_a
    core_t = read_json(A / "model_tables.json"); T = core_t["tables"]; days = core_t["meta"]["days"]
    ens = read_json(A / "ensemble_tables.json")["tables"]
    j = days.index(day)
    out_path = A / f"sfs_pareto_day{day}_{var}_{pcs}.json"
    # ---- Part 1: ceilings from member agreement
    era = read_json(A / "era5_spectra.json")
    Ea = np.array(era[var])                 # (days, l): date-mean ERA5 anomaly energy
    Ps = np.stack([np.array(ens[m][f"P_hat_{var}"]) for m in ens])          # (5, days, l)
    res = {"day": day, "var": var, "P_source": sorted(ens)}
    out_c = {}
    for d in days:
        k = days.index(d)
        c_mean = ceilings(np.median(Ps[:, k], 0), Ea[k])
        c_lo = ceilings(Ps[:, k].min(0), Ea[k]); c_hi = ceilings(Ps[:, k].max(0), Ea[k])
        out_c[d] = {"mean": c_mean, "range_over_ensembles": [c_lo, c_hi]}
    i1 = out_c[1]["mean"]["info_nats"]
    for d in days:
        c = out_c[d]["mean"]
        c["info_rel_day1"] = c["info_nats"] / i1
        c["SFS_point"] = (c["SFI_point"] + c["SII"] + c["info_rel_day1"]) / 3
        c["SFS_distributional"] = (c["SFI_distributional"] + c["SII"] + c["info_rel_day1"]) / 3
    res["ceilings"] = out_c
    # ---- Part 2: realised components and the Pareto front over the seven HMAS components
    Hall = read_json(A / "hmas_tables.json")
    if str(day) not in Hall:              # HMAS is tabulated at days 3, 5 and 15; other days get the ceilings only
        write_text(out_path, json.dumps(res, indent=1, default=float))
        return res
    H = {r["model"]: r for r in Hall[str(day)]["rows"]}
    E = read_json(A / "event_tables.json")["tables"]
    comp = ["SFI", "SII", "l_eff", "tau_d", "EES", "PCS", "ASI"]
    pcs_key = "PCS" if pcs == "monotone" else "PCS_close"
    rows, names, X = [], [], []
    ceil = out_c[day]["mean"]
    sl = slice(LBAND[0], LBAND[1] + 1); w = Ea[j][sl] / Ea[j][sl].sum(); Pj = np.clip(np.median(Ps[:, j], 0), 0, P_MAX)
    for m, h in H.items():
        t = T[f"{m}/m000"]
        x = [h[c] if c != "PCS" else h[pcs_key] for c in comp]
        names.append(m); X.append(x)
        fam = t["family"]
        rho2 = np.array(t[f"rho2_{var}"])[j]; Rm = np.array(t[f"R_{var}"])[j]; FIm = np.array(t[f"FI_{var}"])[j]
        rows_extra = {"rho2_band": round(float(np.sum(w * rho2[sl])), 4),
                      "rho2_fraction_of_ceiling": round(float(np.sum(w * rho2[sl]) / np.sum(w * Pj[sl])), 4),
                      "FI_band_bound_sqrtPR": round(float(np.sum(w * np.sqrt(Pj[sl] * Rm[sl]))), 4),
                      "FI_band": round(float(np.sum(w * FIm[sl])), 4)}
        rows.append({"model": m, "family": fam, **rows_extra, **dict(zip(comp, np.round(x, 4))),
                     "SFI_at_optimum": round(ceil["SFI_point"] if fam == "point" else 1.0, 4), "SII_at_optimum": round(ceil["SII"], 4)})
    X = np.array(X, dtype=float)
    iS, iP = comp.index("SFI"), comp.index("PCS")
    every = names
    ok = np.isfinite(X).all(1)                  # forecasts without all seven components at this day are left out
    X, names = X[ok], [m for m, o in zip(every, ok) if o]
    front = pareto_front(X, names)
    front_sfi_pcs = pareto_front(X[:, [iS, iP]], names)
    res["components"] = comp; res["pcs"] = pcs; res["models"] = rows
    res["pareto_front"] = front; res["pareto_front_SFI_PCS"] = front_sfi_pcs
    # robustness: perturb every component by one standard error, recovered from its 90% interval: jackknife intervals
    # (SFI, SII, l_eff) are +/- q SE with q the t quantile stored with the table, bootstrap percentile intervals (EES,
    # ASI) are read as +/- 1.645 SE; components without a stored interval (tau_d, PCS) get 0.02, the size of the
    # balance intervals
    rng = np.random.default_rng(1); nrep = 2000
    halfw = []
    for m in names:
        t = T[f"{m}/m000"]; e = E[f"{m}/m000"]
        hw = lambda ci: float(np.diff(np.array(ci))[0]) / 2
        q = t.get("jackknife_quantile", 1.645)
        # EES is the day-5 tail FI at every HMAS day, so its interval is the day-5 one
        ees = 0.5 * (hw(np.array(e["t2m_warm_all_regions_FI_ci"])[4]) + hw(np.array(e["t2m_cold_all_regions_FI_ci"])[4]))
        hh = [hw(np.array(t[f"SFI_{var}_ci"])[:, j]) / q, hw(np.array(t[f"SII_{var}_ci"])[:, j]) / q,
              hw(np.array(t[f"l_eff_{var}_ci"])[:, j]) / q, 0.02, ees / 1.645, 0.02, hw(t["ASI_ci"]) / 1.645]
        halfw.append(hh)
    halfw = np.array(halfw)
    hits = {m: 0 for m in names}; hits2 = {m: 0 for m in names}
    for _ in range(nrep):
        Xp = X + rng.normal(size=X.shape) * halfw
        for m in pareto_front(Xp, names):
            hits[m] += 1
        for m in pareto_front(Xp[:, [iS, iP]], names):
            hits2[m] += 1
    res["pareto_probability"] = {m: hits[m] / nrep if m in hits else None for m in every}
    res["pareto_probability_SFI_PCS"] = {m: hits2[m] / nrep if m in hits2 else None for m in every}
    write_text(out_path, json.dumps(res, indent=1, default=float))
    return res


def sfs_all(cfg: Config, var: str = "u500") -> list:
    """The eight files of the paper: days 3, 5, 10, 15 with the headline and the companion PCS."""
    return [sfs_pareto(cfg, d, var, p) for d in DAYS_ALL for p in ("monotone", "close")]


# ---------------------------------------------------------------------------------------------- your own ensemble
def predictable_fraction(cov_between, E_a, p_max: float = P_MAX):
    """P_hat(l) = <cov(f_i, f_j)> / <E_a>: the predictable fraction estimated by member agreement of a calibrated
    ensemble (date means of the per-date cross-member covariance and truth energy, as written by the ensemble stage),
    clipped to [0, p_max]."""
    return np.clip(np.asarray(cov_between, float) / np.asarray(E_a, float), 0.0, p_max)


def feasibility(P_hat, Ea, days) -> dict:
    """Pre-training feasibility ceilings from one estimate of P(l, tau): per lead day, SFI_point = SFI(R = P),
    SFI_distributional = 1, SII = 1 - |1 - sum P E_a / sum E_a|, the Gaussian predictability information I(tau)
    relative to day 1, and SFS for both objective classes (equal weights). P_hat and Ea: (n_days, n_degrees)."""
    P_hat, Ea, days = np.asarray(P_hat, float), np.asarray(Ea, float), list(days)
    out = {d: ceilings(P_hat[k], Ea[k]) for k, d in enumerate(days)}
    i1 = out[days[0] if 1 not in days else 1]["info_nats"]
    for c in out.values():
        c["info_rel_day1"] = c["info_nats"] / i1
        c["SFS_point"] = (c["SFI_point"] + c["SII"] + c["info_rel_day1"]) / 3
        c["SFS_distributional"] = (c["SFI_distributional"] + c["SII"] + c["info_rel_day1"]) / 3
    return out


def ensemble_feasibility(cfg: Config, model: str, var: str = "u500", figure: bool = True) -> dict:
    """SFS ceilings from ONE ensemble's own member agreement (ensemble_tables.json), instead of the median over the
    paper's five ensembles -> aggregate_a/sfs_feasibility_{model}_{var}.json (+ a figure in figures_e/)."""
    A = cfg.layout.aggregate_a
    ens = read_json(A / "ensemble_tables.json")
    if model not in ens["tables"]:
        raise KeyError(f"{model!r} has no ensemble tables (run `hmas ensemble` for it; it needs >= 2 members)")
    days = ens["meta"]["days"]
    P = np.clip(np.array(ens["tables"][model][f"P_hat_{var}"], float), 0.0, P_MAX)
    Ea = np.array(read_json(A / "era5_spectra.json")[var])
    res = {"model": model, "var": var, "days": days, "lband": list(LBAND), "p_max": P_MAX,
           "ceilings": {str(d): c for d, c in feasibility(P, Ea, days).items()},
           "P_hat": P.astype(np.float32).tolist()}
    write_text(A / f"sfs_feasibility_{model}_{var}.json", json.dumps(res, indent=1, default=float))
    if figure:
        _feasibility_figure(cfg, res)
    return res


def _feasibility_figure(cfg: Config, res: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    days = res["days"]; C = res["ceilings"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
    for key, lab, ls in (("SFS_point", "SFS, point-estimate objective", "-"), ("SFS_distributional", "SFS, distributional objective", "--")):
        a.plot(days, [C[str(d)][key] for d in days], ls, marker="o", color="#2a78d6" if "point" in key else "#eb6834", label=lab)
    a.plot(days, [C[str(d)]["SII"] for d in days], ":", color="#52514e", label="SII ceiling (any objective)")
    a.set_xticks(days); a.set_xlabel("Lead (days)"); a.set_ylabel("Score"); a.set_ylim(0, 1.02); a.legend(frameon=False, fontsize=7)
    l = np.arange(1, LBAND[1] + 1)
    for k, d in enumerate(days):
        b.plot(l, np.array(res["P_hat"][k])[1:LBAND[1] + 1], label=f"day {d}", color=plt.cm.viridis(k / max(1, len(days) - 1)))
    b.set_xscale("log"); b.set_xlabel("Spherical-harmonic degree ℓ"); b.set_ylabel("Predictable fraction P̂(ℓ)")
    b.set_ylim(0, 1.02); b.legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle(f"Feasibility from the {res['model']} ensemble ({res['var']})", fontsize=9)
    out = cfg.layout.figures; out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"sfs_feasibility_{res['model']}_{res['var']}.png", dpi=200); plt.close(fig)
