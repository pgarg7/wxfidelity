"""One-forecast report card: ``wxfidelity report MODEL`` -> <results>/reports/MODEL/{report.md, report.json, *.png}.

Reads only the result tables (and, for shared error and cyclone depth, the per-date shared-error records and the
first-pass cyclone rows if present), so it works for any forecast of the results folder: the paper's (e.g. ``wxfidelity
report fcn3`` on the deposited diagnostics), the demo's, or one added with ``wxfidelity evaluate``. Every number is
placed against the rest of the cohort (median, best and rank). Figures need the [figures] extra.
"""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

import numpy as np

from .config import Config
from .io.results import read_json, write_text

COMPONENTS = ["SFI", "SII", "l_eff", "tau_d", "EES", "PCS", "ASI"]
LABEL = {"SFI": "SFI (spectral fidelity)", "SII": "SII (spectral information)", "l_eff": "ℓ_eff (effective resolution)",
         "tau_d": "τ_d (error-doubling time)", "EES": "EES (extreme-event skill)", "PCS": "PCS (physical consistency)",
         "ASI": "ASI (autoregressive stability)"}


def _maybe(path):
    p = Path(path)
    return read_json(p) if p.exists() else None


def _rank(values: dict, key: str, higher_better=True):
    """Competition rank (ties share the better rank) among the values (NaN and None left out), and how many there are."""
    vals = {m: v for m, v in values.items() if v is not None and not np.isnan(v)}
    if key not in vals:
        return None, len(vals)
    x = vals[key]; tol = 1e-9 * max(1.0, abs(x)) if np.isfinite(x) else 0.0    # equal up to rounding = a tie
    better = sum((v > x + tol) if higher_better else (v < x - tol) for v in vals.values())
    return better + 1, len(vals)


def _place(values: dict, key: str, higher_better=True) -> dict:
    vals = {m: float(v) for m, v in values.items() if v is not None and not np.isnan(v)}   # inf kept: "never reached"
    if key not in vals:
        return {"value": None}
    best = max(vals, key=vals.get) if higher_better else min(vals, key=vals.get)
    tied = [m for m in vals if vals[m] == vals[best]]
    shown = best if len(tied) == 1 else ("all " + str(len(vals)) if len(tied) == len(vals) else ", ".join(tied))
    r, n = _rank(vals, key, higher_better)
    return {"value": vals[key], "median": float(np.median(list(vals.values()))), "best": shown, "best_value": vals[best],
            "best_models": tied, "rank": r, "of": n}


def collect(cfg: Config, model: str, day: int = 5) -> dict:
    """Every number of the report card, with the cohort's median, best and rank."""
    A, B, lay = cfg.layout.aggregate_a, cfg.layout.aggregate_b, cfg.layout
    MT = read_json(A / "model_tables.json"); days = MT["meta"]["days"]; T = MT["tables"]; j = days.index(day)
    key = f"{model}/m000"
    if key not in T:
        raise KeyError(f"{model!r} is not in model_tables.json (run its stages and `wxfidelity tables`)")
    fc = [k.split("/")[0] for k in T if k.endswith("/m000")]
    col = lambda f: {m: f(T[f"{m}/m000"]) for m in fc}
    t = T[key]
    fin = [d for d, x in zip(days, t.get("rmse_z500_global", [])) if x is not None and np.isfinite(x)]
    out = {"model": model, "label": cfg.registry.labels.get(model, model), "last_day": max(fin) if fin else None,
           "objective": cfg.registry[model].objective if model in cfg.registry else t.get("family"),
           "day": day, "n_dates": t["n_dates"], "cohort": fc}
    # ---- HMAS
    H = read_json(A / "hmas_tables.json")
    out["hmas"] = {}
    for d in [k for k in H if k.isdigit()]:
        rows = {r["model"]: r for r in H[d]["rows"]}
        if model in rows:
            r = rows[model]
            scored = {m: x["HMAS7"] for m, x in rows.items() if x["rank7"] is not None}
            scored_c = {m: x["HMAS7_PCSclose"] for m, x in rows.items() if x["rank7_PCSclose"] is not None}
            out["hmas"][d] = {"HMAS": r["HMAS7"], "rank": _rank(scored, model)[0] if model in scored else None, "of": len(scored),
                              "HMAS_c": r["HMAS7_PCSclose"],
                              "rank_c": _rank(scored_c, model)[0] if model in scored_c else None, "scheme_min": r["HMAS7_scheme_min"], "scheme_max": r["HMAS7_scheme_max"],
                              "kendall_W": H[d]["kendall_W_HMAS7"]}
    rows = {r["model"]: r for r in H[str(day)]["rows"]} if str(day) in H else {}
    out["components"] = {c: _place({m: rows[m][c] for m in rows}, model) for c in COMPONENTS} if model in rows else {}
    out["strongest"], out["weakest"] = _extremes(out["components"], {c: [rows[m][c] for m in rows] for c in COMPONENTS} if rows else {})
    # ---- skill
    sk = _maybe(A / "skill_daily.json")
    out["skill"] = {}
    if sk:
        di = sk["days"].index(day)
        for v in ("z500", "t850", "t2m"):
            k = f"rmse/{v}/global"
            if k in sk and model in sk[k]:
                out["skill"][f"rmse_{v}"] = _place({m: sk[k][m]["mean"][di] for m in sk[k]}, model, higher_better=False)
                out["skill"][f"rmse_{v}_vs_gfs_pct"] = sk[k][model].get("rel_gfs_pct", [None] * 99)[di]
        from .aggregate.per_date import horizon
        k = "acc/z500/nhx"
        if k in sk:
            out["skill"]["acc06_horizon_z500_days"] = _place({m: horizon(sk[k][m]["mean"], sk["days"]) for m in sk[k]}, model)
    # ---- activity and information
    act = _maybe(A / "activity_rank.json")
    sp = {"SFI": col(lambda x: x["SFI_u500"][j]), "SII": col(lambda x: x["SII_u500"][j]), "l_eff": col(lambda x: x["l_eff_u500"][j] * 300),
          "l_info": col(lambda x: x["l_info_u500"][j] * 300), "FI_band": col(lambda x: x["FI_band_u500"][j]),
          "position_error_km": col(lambda x: x["sigma_pos_km_u500"][j])}
    out["spectral"] = {k: _place(v, model, higher_better=k not in ("position_error_km",)) for k, v in sp.items()}
    if act and key in act["Q"]:
        qd = act["meta"]["days"].index(day)
        out["spectral"]["Q_band"] = {"value": act["Q"][key]["u500"]["Q_band"][qd],
                                     "cohort": {m.split("/")[0]: q["u500"]["Q_band"][qd] for m, q in act["Q"].items()}}
    # ---- balance and energy
    out["balance"] = {"geostrophy_rel_era5": _place(col(lambda x: x["bal_geostrophy_rel_era5"][j]), model, higher_better=False),
                      "divergence_rel_era5": _place(col(lambda x: x["bal_divergence_rel_era5"][j]), model, higher_better=False),
                      "thermal_wind_120h_rel_era5": _place(col(lambda x: x["bal_snap_120_rel_era5"][2]), model, higher_better=False)}
    out["energy"] = {"ASI": _place(col(lambda x: x["ASI"]), model), "asi_window_h": MT["meta"].get("asi_window_h", [6.0, 360.0]),
                     "KE_ratio_era5": t["KE_ratio_era5"][j],
                     "KE_ratio_era5_by_day": dict(zip(map(str, days), t["KE_ratio_era5"])), "tau_d_hours": t["tau_d_hours"]}
    # ---- extremes
    E = _maybe(A / "event_tables.json"); BT = _maybe(B / "beta_tables.json")
    out["extremes"] = {}
    if E and key in E["tables"]:
        e = E["tables"][key]; d5 = E["meta"]["days"].index(min(day, 10)) if min(day, 10) in E["meta"]["days"] else 4
        for s in ("warm", "cold"):
            out["extremes"][f"FI_tail_{s}"] = _place({k.split("/")[0]: v[f"t2m_{s}_all_regions_FI"][d5] for k, v in E["tables"].items() if k.endswith("/m000")}, model)
            out["extremes"][f"alpha_{s}"] = e[f"t2m_{s}_all_regions_alpha_obs"][d5]
        out["extremes"]["wind99_FI"] = e["wind99_FI"][d5]
        if "rain_fss_100_w21" in e:
            out["extremes"]["rain_fss_100mm_21cells_day3"] = e["rain_fss_100_w21"][2]
    if BT and model in BT["tables"]:
        b = BT["tables"][model]; bd = BT["days"].index(min(day, 10))
        for s in ("warm", "cold"):
            out["extremes"][f"beta_tail_{s}"] = _place({m: v[f"t2m_{s}_beta_fc"][bd] for m, v in BT["tables"].items()}, model,
                                                       higher_better=True)
        out["extremes"]["beta_tail_wind"] = b["wind99_beta_fc"][bd]
    # ---- ensemble
    EN = _maybe(A / "ensemble_tables.json")
    if EN and model in EN["tables"]:
        en = EN["tables"][model]; ed = EN["meta"]["days"].index(day)
        Ms = [M for M in (10, 5, 2) if f"spread_error_z500_global_M{M}" in en]
        if Ms:
            M = Ms[0]
            out["ensemble"] = {"members_used": M, "spread_error_z500": en[f"spread_error_z500_global_M{M}"][ed],
                               "crps_z500": en[f"crps_z500_global_M{M}"][ed], "ensmean_rmse_z500": en[f"ensmean_rmse_z500_global_M{M}"][ed],
                               "rank_flatness_t850": en["rank_flatness_t850"][ed] if "rank_flatness_t850" in en else None}
    # ---- shared error with every other forecast (Gram matrices summed over dates)
    out["shared_error"] = _shared_error(lay.consensus_inits, model, day)
    # ---- cyclones
    out["cyclones"] = _cyclones(cfg, model)
    # ---- SFS position
    sf = _maybe(A / f"sfs_pareto_day{day}_u500_monotone.json")
    if sf and "models" in sf:
        r = {x["model"]: x for x in sf["models"]}.get(model)
        if r:
            out["sfs"] = {"pareto_front": model in sf["pareto_front"], "pareto_probability": sf["pareto_probability"].get(model),
                          "rho2_fraction_of_ceiling": r["rho2_fraction_of_ceiling"], "FI_band": r["FI_band"],
                          "FI_band_bound_sqrtPR": r["FI_band_bound_sqrtPR"], "SFI_at_optimum": r["SFI_at_optimum"],
                          "SII_at_optimum": r["SII_at_optimum"], "front": sf["pareto_front"]}
    return out


def _extremes(comps: dict, cohort: dict):
    """The strongest and weakest components: farthest above and below the cohort median (all seven are on the same
    0..1 scale, as combined in HMAS); components on which the whole cohort is equal (e.g. all at a cap) are left out."""
    d = {}
    for c, p in comps.items():
        vals = [v for v in cohort.get(c, []) if v is not None and np.isfinite(v)]
        if p.get("value") is not None and len(vals) >= 2 and np.ptp(vals) > 0:
            d[c] = p["value"] - p["median"]
    if not d:
        return [], []
    best, worst = max(d, key=d.get), min(d, key=d.get)
    return ([best] if d[best] > 0 else []), ([worst] if d[worst] < 0 else [])


def _shared_error(cons_dir: Path, model: str, day: int):
    """Uncentred error correlations r_ij = G_ij / sqrt(G_ii G_jj), Gram matrices averaged over dates (as in the tables)."""
    files = sorted(p for p in Path(cons_dir).glob("consensus_*.npz") if not p.name.endswith(".partial.npz"))
    G, names, n = None, None, 0
    for f in files:
        with np.load(f) as z:
            objs = json.loads(str(z["meta"]))["objects"]
            days = list(z["days"])
            if f"{model}/m000" not in objs or day not in days:
                continue
            g = np.asarray(z["gram__z500__global"][days.index(day)], float)
        ix = {o: k for k, o in enumerate(objs)}
        if names is None:
            names = [o for o in objs if o.endswith("/m000")]; G = np.zeros((len(names), len(names)))
        if not all(o in ix for o in names):
            continue
        sub = [ix[o] for o in names]
        G += g[np.ix_(sub, sub)]; n += 1
    if G is None:
        return {"available": False, "note": "no shared-error records include this forecast (they need every forecast's raw fields)"}
    i = names.index(f"{model}/m000"); d = np.sqrt(np.diag(G))
    r = {o.split("/")[0]: float(G[i, k] / (d[i] * d[k])) for k, o in enumerate(names) if k != i}
    return {"available": True, "variable": "z500", "region": "global", "day": day, "n_dates": n, "error_correlation": r,
            "mean_with_others": float(np.mean(list(r.values())))}


def _cyclones(cfg: Config, model: str):
    out = {}
    pm = cfg.layout.genesis / "scores_headline" / "per_model_summary.csv"
    if pm.exists():
        rows = {r["model"]: r for r in csv.DictReader(open(pm))}
        if model in rows:
            r = rows[model]
            out["genesis"] = {k: float(r[k]) if r[k] not in ("", "nan") else None for k in ("hit_all", "hit_64", "hit_ts", "fa", "pos", "tim")}
            out["genesis"]["era5_hit_all"] = float(rows["era5"]["hit_all"]) if "era5" in rows else None
    dep = []
    for f in glob.glob(f"{cfg.layout.events_a_tc}/{model}_*_m000.json"):
        for r in json.load(open(f)):
            if r["lead"] in (72, 120) and np.isfinite(r.get("era_pmin_hPa", np.nan)) and 1010 - r["era_pmin_hPa"] >= 10 and np.isfinite(r.get("fc_pmin_hPa", np.nan)):
                dep.append((1010 - r["fc_pmin_hPa"]) / (1010 - r["era_pmin_hPa"]))
    if len(dep) >= 3:
        out["depth_retention_72_120h"] = float(np.median(dep))
    return out


# ------------------------------------------------------------------------------------------------ writing
def _fmt(x, nd=3):
    if isinstance(x, float) and np.isinf(x):
        return "beyond day 15" if x > 0 else "–"
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x))


def _clean(x):
    """report.json: plain JSON (NaN and infinity as null)."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _line(name, p, nd=3):
    if not p or p.get("value") is None:
        return f"| {name} | – | | | |"
    return f"| {name} | {_fmt(p['value'], nd)} | {_fmt(p['median'], nd)} | {p['best']} ({_fmt(p['best_value'], nd)}) | {p['rank']} of {p['of']} |"


def markdown(r: dict) -> str:
    d = r["day"]; L = []
    L.append(f"# Report card: {r['label']} (`{r['model']}`, {r['objective']} objective)\n")
    L.append(f"{r['n_dates']} start dates; values at day {d} unless stated; each compared with the cohort of "
             f"{len(r['cohort'])} forecasts ({', '.join(r['cohort'])}); the cohort median includes this forecast; "
             "\"Best\" lists every forecast sharing the best value.\n")
    if r.get("last_day") is not None and r["last_day"] < 15:
        L.append(f"This forecast reaches day {r['last_day']}: scores at later days are not available (–).\n")
    if r["hmas"]:
        L.append("## Holistic Model Assessment Score\n\n| Day | HMAS | Rank | HMAS_c | Rank_c | Range over 5 weightings | Kendall's W |\n|---|---|---|---|---|---|---|")
        for k, h in r["hmas"].items():
            rk = f"{h['rank']} of {h['of']}" if h["rank"] is not None else "– (not reached)"
            rng = "–" if not np.isfinite(h["scheme_min"]) else f"{_fmt(h['scheme_min'])}–{_fmt(h['scheme_max'])}"
            L.append(f"| {k} | {_fmt(h['HMAS'])} | {rk} | {_fmt(h['HMAS_c'])} | {h['rank_c'] if h['rank_c'] is not None else '–'} | "
                     f"{rng} | {_fmt(h['kendall_W'])} |")
        L.append("")
    if r["components"]:
        L.append(f"## The seven components (day {d})\n\n| Component | Value | Cohort median | Best | Rank |\n|---|---|---|---|---|")
        L += [_line(LABEL[c], r["components"][c]) for c in COMPONENTS]
        if r.get("strongest") or r.get("weakest"):
            L.append(f"\nStrongest relative to the cohort: {', '.join(LABEL[c] for c in r['strongest']) or '–'}; weakest: "
                     f"{', '.join(LABEL[c] for c in r['weakest']) or '–'} (farthest above and below the cohort median at day {d}; "
                     "components equal across the whole cohort are left out).")
        L.append("")
    if r["skill"]:
        s = r["skill"]
        L.append(f"## Skill (day {d})\n\n| Score | Value | Cohort median | Best | Rank |\n|---|---|---|---|---|")
        for v, u in (("z500", "m"), ("t850", "K"), ("t2m", "K")):
            if f"rmse_{v}" in s:
                g = s.get(f"rmse_{v}_vs_gfs_pct")
                vs = "" if g is None or r["model"] == "gfs" else f", {abs(g):.1f} % {'lower' if g < 0 else 'higher'} than GFS"
                L.append(_line(f"RMSE {v.upper()} global ({u}{vs})", s[f"rmse_{v}"], 2))
        if "acc06_horizon_z500_days" in s:
            hz = s["acc06_horizon_z500_days"]
            if hz.get("value") is None and r.get("last_day") is not None and r["last_day"] < 15:
                L.append(f"| Lead at which NH Z500 ACC falls to 0.6 (days) | beyond day {r['last_day']} (its last day) | | | |")
            else:
                L.append(_line("Lead at which NH Z500 ACC falls to 0.6 (days)", hz, 2))
        L.append("")
    sp = r["spectral"]
    L.append(f"## Activity and information (U500 anomalies, degrees 1–200, day {d})\n\n| Quantity | Value | Cohort median | Best | Rank |\n|---|---|---|---|---|")
    for k, lab, nd in (("SFI", "SFI", 3), ("SII", "SII", 3), ("FI_band", "Forecast information FI_band", 3), ("l_eff", "Effective resolution (degree)", 0),
                       ("l_info", "Informative resolution (degree)", 0), ("position_error_km", "Position-error scale σ (km, lower is better)", 0)):
        L.append(_line(lab, sp.get(k), nd))
    if "Q_band" in sp:
        L.append(f"\nActivity position Q = {_fmt(sp['Q_band']['value'], 2)} (0 = conditional mean, 1 = ideal sampler).")
    L.append("")
    b, e = r["balance"], r["energy"]
    L.append(f"## Balance and energy (day {d}; ERA5 = 1, lower = more balanced)\n\n| Quantity | Value | Cohort median | Most balanced | Rank |\n|---|---|---|---|---|")
    L += [_line("Geostrophic residual / ERA5", b["geostrophy_rel_era5"]), _line("Divergence ratio / ERA5", b["divergence_rel_era5"]),
          _line("Thermal-wind residual / ERA5 (120 h)", b["thermal_wind_120h_rel_era5"])]
    L.append("\nPCS scores lower residuals higher (ERA5 scores 0.5); the companion HMAS_c scores closeness to ERA5 instead.")
    w = e.get("asi_window_h", [6.0, 360.0])
    if w[1] < 360:
        L.append(f"\nASI is computed over {w[0]:g}-{w[1]:g} h for every forecast, the window they all reach (a shorter "
                 "forecast is in the cohort), so it differs from a 6-360 h ASI.")
    L.append(f"\nASI {_fmt(e['ASI']['value'])} (rank {e['ASI'].get('rank')} of {e['ASI'].get('of')}); kinetic energy / ERA5 at day {d}: "
             f"{_fmt(e['KE_ratio_era5'])}; error-doubling time {_fmt(e['tau_d_hours'], 1)} h.\n")
    if r["extremes"]:
        x = r["extremes"]
        L.append(f"## Extremes (2 m temperature tails, 21 land regions, day {min(d, 10)})\n\n| Quantity | Value | Cohort median | Best | Rank |\n|---|---|---|---|---|")
        for s in ("warm", "cold"):
            if f"FI_tail_{s}" in x:
                L.append(_line(f"Tail information FI_tail, {s}", x[f"FI_tail_{s}"]))
            if f"beta_tail_{s}" in x:
                L.append(_line(f"Tail calibration β_tail, {s} (1 = reliable)", x[f"beta_tail_{s}"]))
        L.append(f"\nα (attenuation) warm {_fmt(x.get('alpha_warm'))}, cold {_fmt(x.get('alpha_cold'))}; 10 m wind tail information "
                 f"{_fmt(x.get('wind99_FI'))}" + (f", calibration {_fmt(x.get('beta_tail_wind'))}" if "beta_tail_wind" in x else "") + ".\n")
    if "ensemble" in r:
        n = r["ensemble"]
        L.append(f"## Ensemble ({n['members_used']} members, day {d})\n\nSpread/error {_fmt(n['spread_error_z500'])} (1 = calibrated); fair CRPS "
                 f"Z500 {_fmt(n['crps_z500'], 2)} m; ensemble-mean RMSE {_fmt(n['ensmean_rmse_z500'], 2)} m; rank-histogram flatness T850 "
                 f"{_fmt(n['rank_flatness_t850'])} (0 = flat).\n")
    se = r["shared_error"]
    L.append("## Shared error (Z500, day %d)\n" % d)
    if se["available"]:
        L.append("| Other forecast | Error correlation |\n|---|---|")
        L += [f"| {m} | {_fmt(v)} |" for m, v in sorted(se["error_correlation"].items(), key=lambda kv: -kv[1])]
        L.append(f"\nMean error correlation with the other forecasts: {_fmt(se['mean_with_others'])}.\n")
    else:
        L.append(se["note"] + ".\n")
    cy = r["cyclones"]
    if cy:
        L.append("## Tropical cyclones\n")
        if "genesis" in cy:
            g = cy["genesis"]
            L.append(f"Genesis hit rate {_fmt(g['hit_all'], 2)} (≥ 64 kt {_fmt(g['hit_64'], 2)}; ERA5 {_fmt(g.get('era5_hit_all'), 2)}); "
                     f"false alarms per forecast {_fmt(g['fa'], 1)}; median position error of hits {_fmt(g['pos'], 0)} km, timing {_fmt(g['tim'], 0)} h.")
        if "depth_retention_72_120h" in cy:
            L.append(f"Depth retention of existing storms at 72–120 h: {_fmt(cy['depth_retention_72_120h'], 2)} of ERA5's.")
        L.append("")
    if "sfs" in r:
        f = r["sfs"]
        L.append(f"## Feasibility and Pareto position (day {d})\n\n"
                 f"{'On' if f['pareto_front'] else 'Not on'} the Pareto front of the seven components (probability {_fmt(f['pareto_probability'], 2)} "
                 f"under perturbation; front: {', '.join(f['front'])}). ρ² reaches {_fmt(f['rho2_fraction_of_ceiling'], 2)} of its ceiling P; "
                 f"FI_band {_fmt(f['FI_band'])} against its bound √(PR) {_fmt(f['FI_band_bound_sqrtPR'])}; the SFI of this objective's optimum is "
                 f"{_fmt(f['SFI_at_optimum'])}.\n")
    L.append("Definitions: docs/METRICS.md. Figures: components.png, spectra.png, skill.png, energy_balance.png, tails.png.")
    return "\n".join(L) + "\n"


def figures(cfg: Config, model: str, out: Path, day: int = 5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    A, reg = cfg.layout.aggregate_a, cfg.registry
    MT = read_json(A / "model_tables.json"); days = MT["meta"]["days"]; T = MT["tables"]; j = days.index(day)
    fc = [k.split("/")[0] for k in T if k.endswith("/m000")]
    sty = lambda m: dict(color=reg[m].color if m in reg else "#444444", marker=reg[m].marker if m in reg else "o")
    grey = "#b9b8b2"
    # 1. components vs cohort
    H = read_json(A / "hmas_tables.json"); rows = {r["model"]: r for r in H[str(day)]["rows"]}
    if model in rows:
        fig, ax = plt.subplots(figsize=(6.5, 3.0), constrained_layout=True)
        for i, c in enumerate(COMPONENTS):
            ax.scatter([rows[m][c] for m in rows if m != model], [i] * (len(rows) - 1), color=grey, s=18, zorder=2)
            ax.scatter([rows[model][c]], [i], s=46, zorder=3, **sty(model))
        ax.set_yticks(range(7)); ax.set_yticklabels([LABEL[c] for c in COMPONENTS], fontsize=7); ax.invert_yaxis()
        ax.set_xlim(-0.03, 1.05); ax.set_xlabel(f"Component value at day {day} (grey: the other forecasts)")
        rk, of = _rank({m: rows[m]["HMAS7"] for m in rows if rows[m]["rank7"] is not None}, model)
        ax.set_title(f"{reg.labels.get(model, model)}: HMAS {rows[model]['HMAS7']:.3f}, rank {rk} of {of}", fontsize=9)
        fig.savefig(out / "components.png", dpi=200); plt.close(fig)
    # 2. activity and information spectra
    l = np.arange(1, 301)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True, sharex=True)
    for ax, q, lab in ((axs[0], "R_u500", "Activity R(ℓ)"), (axs[1], "FI_u500", "Information FI(ℓ)")):
        allv = np.array([np.array(T[f"{m}/m000"][q])[j][1:301] for m in fc])
        ax.fill_between(l, allv.min(0), allv.max(0), color="#ecebe6", label="cohort range")
        ax.plot(l, np.array(T[f"{model}/m000"][q])[j][1:301], lw=1.4, color=sty(model)["color"], label=reg.labels.get(model, model))
        ax.axhline(1.0, color="#141414", lw=0.6, ls=":"); ax.set_xscale("log"); ax.set_xlabel("Degree ℓ"); ax.set_ylabel(lab)
        ax.set_yscale("log" if q == "R_u500" else "linear")
    axs[0].legend(frameon=False, fontsize=7); fig.suptitle(f"U500 anomalies, day {day}", fontsize=9)
    fig.savefig(out / "spectra.png", dpi=200); plt.close(fig)
    # 3. skill vs lead
    sk = _maybe(A / "skill_daily.json")
    if sk:
        dd = sk["days"]
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
        for ax, k, f, lab in ((axs[0], "rmse/z500/global", "rel_gfs_pct", "Z500 RMSE vs GFS (%)"), (axs[1], "acc/z500/nhx", "mean", "Z500 ACC, NH extratropics")):
            for m in sk[k]:
                if m != model and f in sk[k][m]:
                    ax.plot(dd, sk[k][m][f], color=grey, lw=0.8)
            if f in sk[k].get(model, {}):
                ax.plot(dd, sk[k][model][f], color=sty(model)["color"], lw=1.6, marker=sty(model)["marker"], ms=3)
            ax.set_xlabel("Lead (days)"); ax.set_ylabel(lab)
        axs[0].axhline(0, color="#141414", lw=0.6, ls=":")
        axs[1].axhline(0.6, color="#141414", lw=0.6, ls=":")
        fig.savefig(out / "skill.png", dpi=200); plt.close(fig)
    # 4. energy and balance
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
    for m in fc:
        c, lw = (sty(m)["color"], 1.6) if m == model else (grey, 0.8)
        axs[0].plot(days, T[f"{m}/m000"]["KE_ratio_era5"], color=c, lw=lw)
        axs[1].plot(days, T[f"{m}/m000"]["bal_geostrophy_rel_era5"], color=c, lw=lw)
    axs[0].axhline(1, color="#141414", lw=0.6, ls=":"); axs[0].set_ylabel("500 hPa kinetic energy / ERA5")
    axs[1].axhline(1, color="#141414", lw=0.6, ls=":"); axs[1].set_ylabel("Geostrophic residual / ERA5"); axs[1].set_yscale("log")
    for ax in axs:
        ax.set_xlabel("Lead (days)")
    fig.savefig(out / "energy_balance.png", dpi=200); plt.close(fig)
    # 5. tails
    E = _maybe(A / "event_tables.json"); BT = _maybe(cfg.layout.aggregate_b / "beta_tables.json")
    if E and f"{model}/m000" in E["tables"]:
        ed = E["meta"]["days"]
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
        for s, ls in (("warm", "-"), ("cold", "--")):
            for k, v in E["tables"].items():
                if k.endswith("/m000") and k != f"{model}/m000":
                    axs[0].plot(ed, v[f"t2m_{s}_all_regions_alpha_obs"], ls, color=grey, lw=0.6)
            axs[0].plot(ed, E["tables"][f"{model}/m000"][f"t2m_{s}_all_regions_alpha_obs"], ls, color=sty(model)["color"], lw=1.6, label=f"{s} tail")
            if BT and model in BT["tables"]:
                for m, v in BT["tables"].items():
                    if m != model:
                        axs[1].plot(BT["days"], v[f"t2m_{s}_beta_fc"], ls, color=grey, lw=0.6)
                axs[1].plot(BT["days"], BT["tables"][model][f"t2m_{s}_beta_fc"], ls, color=sty(model)["color"], lw=1.6, label=f"{s} tail")
        axs[0].set_ylabel("Tail attenuation α (0 = none)"); axs[1].set_ylabel("Tail calibration β_tail (1 = reliable)")
        axs[1].axhline(1, color="#141414", lw=0.6, ls=":")
        for ax in axs:
            ax.set_xlabel("Lead (days)"); ax.legend(frameon=False, fontsize=7)
        fig.suptitle("2 m temperature tails, 21 land regions (grey: the other forecasts)", fontsize=9)
        fig.savefig(out / "tails.png", dpi=200); plt.close(fig)


def write_report(cfg: Config, model: str, day: int = 5, out: str | Path | None = None, with_figures: bool = True) -> Path:
    out = Path(out) if out else cfg.layout.results / "reports" / model
    out.mkdir(parents=True, exist_ok=True)
    r = collect(cfg, model, day)
    write_text(out / "report.json", json.dumps(_clean(r), indent=1, allow_nan=False))
    write_text(out / "report.md", markdown(r))
    if with_figures:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            print("report figures skipped: they need the [figures] extra (matplotlib)")
        else:
            figures(cfg, model, out, day)
    print(f"report card: {out / 'report.md'}")
    return out / "report.md"
