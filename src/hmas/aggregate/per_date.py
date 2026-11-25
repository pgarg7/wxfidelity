"""Per-start-date values behind every summary statistic drawn with an error bar -> aggregate_a/per_date_tables.json.

Each value uses the definition of its summary statistic applied to ONE start date:
  SFI, SII (U500 anomalies, degrees 1-200): info_scores on that date's spectra;
  balance ratios: that date's residual / ERA5's residual at the same valid time;
  ASI: that date's energy-drift index (the summary is the mean of these);
  ACC horizon: lead at which that date's NH-extratropical anomaly correlation first falls to 0.6 (inf if it never does).
The summaries in model_tables.json / skill_daily.json are statistics of date-mean spectra or curves (expectation form),
so for nonlinear statistics the per-date values need not centre on them; ``check`` reports the offsets.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from ..config import Config
from ..io.results import read_json, write_text
from ..scores.spectral import info_scores
from ._common import inits, load
from .consensus import _load as _load_consensus, _present


def horizon(curve, days, thr=0.6):
    """Lead (days) at which a curve first falls to thr, by linear interpolation; inf if it never does."""
    c = np.asarray(curve, float)
    fin = np.isfinite(c)
    if not fin.all():                            # a shorter forecast: judged on the leads it has
        c, days = c[fin], list(np.asarray(days)[fin])
        if not len(c):
            return float("nan")
        if (c >= thr).all():
            return float("nan")                  # still above the threshold where it ends: horizon unknown
    if c[0] < thr:
        return float(days[0])
    below = np.where(c < thr)[0]
    if not len(below):
        return float("inf")
    i = below[0]
    return float(days[i - 1] + (c[i - 1] - thr) * (days[i] - days[i - 1]) / (c[i - 1] - c[i]))


def per_date_tables(cfg: Config) -> dict:
    R, OUT, MODELS, DAYS = cfg.layout.run_a_files, cfg.layout.aggregate_a / "per_date_tables.json", cfg.registry.forecasts, list(cfg.registry.days)
    I = inits(R)
    era = {i: load(R / f"era5_{i}_m000.npz") for i in I}
    L = list(era[I[0]]["lead_hours"]); di = [L.index(24 * d) for d in DAYS]; dd = list(range(1, 16)); ddi = [L.index(24 * d) for d in dd]
    hours = np.array(L, float); T = hours[-1] - hours[1]
    out = {"inits": I, "days": DAYS, "models": MODELS, "tables": {}}
    for m in MODELS:
        t = {k: [] for k in ("SFI_u500", "SII_u500", "geo", "div", "tw120", "div120", "ASI", "acc06_z500", "acc06_t850", "acc06_t2m")}
        for i in I:
            r = load(R / f"{m}_{i}_m000.npz"); e = era[i]
            s = info_scores(r["spec/u500/Ef_anom"][di].astype(float), e["spec/u500/Ea_anom"][di].astype(float), r["spec/u500/C_anom"][di].astype(float))
            t["SFI_u500"].append(np.asarray(s["SFI"], float).tolist()); t["SII_u500"].append(np.asarray(s["SII"], float).tolist())
            t["geo"].append((r["balance/geostrophy"][di] / e["balance/geostrophy"][di]).tolist())
            t["div"].append((r["balance/divergence"][di] / e["balance/divergence"][di]).tolist())
            t["div120"].append(float(r["balance_snap/120"][1] / e["balance_snap/120"][1]))
            t["tw120"].append(float(r["balance_snap/120"][2] / e["balance_snap/120"][2]))
            k = r["ke500"]; g = np.polyfit(hours[1:], np.log(k[1:]), 1)[0]; t["ASI"].append(max(0.0, 1 - abs(g) * T / np.log(2)))
            for v in ("z500", "t850", "t2m"):
                t[f"acc06_{v}"].append(horizon(r[f"acc/{v}/nhx"][ddi], dd))
        out["tables"][m] = t
    out["consensus"] = consensus_per_date(cfg)
    write_text(OUT, json.dumps(out, default=float))
    print("per_date_tables.json written")
    return out


def consensus_per_date(cfg: Config) -> dict:
    """Mean pairwise error correlation of each pair class for ONE start date (that date's Gram matrix), all 15 days.
    The summary (consensus tables) forms the correlation from Gram matrices summed over dates."""
    POINT, DIST = cfg.registry.point, cfg.registry.distributional
    files = sorted(p for p in Path(cfg.layout.consensus_inits).glob("consensus_*.npz") if not p.name.endswith(".partial.npz"))
    recs = [_load_consensus(f) for f in files]
    POINT, DIST = _present(POINT, recs), _present(DIST, recs)
    AI = POINT + DIST
    order = [f"{m}/m000" for m in AI] + ["gfs/m000"] + [f"{m}/m001" for m in DIST]; k = {n: i for i, n in enumerate(order)}
    ai = [k[f"{m}/m000"] for m in AI]; pt = [k[f"{m}/m000"] for m in POINT]; ds = [k[f"{m}/m000"] for m in DIST]; gfs = k["gfs/m000"]
    classes = {"AI-AI": list(combinations(ai, 2)), "point-point": list(combinations(pt, 2)), "dist-dist": list(combinations(ds, 2)),
               "point-dist": [(i, j) for i in pt for j in ds], "AI-GFS": [(i, gfs) for i in ai],
               "within-model (m000-m001)": [(k[f"{m}/m000"], k[f"{m}/m001"]) for m in DIST]}
    res = {"inits": [m["init"] for m, _ in recs], "n_pairs": {c: len(p_) for c, p_ in classes.items()}}
    for v in ("z500", "t850", "t2m"):
        out = {c: [] for c in classes}; n_null = []
        for meta, z in recs:
            ix = {n: i for i, n in enumerate(meta["objects"])}; G = z[f"gram/{v}/global"]
            full = np.full((G.shape[0], len(order), len(order)), np.nan)
            have = [i for i, n in enumerate(order) if n in ix]; sub = [ix[order[i]] for i in have]
            full[:, np.ix_(have, have)[0], np.ix_(have, have)[1]] = G[:, np.ix_(sub, sub)[0], np.ix_(sub, sub)[1]]
            for c, prs in classes.items():
                r = np.array([[full[t, i, j] / np.sqrt(full[t, i, i] * full[t, j, j]) for i, j in prs] for t in range(G.shape[0])])
                out[c].append(np.nanmean(r, axis=1).tolist())
            n_null.append(int(np.isfinite(full[0, [i for i, _ in classes["within-model (m000-m001)"]], [j for _, j in classes["within-model (m000-m001)"]]]).sum()))
        res[v] = out; res[f"{v}_n_null_pairs_per_date"] = n_null
    return res


def check(cfg: Config) -> list:
    """Offset of each summary from the median of its per-date values, in units of the per-date spread (IQR)."""
    A, MODELS, DAYS = cfg.layout.aggregate_a, cfg.registry.forecasts, list(cfg.registry.days)
    P = read_json(A / "per_date_tables.json"); T = read_json(A / "model_tables.json")["tables"]
    sk = read_json(A / "skill_daily.json"); j = DAYS.index(5)
    rows = []
    for m in MODELS:
        p = P["tables"][m]; t = T[f"{m}/m000"]
        pairs = {"SFI": (t["SFI_u500"][j], [x[j] for x in p["SFI_u500"]]), "SII": (t["SII_u500"][j], [x[j] for x in p["SII_u500"]]),
                 "geo": (t["bal_geostrophy_rel_era5"][j], [x[j] for x in p["geo"]]), "div": (t["bal_divergence_rel_era5"][j], [x[j] for x in p["div"]]),
                 "tw120": (t["bal_snap_120_rel_era5"][2], p["tw120"]), "ASI": (t["ASI"], p["ASI"])}
        for v in ("z500", "t850", "t2m"):
            c = sk[f"acc/{v}/nhx"][m]["mean"]; pairs[f"acc06_{v}"] = (horizon(c, list(range(1, 16))), p[f"acc06_{v}"])
        for name, (summ, vals) in pairs.items():
            v = np.asarray(vals, float); f = v[np.isfinite(v)]; q1, med, q3 = np.percentile(f, [25, 50, 75])
            rows.append((name, m, summ, med, (summ - med) / max(q3 - q1, 1e-9), int((summ < f.min()) | (summ > f.max())), int((~np.isfinite(v)).sum())))
    for name in dict.fromkeys(r[0] for r in rows):
        rr = [r for r in rows if r[0] == name]; w = max(rr, key=lambda r: abs(r[4]))
        print(f"{name:11s} worst offset {w[4]:+.2f} IQR ({w[1]}: summary {w[2]:.3f} vs per-date median {w[3]:.3f}); "
              f"summary outside per-date range for {sum(r[5] for r in rr)}/{len(MODELS)}; never-below-0.6 dates {sum(r[6] for r in rr)}")
    return rows
