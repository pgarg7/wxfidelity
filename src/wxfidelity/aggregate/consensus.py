"""Shared-error tables from the per-date Gram matrices -> aggregate_a/consensus_tables.json.

From the per-date Gram matrices G_ij = <e_i e_j> (cell-area weighted) of daily errors:
  ECR = <|e_bar|^2> / (<|e_bar|^2> + mean_i <|e_i - e_bar|^2>) over a set of M forecasts (uncentred)
  ICC = (M ECR - 1)/(M - 1)  (cohort-size-free shared fraction)
  mean pairwise uncentred error correlation r_ij = G_ij / sqrt(G_ii G_jj), averaged over a pair class
Pair classes: AI-AI (13 AI m000; 78 pairs), point-point, distributional-distributional, point-distributional,
AI-GFS (13 pairs), and the within-model reference m000-m001 of the 5 stochastic models (same pipeline, two draws).
Dates are averaged in Gram space (the expectation form); intervals are delete-one-block jackknife over dates.
Scale-resolved shared error: per degree, r_ij(l) = X_ij(l)/sqrt(X_ii X_jj) for the same pair classes.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from ..config import Config
from ..io.results import write_text
from ..stats.resampling import jackknife_ci90


def _load(p):
    with np.load(p) as z:
        meta = json.loads(str(z["meta"]))
        return meta, {k.replace("__", "/"): z[k] for k in z.files if k != "meta"}


def _present(models, recs):
    have = {o for meta, _ in recs for o in meta["objects"]}
    return [m for m in models if f"{m}/m000" in have]


def ecr_from_gram(G, idx):
    idx = [i for i in idx if np.isfinite(G[i, i])]          # forecasts without this day (shorter runs) are left out
    if len(idx) < 2:
        return float("nan")
    g = G[np.ix_(idx, idx)]; M = len(idx)
    S = g.sum() / M ** 2                         # <|e_bar|^2>
    V = np.trace(g) / M - S                      # mean_i <|e_i - e_bar|^2>
    return S / (S + V)


def mean_r(G, pairs):
    vals = [G[i, j] / np.sqrt(G[i, i] * G[j, j]) for i, j in pairs if np.isfinite(G[i, j]) and np.isfinite(G[i, i] * G[j, j])]
    return float(np.mean(vals)) if vals else float("nan")


def consensus_tables(cfg: Config) -> dict:
    C, A = cfg.layout.consensus_inits, cfg.layout.aggregate_a
    POINT, DIST, block = cfg.registry.point, cfg.registry.distributional, cfg.numerics.bootstrap_block
    files = sorted(p for p in Path(C).glob("consensus_*.npz") if not p.name.endswith(".partial.npz"))
    recs = [_load(f) for f in files]
    POINT, DIST = _present(POINT, recs), _present(DIST, recs)   # forecasts without shared-error records are left out
    AI = POINT + DIST
    order = [f"{m}/m000" for m in AI] + ["gfs/m000"] + [f"{m}/m001" for m in DIST]
    days = list(recs[0][1]["days"])
    out = {"n_dates": len(recs), "days": days}
    for v in ("z500", "t850", "t2m", "u500"):
        for reg in ("global", "nhx", "tropics"):
            Gs = []
            for meta, z in recs:
                names = meta["objects"]; ix = {n: k for k, n in enumerate(names)}
                G = z[f"gram/{v}/{reg}"]                     # (T, M, M)
                full = np.full((G.shape[0], len(order), len(order)), np.nan)
                have = [k for k, n in enumerate(order) if n in ix]
                sub = [ix[order[k]] for k in have]
                full[:, np.ix_(have, have)[0], np.ix_(have, have)[1]] = G[:, np.ix_(sub, sub)[0], np.ix_(sub, sub)[1]]
                Gs.append(full)
            Gs = np.stack(Gs)                                # (dates, T, N, N); NaN where an object is missing
            k = {n: i for i, n in enumerate(order)}
            ai = [k[f"{m}/m000"] for m in AI]; pt = [k[f"{m}/m000"] for m in POINT]; ds = [k[f"{m}/m000"] for m in DIST]; gfs = k["gfs/m000"]
            classes = {
                "AI-AI": list(combinations(ai, 2)), "point-point": list(combinations(pt, 2)), "dist-dist": list(combinations(ds, 2)),
                "point-dist": [(i, j) for i in pt for j in ds], "AI-GFS": [(i, gfs) for i in ai],
                "within-model (m000-m001)": [(k[f"{m}/m000"], k[f"{m}/m001"]) for m in DIST],
            }
            res = {}

            def stat_ecr(ix_dates, idx):
                G = np.nanmean(Gs[ix_dates], axis=0)         # (T, N, N)
                return np.array([ecr_from_gram(G[t], idx) for t in range(G.shape[0])])
            for lab, idx in (("ECR_AI13", ai), ("ECR_AI13_plus_GFS", ai + [gfs]), ("ECR_point8", pt), ("ECR_dist5", ds)):
                e = stat_ecr(np.arange(len(recs)), idx); M = len(idx)
                res[lab] = e.tolist(); res[lab.replace("ECR", "ICC")] = ((M * e - 1) / (M - 1)).tolist()
                res[lab + "_ci"] = jackknife_ci90(lambda ixd, idx=idx: stat_ecr(ixd, idx), len(recs), block).tolist()
            for lab, pairs in classes.items():
                def stat(ixd, pairs=pairs):
                    G = np.nanmean(Gs[ixd], axis=0)
                    return np.array([np.nanmean([G[t][i, j] / np.sqrt(G[t][i, i] * G[t][j, j]) for i, j in pairs]) for t in range(G.shape[0])])
                res[f"r_{lab}"] = stat(np.arange(len(recs))).tolist()
                res[f"r_{lab}_ci"] = jackknife_ci90(stat, len(recs), block).tolist()
            out[f"{v}/{reg}"] = res
    # scale-resolved shared error for z500 and u500
    for v in ("z500", "u500"):
        Xs = []
        for meta, z in recs:
            names = meta["objects"]; ix = {n: k for k, n in enumerate(names)}
            X = z[f"xspec/{v}"].astype(float)                 # (6, M, M, L)
            full = np.full((X.shape[0], len(order), len(order), X.shape[-1]), np.nan)
            have = [k for k, n in enumerate(order) if n in ix]; sub = [ix[order[k]] for k in have]
            for a_, sa in zip(have, sub):
                for b_, sb in zip(have, sub):
                    full[:, a_, b_] = X[:, sa, sb]
            Xs.append(full)
        X = np.nanmean(np.stack(Xs), axis=0)                  # (6 days, N, N, L)
        k = {n: i for i, n in enumerate(order)}
        ai = [k[f"{m}/m000"] for m in AI]; gfs = k["gfs/m000"]
        classes = {"AI-AI": list(combinations(ai, 2)), "AI-GFS": [(i, gfs) for i in ai],
                   "within-model (m000-m001)": [(k[f"{m}/m000"], k[f"{m}/m001"]) for m in DIST]}
        sp = {}
        for lab, pairs in classes.items():
            r = np.nanmean([X[:, i, j] / np.sqrt(X[:, i, i] * X[:, j, j]) for i, j in pairs], axis=0)   # (6, L)
            sp[lab] = r.astype(np.float32).tolist()
        out[f"xspec/{v}"] = {"days": [1, 3, 5, 7, 10, 15], **sp}
    write_text(A / "consensus_tables.json", json.dumps(out, default=float))
    r = out["z500/global"]; j5 = days.index(5)
    print(f"consensus_tables.json: {len(recs)} dates; Z500 global day 5 ECR ({len(AI)} AI forecasts) {r['ECR_AI13'][j5]:.3f}")
    return out
