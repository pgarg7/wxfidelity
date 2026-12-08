"""Shared error as energy, and the error budget of each forecast -> aggregate_b/shared_error.json.

``consensus_tables`` reports the error CORRELATION of pair classes. A correlation divides the error two forecasts share
by their total error, so it is diluted by any error a forecast does not share: a member of a stochastic model carries
sampling noise that a point-estimate forecast does not, and its error correlations are lower for that reason alone (two
perfect conditional means have error correlation 1, two members of an ideal sampler 1/2, although both pairs share
exactly the unpredictable error). This step reads the same Gram matrices G_ij = <e_i e_j> (cell-area weighted,
uncentred) and reports the numerator and the denominator separately, in the units of the variable squared.

With e_i = (h_i - mu) + xi_i - eps (h_i = E[f_i | x] the systematic part, xi_i the model noise, eps the unpredictable
part of the truth, noises independent of each other and of eps given x) and U = E|eps|^2:
    error energy            <e_i e_i>   = U + |h_i - mu|^2 + |xi_i|^2
    two different models    <e_i e_j>   = U + <h_i - mu, h_j - mu>
    two members, one model  <e_i e_i'>  = U + |h_i - mu|^2
Noise never enters a covariance, so covariances are comparable between pair classes and the differences between them
are differences of systematic error:
    member noise                 = <e_i e_i> - <e_i e_i'>
    the model's own systematic   = <e_i e_i'> - (mean <e_i e_j> with the other models)        (stochastic models)
    specific to the forecast     = <e_i e_i> - (mean <e_i e_j> with the other AI models)      (deterministic forecasts)

For every variable (z500, t850, t2m, u500), region (global, nhx, tropics) and day:
    cov_<class>    mean pairwise error covariance of a pair class (the shared error energy); classes as
                   ``consensus_tables``: point-point, point-dist, dist-dist, AI-AI, AI-GFS, within-model (m000-m001)
    var_<class>    mean error energy of the forecasts of a class: point, dist, ai, gfs, and 'member' (m000 and m001 of the
                   stochastic models, on the dates that have both)
    rel_within_<class>   cov_<class> / cov_within-model; ratio_aiai_aigfs = cov_AI-AI / cov_AI-GFS;
                   ratio_pp_dd = cov_point-point / cov_dist-dist; each with a 90% delete-one-block jackknife interval
    budget_point   [shared with the other point-estimate models, specific to the model]
    budget_dist    [shared with the other distributional models, the model's own systematic error, member noise]
    budget_gfs     [shared with the AI models, not shared]
    per_date_rel_within   (global only) rel_within_<class> from the Gram matrix of ONE start date, for every date in
                   ``inits``: the individual values behind the pooled ratio and its interval (main-text Fig. 6b)
    per_forecast   the same budget for each forecast (shared = mean covariance with the other AI models)
    combo_bound    error energy of the best fixed-weight combination (weights summing to one) of the AI forecasts that
                   exist on every date, in sample and with the weights fitted on the other blocks of dates
                   (cross-validated), and of the plain average of the AI models (equal_weight_mean). Every such
                   combination is a function of the initial state and of noise independent of eps, so its error
                   energy is an upper bound on U. 'ensemble_means_equal_weight' is the plain average of the means of
                   infinitely many members of the stochastic models with two members on every date (the error
                   covariance of such a mean with itself is the covariance of its two members' errors): it removes the
                   member noise and is the tightest of the bounds. Each has a 90% interval ('_ci'; for the
                   cross-validated value the weights are fitted again without the deleted block).
Scale-resolved (z500 and u500): the same covariances and error energies per spherical-harmonic degree, from the error
cross-spectra. Dates are averaged in Gram space before any ratio is formed (the expectation form).
A class without pairs in the cohort (for example a cohort with one distributional model) gives NaN.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from ..config import Config
from ..io.results import write_text
from ..stats.resampling import effective_block, jackknife_ci90
from .consensus import _load, _present

WITHIN = "within-model (m000-m001)"
SPEC_DAYS = [1, 3, 5, 7, 10, 15]
BANDS = [(1, 5), (6, 12), (13, 20), (21, 40), (41, 80), (81, 150), (151, 200)]


def stack(recs, key, order):
    """(dates, T, N, N[, L]) in the fixed order; NaN where a forecast is missing on a date."""
    out = []
    for meta, z in recs:
        ix = {n: k for k, n in enumerate(meta["objects"])}
        G = z[key].astype(float); full = np.full((G.shape[0], len(order), len(order)) + G.shape[3:], np.nan)
        have = [k for k, n in enumerate(order) if n in ix]; sub = [ix[order[k]] for k in have]
        for a, sa in zip(have, sub):
            for b, sb in zip(have, sub):
                full[:, a, b] = G[:, sa, sb]
        out.append(full)
    return np.stack(out)


def _nanmean(items, like):
    """Mean over a list of arrays ignoring NaN; NaN of the right shape when the list is empty."""
    return np.nanmean(items, axis=0) if len(items) else np.full(like.shape[:1] + like.shape[3:], np.nan)


def cov_class(G, pairs):
    """Mean covariance of a pair class from a date-mean Gram array (T, N, N[, L]); pairs with a missing member are skipped."""
    return _nanmean([G[:, i, j] for i, j in pairs], G)


def var_class(G, idx):
    return _nanmean([G[:, i, i] for i in idx], G)


def member_var(G, within):
    """Mean error energy of the members m000 and m001 of the stochastic models (dates with both members)."""
    return _nanmean([0.5 * (G[:, i, i] + G[:, j, j]) for i, j in within], G)


def combo_weights(G, idx):
    """Minimum-error weights (summing to one) for a combination of the forecasts idx, from their error Gram matrix."""
    g = G[np.ix_(idx, idx)]; w = np.linalg.solve(g, np.ones(len(idx))); return w / w.sum()


def error_budget(var, shared, within=None):
    """One forecast's error energy split by the identities above (``within`` = covariance of its two members)."""
    if within is None:
        return {"error_energy": float(var), "shared_with_ai": float(shared), "specific": float(var - shared)}
    return {"error_energy": float(var), "shared_with_ai": float(shared), "own_systematic": float(within - shared),
            "member_noise": float(var - within)}


def shared_error(cfg: Config) -> dict | None:
    C, OUT = cfg.layout.consensus_inits, cfg.layout.aggregate_b
    POINT, DIST, block = cfg.registry.point, cfg.registry.distributional, cfg.numerics.bootstrap_block
    files = sorted(p for p in Path(C).glob("consensus_*.npz") if not p.name.endswith(".partial.npz"))
    if not files:
        print("shared_error: no shared-error records (wxfidelity consensus), nothing written"); return None
    recs = [_load(f) for f in files]
    POINT, DIST = _present(POINT, recs), _present(DIST, recs)
    AI = POINT + DIST
    order = [f"{m}/m000" for m in AI] + ["gfs/m000"] + [f"{m}/m001" for m in DIST]
    K = {n_: i for i, n_ in enumerate(order)}
    PT = [K[f"{m}/m000"] for m in POINT]; DS = [K[f"{m}/m000"] for m in DIST]; AIX = PT + DS; GFS = K["gfs/m000"]
    classes = {
        "point-point": list(combinations(PT, 2)), "point-dist": [(i, j) for i in PT for j in DS],
        "dist-dist": list(combinations(DS, 2)), "AI-AI": list(combinations(AIX, 2)), "AI-GFS": [(i, GFS) for i in AIX],
        WITHIN: [(K[f"{m}/m000"], K[f"{m}/m001"]) for m in DIST],
    }
    n = len(recs); days = [int(d) for d in recs[0][1]["days"]]
    every = {o for o in order if all(o in meta["objects"] for meta, _ in recs)}       # forecasts present on every date
    combo_names = [order[i] for i in AIX if order[i] in every] + [f"{m}/m001" for m in DIST if f"{m}/m001" in every]
    combo = [K[c] for c in combo_names]
    out = {"n_dates": n, "inits": [m["init"] for m, _ in recs], "days": days, "order": order, "n_pairs": {c: len(p) for c, p in classes.items()},
           "combo_members": combo_names}
    b_ = effective_block(n, block)
    blocks = [np.arange(s, min(s + b_, n)) for s in range(0, n, b_)]

    def per_forecast(Gs, t):
        """Error budget of every forecast at day index t. For a stochastic model the budget uses the dates on which its
        second member exists, so that its three terms come from the same dates."""
        rows = {}
        Gall = np.nanmean(Gs[:, t], axis=0)
        for m in POINT + ["gfs"]:
            i = K[f"{m}/m000"]
            rows[m] = error_budget(Gall[i, i], np.mean([Gall[i, j] for j in AIX if j != i]) if len(AIX) > (i in AIX) else np.nan)
        for m in DIST:
            i, i2 = K[f"{m}/m000"], K[f"{m}/m001"]
            dates = np.isfinite(Gs[:, t, i, i2])
            if not dates.any():
                rows[m] = error_budget(Gall[i, i], np.mean([Gall[i, j] for j in AIX if j != i]) if len(AIX) > 1 else np.nan); continue
            G = np.nanmean(Gs[dates, t], axis=0)
            rows[m] = error_budget(0.5 * (G[i, i] + G[i2, i2]), np.mean([G[i, j] for j in AIX if j != i]) if len(AIX) > 1 else np.nan, G[i, i2])
            rows[m]["n_dates"] = int(dates.sum())
        return rows

    for v in ("z500", "t850", "t2m", "u500"):
        for reg in ("global", "nhx", "tropics"):
            Gs = stack(recs, f"gram/{v}/{reg}", order)                # (dates, T, N, N)
            mean = lambda ix: np.nanmean(Gs[ix], axis=0)
            G = mean(np.arange(n)); res = {}
            for c, pairs in classes.items():
                res[f"cov_{c}"] = cov_class(G, pairs).tolist()
                res[f"cov_{c}_ci"] = jackknife_ci90(lambda ix, pairs=pairs: cov_class(mean(ix), pairs), n, block).tolist()
            for name, idx in (("point", PT), ("dist", DS), ("ai", AIX), ("gfs", [GFS])):
                res[f"var_{name}"] = var_class(G, idx).tolist()
            res["var_member"] = member_var(G, classes[WITHIN]).tolist()
            ratios = {f"rel_within_{c}": (lambda g, c=c: cov_class(g, classes[c]) / cov_class(g, classes[WITHIN])) for c in classes if c != WITHIN}
            ratios["ratio_aiai_aigfs"] = lambda g: cov_class(g, classes["AI-AI"]) / cov_class(g, classes["AI-GFS"])
            ratios["ratio_pp_dd"] = lambda g: cov_class(g, classes["point-point"]) / cov_class(g, classes["dist-dist"])
            ratios["ratio_var_point_member"] = lambda g: var_class(g, PT) / member_var(g, classes[WITHIN])
            for name, fn in ratios.items():
                res[name] = fn(G).tolist(); res[name + "_ci"] = jackknife_ci90(lambda ix, fn=fn: fn(mean(ix)), n, block).tolist()
            cw, cpp, cdd, cag = (cov_class(G, classes[c]) for c in (WITHIN, "point-point", "dist-dist", "AI-GFS"))
            res["budget_point"] = {"shared": cpp.tolist(), "specific": (var_class(G, PT) - cpp).tolist()}
            res["budget_dist"] = {"shared": cdd.tolist(), "own_systematic": (cw - cdd).tolist(), "member_noise": (member_var(G, classes[WITHIN]) - cw).tolist()}
            res["budget_gfs"] = {"shared": cag.tolist(), "not_shared": (var_class(G, [GFS]) - cag).tolist()}
            res["per_forecast"] = {str(d): per_forecast(Gs, days.index(d)) for d in days}
            if reg == "global":
                # every start date on its own (the individual values behind a mean with an interval): the same ratio
                # from ONE date's Gram matrix; NaN where a class has no pair on that date
                res["per_date_rel_within"] = {c: [(cov_class(g, classes[c]) / cov_class(g, classes[WITHIN])).tolist() for g in Gs]
                                              for c in classes if c != WITHIN}
            # upper bound on the unpredictable energy U: the best fixed-weight combination of the AI forecasts
            NF = [m for m in DIST if f"{m}/m001" in every]                # stochastic models with a second member on every date

            def noise_free(g):
                """Gram matrix of the ensemble means of infinitely many members of the stochastic models NF: the error
                covariance of such a mean with itself is the covariance of the errors of two members."""
                ix = [K[f"{m}/m000"] for m in NF]
                h = g[..., ix, :][..., :, ix].copy()
                for k, m in enumerate(NF):
                    h[..., k, k] = g[..., K[f"{m}/m000"], K[f"{m}/m001"]]
                return h

            def bound(ix, t, sub, how):
                """Error energy at day index t of a combination over the dates ix: sub(g) is the Gram matrix of the
                combined forecasts. 'equal': plain average; 'fitted': weights fitted on these dates; 'cv': weights
                fitted without each block in turn and applied to it."""
                g = sub(mean(ix)[t]); k = len(g)
                if how == "equal":
                    return float(g.sum() / k ** 2)
                w1 = lambda x: (lambda w: w / w.sum())(np.linalg.solve(x, np.ones(k)))
                if how == "fitted":
                    w = w1(g); return float(w @ g @ w)
                tot = 0.0; ix = np.asarray(ix)
                for b in blocks:
                    held = np.intersect1d(ix, b)
                    if len(held):
                        w = w1(sub(mean(np.setdiff1d(ix, b))[t])); tot += len(held) * float(w @ sub(np.nanmean(Gs[held, t], axis=0)) @ w)
                return tot / len(ix)
            pick = lambda g: g[np.ix_(combo, combo)]
            specs = {"in_sample": (pick, "fitted"), "cross_validated": (pick, "cv"), "equal_weight_mean": (lambda g: g[np.ix_(AIX, AIX)], "equal")}
            if NF:
                specs |= {"ensemble_means_equal_weight": (noise_free, "equal")}
            res["combo_bound"] = {}
            for name, (sub, how) in specs.items():
                vals, cis = [], []
                for t in range(len(days)):
                    try:
                        if (how != "equal" and len(combo) < 2) or not AIX:
                            raise ValueError
                        v0 = bound(np.arange(n), t, sub, how)
                        if not np.isfinite(v0):
                            raise ValueError
                        vals.append(v0); cis.append(jackknife_ci90(lambda ix, t=t, sub=sub, how=how: bound(ix, t, sub, how), n, block).tolist())
                    except (np.linalg.LinAlgError, ValueError):           # fewer than two forecasts, or a singular matrix
                        vals.append(float("nan")); cis.append([float("nan"), float("nan")])
                res["combo_bound"][name] = vals; res["combo_bound"][name + "_ci"] = np.array(cis).T.tolist()
            if 5 in days and len(combo) > 1 and np.isfinite(res["combo_bound"]["in_sample"][days.index(5)]):
                res["combo_bound"]["weights_day5"] = dict(zip(combo_names, combo_weights(G[days.index(5)], combo).tolist()))
            out[f"{v}/{reg}"] = res
    # scale-resolved: shared error energy and error energy per degree
    for v in ("z500", "u500"):
        X = np.nanmean(stack(recs, f"xspec/{v}", order), axis=0)               # (6 days, N, N, L)
        sp = {"days": SPEC_DAYS}
        for c, pairs in classes.items():
            sp[f"cov_{c}"] = cov_class(X, pairs).astype(np.float32).tolist()
        for name, idx in (("point", PT), ("dist", DS), ("ai", AIX), ("gfs", [GFS])):
            sp[f"var_{name}"] = var_class(X, idx).astype(np.float32).tolist()
        band = {}
        for lo, hi in BANDS:
            s = slice(lo, hi + 1); w = cov_class(X, classes[WITHIN])[:, s].sum(-1)
            band[f"{lo}-{hi}"] = {c: (cov_class(X, classes[c])[:, s].sum(-1) / w).tolist() for c in classes if c != WITHIN}
            band[f"{lo}-{hi}"]["aiai_over_aigfs"] = (cov_class(X, classes["AI-AI"])[:, s].sum(-1) / cov_class(X, classes["AI-GFS"])[:, s].sum(-1)).tolist()
        sp["band_rel_within"] = band
        out[f"xspec/{v}"] = sp
    write_text(OUT / "shared_error.json", json.dumps(out, default=float))
    r = out["z500/global"]
    if 5 in days:
        j = days.index(5)
        print(f"shared_error.json: {n} dates; Z500 global day 5 shared error energy: "
              + ", ".join(f"{c} {r[f'cov_{c}'][j]:.0f}" for c in classes))
    return out
