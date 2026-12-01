"""Out-of-record temperatures, matched -> aggregate_b/record_tables.json.

Every imperfect forecast falls short where ERA5 exceeds the local record, because those points are selected on the
observed outcome. This table asks whether a forecast falls short by MORE beyond the record than at points that are
equally anomalous but within it (records of ``wxfidelity.stages.record``). For each forecast, sign (warm, cold) and
daily lead, with the start dates pooled:

  error_record    mean of z_f - z_a over the points beyond the record (standardised; negative: too mild)
  error_matched   the same mean over points within the record, weighted so that they have the z_a distribution of the
                  record points (bins of 0.25 sigma). Three matchings: within each land region ('region', the
                  headline), within each land region and start date ('region_date', so that the two sets also share
                  the weather situation) and over all land ('land'). Bins without points on both sides are left out
                  ('coverage' is the share of the record area that is kept).
  penalty         error_record - error_matched: 0 for a forecast that regresses to the mean and nothing more,
                  negative for one that falls short by more beyond the record
  ratio           error_record / error_matched
  *_K             the same in kelvin (the two sets can differ in sigma, so the standardised values are the test)
  z_a_record, z_a_matched   mean anomaly of the two sets (equal up to the bin width if the matching works)
  forecast_record_ratio     area where the forecast itself is beyond the record / area where ERA5 is, over the land
                            regions ('_land': over all land)
  hit_rate                  share of the ERA5 record area where the forecast is beyond the record as well

'tables' uses the record of the reference (1990-2023). A model has seen only its training years, so when the records
hold other periods (``wxfidelity prepare reference records``) and the registry gives training periods:

  training   each model beyond the record of ITS OWN training period ('tables'), the physics-based forecast at the same
             points ('control', per period), the class means and the paired difference AI - NWP ('ai_minus_nwp': the
             mean over the AI models of their penalty minus the NWP penalty for the same record)
  recent     per contrast (early, late): the points beyond the record of the period 'early' but within the record of the
             longer period 'late' (the local record was set in the years between). Models whose training ended by
             'early' have not seen such values at that place ('unseen'); models trained to the end of 'late' have
             ('seen'). The penalty is taken against the points within the 'early' record; 'unseen_minus_seen' is the
             difference of the class means at the same points. 'beyond_both' repeats this for the points beyond the
             record of both periods, which neither class has seen: a difference there is one between the classes, not
             one of what they have seen, and 'unseen_minus_seen_net_of_beyond_both' removes it. ([record] contrasts in
             the registry file; by default the earliest-ending training period with the longest that contains it.)

Class means and differences give the penalty for the matching within regions and, as 'penalty_region_date', for the
matching within regions and start dates. 'across_models' tests the same contrast with the models as the units: each
model's penalty averaged over days 3, 5 and 7, and an exact permutation test of the difference between the two groups.

90% intervals: delete-one-block jackknife over the start dates. 'classes' gives the mean penalty of the
point-estimate, distributional and all AI forecasts and of the physics-based forecast, and 'ai_minus_nwp' their
difference, on the dates common to all.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import Config
from ..constants import RECORD_STATS as STATS, RECORD_ZBINS as ZBINS
from ..io.results import write_text
from ..stats.resampling import jackknife_ci90

NB = len(ZBINS)

DAYS = list(range(1, 11))
OUT_STATS = ("error_record", "error_matched", "penalty", "ratio", "error_record_K", "error_matched_K", "penalty_K",
             "z_a_record", "z_a_matched", "coverage", "n_record")
WITH_CI = ("error_record", "error_matched", "penalty", "ratio", "penalty_K")
MATCHING = {"region": "z_a bin within each land region", "region_date": "z_a bin within each land region and start date",
            "land": "z_a bin over all land"}
K_PEN, K_REC, K_MAT = (OUT_STATS.index(q) for q in ("penalty", "error_record", "error_matched"))


def matched(X) -> np.ndarray:
    """The matched comparison (OUT_STATS) from pooled bin statistics X (..., groups, 2, 5, NB): groups are the units
    within which the bins are matched (regions, or one group for all land); the leading axes are kept."""
    X = np.asarray(X, float)
    W_in, W_rec = X[..., 0, 0, :], X[..., 1, 0, :]
    ok = (W_in > 0) & (W_rec > 0)
    w = np.where(ok, W_rec, 0.0); tot = w.sum((-2, -1))
    safe_in = np.where(W_in > 0, W_in, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        def pair(k):                # mean over the record points, and the in-record mean at the same z_a
            return np.where(ok, X[..., 1, k, :], 0.0).sum((-2, -1)) / tot, (w * X[..., 0, k, :] / safe_in).sum((-2, -1)) / tot
        za_r, za_m = pair(1); dz_r, dz_m = pair(2); k_r, k_m = pair(3)
        cover = tot / W_rec.sum((-2, -1))
        return np.stack([dz_r, dz_m, dz_r - dz_m, dz_r / dz_m, k_r, k_m, k_r - k_m, za_r, za_m, cover,
                         np.where(ok, X[..., 1, 4, :], 0.0).sum((-2, -1))], axis=-1)


def label(period) -> str:
    return f"{int(period[0])}-{int(period[1])}"


def between(early, late) -> np.ndarray:
    """Bin statistics (..., 2, 5, NB) of the points beyond the record of the period 'early' but within the record of a
    period 'late' that contains it, with the points within the 'early' record as the other class. The counts are exact,
    so bins without such points are exactly zero."""
    some = (early[..., 1, 4, :] - late[..., 1, 4, :]) > 0.5
    return np.stack([early[..., 0, :, :], np.where(some[..., None, :], early[..., 1, :, :] - late[..., 1, :, :], 0.0)], axis=-3)


def _load(path) -> dict:
    with np.load(path) as z:
        return {k.replace("__", "/"): z[k] for k in z.files if k != "meta"}


def _stats(S, n, block, cis=WITH_CI, by_date=False) -> dict:
    """OUT_STATS per day, with 90% intervals, from per-date bin statistics S (dates, days, groups, 2, 5, NB); with
    ``by_date`` every start date is a matching unit of its own."""
    if by_date:
        stat = lambda ix: matched(np.moveaxis(S[ix], 0, 1).reshape(S.shape[1], -1, *S.shape[3:]))
    else:
        stat = lambda ix: matched(S[ix].sum(0))
    full = stat(np.arange(n)); ci = jackknife_ci90(stat, n, block)
    return {q: full[:, k].tolist() for k, q in enumerate(OUT_STATS)} | {f"{q}_ci": ci[:, :, k].tolist() for k, q in enumerate(OUT_STATS) if q in cis}


def _frequency(F, n, block, suffix="") -> dict:
    """Forecast-record frequency and hit rate per day from per-date areas and counts F (dates, days, 6)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        fr = lambda ix: F[ix].sum(0)[:, 1] / F[ix].sum(0)[:, 0]
        hr = lambda ix: F[ix].sum(0)[:, 2] / F[ix].sum(0)[:, 0]
        return {f"forecast_record_ratio{suffix}": fr(np.arange(n)).tolist(), f"forecast_record_ratio{suffix}_ci": jackknife_ci90(fr, n, block).tolist(),
                f"hit_rate{suffix}": hr(np.arange(n)).tolist(), f"hit_rate{suffix}_ci": jackknife_ci90(hr, n, block).tolist(),
                f"n_record_points{suffix}": F.sum(0)[:, 3].tolist()}


def _pooled(X, by_date=False):
    """Matched statistics (days, stats) of pooled per-date bin statistics X (dates, days, groups, 2, 5, NB); with
    ``by_date`` every start date is a matching unit of its own."""
    if by_date:
        return matched(np.moveaxis(X, 0, 1).reshape(X.shape[1], -1, *X.shape[3:]))
    return matched(X.sum(0))


K_PENK = OUT_STATS.index("penalty_K")


def _lead_mean(f, n, block) -> list:
    """Mean over the daily leads of a per-day statistic f(ix) -> (days,), with its 90% interval: [value, lo, hi]."""
    g = lambda ix: float(np.nanmean(f(ix)))
    lo, hi = jackknife_ci90(g, n, block)
    return [g(np.arange(n)), float(lo), float(hi)]


def _class(per, n, block) -> dict:
    """Class mean with 90% intervals: ``per(ix, by_date)`` -> (days, stats). The penalty is given for the matching
    within regions (also in kelvin and as its mean over the daily leads) and, as 'penalty_region_date', within regions
    and start dates."""
    full = per(np.arange(n), False); ci = jackknife_ci90(lambda ix: per(ix, False), n, block)
    pick = (("penalty", K_PEN), ("error_record", K_REC), ("error_matched", K_MAT), ("penalty_K", K_PENK))
    out = {q: full[:, k].tolist() for q, k in pick} | {f"{q}_ci": ci[:, :, k].tolist() for q, k in pick}
    by = lambda ix: per(ix, True)[:, K_PEN]
    out |= {"penalty_region_date": by(np.arange(n)).tolist(), "penalty_region_date_ci": jackknife_ci90(by, n, block).tolist()}
    return out | {"penalty_lead_mean": _lead_mean(lambda ix: per(ix, False)[:, K_PEN], n, block), "penalty_region_date_lead_mean": _lead_mean(by, n, block)}


def _difference(per_a, per_b, n, block) -> dict:
    """Paired difference of two class-mean penalties, for both matchings, in kelvin, and as the mean over the leads."""
    out = {}
    for name, by_date, k in (("penalty", False, K_PEN), ("penalty_region_date", True, K_PEN), ("penalty_K", False, K_PENK)):
        diff = lambda ix, by_date=by_date, k=k: per_a(ix, by_date)[:, k] - per_b(ix, by_date)[:, k]
        out[name] = diff(np.arange(n)).tolist(); out[name + "_ci"] = jackknife_ci90(diff, n, block).tolist()
        if name != "penalty_K":
            out[name + "_lead_mean"] = _lead_mean(diff, n, block)
    return out


def exact_two_group_test(a, b) -> dict:
    """Exact permutation test of the difference of two group means: every way of choosing len(a) of the pooled values.
    Returns the difference mean(a) - mean(b), the two-sided p-value and the number of arrangements."""
    from itertools import combinations
    a, b = np.asarray(a, float), np.asarray(b, float); x = np.concatenate([a, b]); n, k = len(x), len(a)
    obs = a.mean() - b.mean(); tot = x.sum(); cnt = 0; N = 0
    for idx in combinations(range(n), k):
        sa = x[list(idx)].sum(); d = sa / k - (tot - sa) / (n - k); N += 1; cnt += abs(d) >= abs(obs) - 1e-12
    return {"difference": float(obs), "p_two_sided": cnt / N, "arrangements": N}


def _contrasts(reg, periods) -> list:
    """The (early, late) pairs of periods of the recent-record contrasts: the registry's [record] contrasts, else the
    earliest-ending training period with the longest stored period that contains it. Pairs whose periods are not in the
    records, or whose second period does not contain the first, are left out."""
    have = [tuple(int(y) for y in p) for p in periods]
    conf = reg.extra.get("record", {}) if isinstance(reg.extra, dict) else {}
    pairs = [(tuple(a), tuple(b)) for a, b in conf.get("contrasts", [])]
    if not pairs:
        tp = [p for p in reg.training_period.values() if p in have]
        if tp:
            early = min(tp, key=lambda p: (p[1], p[0]))
            nested = [p for p in have if p[0] <= early[0] and p[1] > early[1]]
            if nested:
                pairs = [(early, max(nested, key=lambda p: (p[1], -p[0])))]
    return [(a, b) for a, b in pairs if a in have and b in have and b[0] <= a[0] and b[1] > a[1]]


def record_tables(cfg: Config) -> dict | None:
    C, OUT, reg, block = cfg.layout.events_c_files, cfg.layout.aggregate_b, cfg.registry, cfg.numerics.bootstrap_block
    have = sorted({p.name.split("_")[0] for p in Path(C).glob("*_m000.npz")})
    models = [m for m in reg.forecasts if m in have]
    if not models:
        print("record_tables: no out-of-record records (wxfidelity record), nothing written"); return None
    out = {"days": DAYS, "z_bins": ZBINS.tolist(), "bin_statistics": list(STATS), "statistics": list(OUT_STATS), "matching": MATCHING,
           "tables": {}, "inits": {}}
    zero = np.zeros((2, len(STATS), NB)); data = {}; periods = None; same = True
    for m in models:
        inits = sorted(p.name.split("_")[1] for p in Path(C).glob(f"{m}_*_m000.npz"))
        recs = [_load(C / f"{m}_{i}_m000.npz") for i in inits]; n = len(recs)
        out["inits"][m] = inits; t = {}; data[m] = {"inits": inits}
        for r in recs:                                         # the periods of the records: used when every record has the same
            p = r.get("periods")
            if p is None or (periods is not None and not np.array_equal(p, periods)):
                same = False
            elif periods is None:
                periods = np.asarray(p, int)
        P = len(periods) if (same and periods is not None) else 0
        for sign in ("warm", "cold"):
            regs = sorted({k.split("/")[2] for r in recs for k in r if k.startswith(f"t2m_zbins/{sign}/") and "/global_land/" not in k})
            get = lambda r, g, d, kind="t2m_zbins", z=zero: r.get(f"{kind}/{sign}/{g}/d{d}", z)      # a day a shorter forecast does not reach: zeros
            S = np.array([[[get(r, g, d) for g in regs] for d in DAYS] for r in recs])               # (dates, days, regions, 2, 5, NB)
            G = np.array([[[get(r, "global_land", d)] for d in DAYS] for r in recs])                 # (dates, days, 1, 2, 5, NB)
            F = np.array([[[get(r, g, d, "t2m_frecord", np.zeros(6)) for g in regs] for d in DAYS] for r in recs]).sum(2) \
                if regs else np.zeros((n, len(DAYS), 6))                                             # (dates, days, 6): the regions
            FL = np.array([[get(r, "global_land", d, "t2m_frecord", np.zeros(6)) for d in DAYS] for r in recs])
            data[m][sign] = {"S": S}
            if P:
                zp, fp = np.zeros((P, 2, len(STATS), NB)), np.zeros((P, 6))
                data[m][sign]["SP"] = np.array([[[get(r, g, d, "t2m_zbins_periods", zp) for g in regs] for d in DAYS] for r in recs])     # (dates, days, regions, P, 2, 5, NB)
                data[m][sign]["FP"] = np.array([[[get(r, g, d, "t2m_frecord_periods", fp) for g in regs] for d in DAYS] for r in recs]).sum(2)
            ts = {"region": _stats(S, n, block), "region_date": _stats(S, n, block, by_date=True), "land": _stats(G, n, block)}
            ts |= _frequency(F, n, block) | _frequency(FL, n, block, "_land")
            t[sign] = ts
        out["tables"][m] = t
    P = len(periods) if (same and periods is not None) else 0
    # class means on the dates common to every forecast
    common = sorted(set.intersection(*(set(data[m]["inits"]) for m in models)))
    classes = {"point": [m for m in reg.point if m in models], "distributional": [m for m in reg.distributional if m in models],
               "ai": [m for m in reg.ai if m in models], "nwp": [m for m in reg.nwp if m in models]}
    out["classes"] = {"members": classes, "n_dates": len(common)}; out["ai_minus_nwp"] = {}
    n = len(common)
    sel = {m: np.array([data[m]["inits"].index(i) for i in common], dtype=int) for m in models}
    mean_of = lambda ix, ms, X, by_date=False: np.mean([_pooled(X[m][sel[m][ix]], by_date) for m in ms], axis=0)      # (days, stats)
    cls = lambda ms, X: (lambda ix, by_date: mean_of(ix, ms, X, by_date))
    if common:
        for sign in ("warm", "cold"):
            X = {m: data[m][sign]["S"] for m in models}
            for c, ms in classes.items():
                if ms:
                    out["classes"].setdefault(c, {})[sign] = _class(cls(ms, X), n, block)
            if classes["ai"] and classes["nwp"]:
                out["ai_minus_nwp"][sign] = _difference(cls(classes["ai"], X), cls(classes["nwp"], X), n, block)
    if P:
        plist = [tuple(int(y) for y in p) for p in periods]; out["periods"] = [list(p) for p in plist]
        own = {m: plist.index(reg.training_period[m]) for m in classes["ai"] if reg.training_period.get(m) in plist}
        if own:
            tr = {"period": {m: list(plist[k]) for m, k in own.items()}, "tables": {}, "control": {}, "classes": {"n_dates": n}, "ai_minus_nwp": {}}
            used = sorted(set(own.values()))
            for m, k in own.items():
                nm = len(data[m]["inits"])
                tr["tables"][m] = {sign: _stats(data[m][sign]["SP"][:, :, :, k], nm, block) | _frequency(data[m][sign]["FP"][:, :, k], nm, block)
                                   for sign in ("warm", "cold")}
            for g in classes["nwp"]:                               # the physics-based forecast beyond the same records
                ng = len(data[g]["inits"])
                tr["control"][g] = {label(plist[k]): {sign: _stats(data[g][sign]["SP"][:, :, :, k], ng, block) | _frequency(data[g][sign]["FP"][:, :, k], ng, block)
                                                      for sign in ("warm", "cold")} for k in used}
            if common:
                for sign in ("warm", "cold"):
                    XO = {m: data[m][sign]["SP"][:, :, :, k] for m, k in own.items()}
                    groups = {c: [m for m in ms if m in own] for c, ms in classes.items() if c != "nwp"}
                    for c, ms in groups.items():
                        if ms:
                            tr["classes"].setdefault(c, {})[sign] = _class(cls(ms, XO), n, block)
                    if classes["nwp"] and groups["ai"]:            # the NWP forecasts beyond each AI model's record, averaged like the AI models
                        ctl = lambda ix, by_date, sign=sign: np.mean([_pooled(data[g][sign]["SP"][sel[g][ix]][:, :, :, own[m]], by_date)
                                                                      for m in groups["ai"] for g in classes["nwp"]], axis=0)
                        tr["classes"].setdefault("nwp_same_records", {})[sign] = _class(ctl, n, block)
                        tr["ai_minus_nwp"][sign] = _difference(cls(groups["ai"], XO), ctl, n, block)
                tr["classes"]["members"] = {c: [m for m in ms if m in own] for c, ms in classes.items() if c != "nwp"}
            out["training"] = tr
        for early, late in (_contrasts(reg, periods) if common else []):
            kE, kL = plist.index(early), plist.index(late)
            ends = {m: reg.training_period[m][1] for m in classes["ai"] if m in reg.training_period}
            groups = {"unseen": [m for m, e in ends.items() if e <= early[1]], "seen": [m for m, e in ends.items() if e >= late[1]],
                      "nwp": classes["nwp"]}
            rc = {"early": list(early), "late": list(late), "members": groups, "n_dates": n, "tables": {}, "classes": {},
                  "beyond_both": {"tables": {}, "classes": {}}}
            for sign in ("warm", "cold"):
                E = {m: data[m][sign]["SP"][:, :, :, kE] for m in models}; L = {m: data[m][sign]["SP"][:, :, :, kL] for m in models}
                XB = {m: between(E[m], L[m]) for m in models}                                    # the record was set in the years between
                XL = {m: np.stack([E[m][..., 0, :, :], L[m][..., 1, :, :]], axis=-3) for m in models}   # beyond the record of both periods
                for X, o in ((XB, rc), (XL, rc["beyond_both"])):
                    for m in models:
                        o["tables"].setdefault(m, {})[sign] = _stats(X[m], len(data[m]["inits"]), block, cis=("penalty", "error_record", "error_matched"))
                    for c, ms in groups.items():
                        if ms:
                            o["classes"].setdefault(c, {})[sign] = _class(cls(ms, X), n, block)
                    for a, b in (("unseen", "seen"), ("unseen", "nwp"), ("seen", "nwp")):
                        if groups[a] and groups[b]:
                            o.setdefault(f"{a}_minus_{b}", {})[sign] = _difference(cls(groups[a], X), cls(groups[b], X), n, block)
                if len(groups["unseen"]) > 1 and len(groups["seen"]) > 1:      # the same contrast across the models (they, not the dates, are the units)
                    jj = [DAYS.index(d) for d in (3, 5, 7)]
                    pm = lambda X, m: float(np.mean(_pooled(X[m][sel[m]])[jj, K_PEN]))
                    rc.setdefault("across_models", {})[sign] = {
                        "days_averaged": [3, 5, 7], "per_model": {m: pm(XB, m) for m in groups["unseen"] + groups["seen"]},
                        "set_in_between": exact_two_group_test([pm(XB, m) for m in groups["unseen"]], [pm(XB, m) for m in groups["seen"]]),
                        "beyond_both": exact_two_group_test([pm(XL, m) for m in groups["unseen"]], [pm(XL, m) for m in groups["seen"]])}
                if groups["unseen"] and groups["seen"]:            # the contrast at the records set in between, minus the same contrast beyond both
                    dd = lambda ix, by_date: (mean_of(ix, groups["unseen"], XB, by_date) - mean_of(ix, groups["seen"], XB, by_date)) + 0.0
                    d0 = lambda ix, by_date: (mean_of(ix, groups["unseen"], XL, by_date) - mean_of(ix, groups["seen"], XL, by_date)) + 0.0
                    rc.setdefault("unseen_minus_seen_net_of_beyond_both", {})[sign] = _difference(dd, d0, n, block)
            out.setdefault("recent", []).append(rc)
    write_text(OUT / "record_tables.json", json.dumps(out, default=float))
    if 5 in DAYS:
        j = DAYS.index(5); q = lambda m, s, k: out["tables"][m][s]["region"][k][j]
        print(f"record_tables.json: {len(models)} forecasts; warm records at day 5, error beyond the record / matched within it (sigma): "
              + ", ".join(f"{m} {q(m, 'warm', 'error_record'):+.2f}/{q(m, 'warm', 'error_matched'):+.2f}" for m in models)
              + (f"; records of {P} other periods" if P else ""))
    return out
