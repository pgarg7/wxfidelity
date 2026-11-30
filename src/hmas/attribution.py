"""Objective-versus-architecture attribution of between-forecast variance -> aggregate_b/attribution.json.

For each diagnostic, the share of between-forecast variance across the 13 AI models explained by (i) the training
objective (point-estimate vs distributional, 2 groups) and (ii) the architecture family (graph, transformer, spherical
operator, latent; 4 groups), as the between-group sum of squares over the total (eta^2). Significance by permutation
of the group labels (20000 permutations; exact under exchangeability of models). Also the within-pair change for the
four matched pairs, and the range of each diagnostic within each architecture family.

All permutations are drawn from one random stream (seed 20261028) in the order of the diagnostics below, as in the
paper, so the p-values depend on that order; keep it to reproduce them.

Further tests for every diagnostic (none of them uses the random stream):
  * chance_share: the value eta^2 takes on average when the labels carry no information, (k - 1)/(n - 1) for k groups
    among n models (0.083 for the objective, 0.25 for four families among thirteen models), and the adjusted share
    epsilon^2 = 1 - (1 - eta^2)(n - 1)/(n - k), which is zero on average under that null. The two raw shares are not
    comparable without this, because four groups absorb more chance variance than two.
  * objective_p_exact: the permutation p-value of the objective from every way of choosing the distributional models
    (1287 for 5 of 13; no sampling error, and 1/1287 is its smallest possible value).
  * conditional tests, because objective and family are not balanced: the additional share of variance explained by one
    factor once the other is in an additive model, objective_given_family and family_given_objective, with exact
    p-values from permuting the labels of the tested factor within the groups of the other one (36 arrangements of the
    objective within the families and 10080 of the family within the objective classes in the paper's cohort).
  * holm: Holm-adjusted p-values over the diagnostics of the paper's attribution table (``TABLE``), for the objective
    (exact p-values) and for the family.
Exact tests are skipped (null) for a cohort with more than ``MAX_ARRANGEMENTS`` arrangements.
"""
from __future__ import annotations

import json
from itertools import combinations, permutations, product
from math import comb, factorial

import numpy as np

from .config import Config
from .io.results import read_json, write_text


def share(v, g):
    """eta^2: between-group sum of squares / total sum of squares."""
    v = np.asarray(v, float); g = np.asarray(g); sst = ((v - v.mean()) ** 2).sum()
    return float(sum((g == G).sum() * (v[g == G].mean() - v.mean()) ** 2 for G in np.unique(g)) / sst) if sst > 0 else 0.0


def perm(v, g, rng, n=20000):
    """(eta^2, permutation p-value)."""
    s0 = share(v, g); g = np.asarray(g)
    return s0, float((sum(share(v, rng.permutation(g)) >= s0 - 1e-12 for _ in range(n)) + 1) / (n + 1))


TABLE = ["leff_d5", "SFI_d5", "lndiv_d5", "lntw_120h", "PCS_d5", "betafc_warm_d5", "betafc_cold_d5", "betafc_wind_d3",
         "SII_d5", "EES_d5", "alpha_warm_d5", "alpha_cold_d5", "ASI", "HMAS7_d5"]          # the rows of the paper's attribution table
MAX_ARRANGEMENTS = 200_000


def chance_share(n_groups: int, n_models: int) -> float:
    """Expected eta^2 of a grouping that carries no information: (k - 1)/(n - 1)."""
    return (n_groups - 1) / (n_models - 1) if n_models > 1 else float("nan")


def adjusted_share(eta2: float, n_groups: int, n_models: int) -> float:
    """epsilon^2 = 1 - (1 - eta^2)(n - 1)/(n - k): zero on average when the grouping carries no information."""
    return 1 - (1 - eta2) * (n_models - 1) / (n_models - n_groups) if n_models > n_groups else float("nan")


def _projector(cols):
    """Orthogonal projector onto the span of the intercept and the given indicator columns (rank-deficient designs allowed)."""
    X = np.column_stack([np.ones(len(cols[0]))] + cols) if cols else np.ones((0, 1))
    return X @ np.linalg.pinv(X)


def _indicators(labels):
    labels = np.asarray(labels); return [(labels == u).astype(float) for u in np.unique(labels)[1:]]


def _n_arrangements(labels, strata) -> int:
    labels, strata = np.asarray(labels), np.asarray(strata); tot = 1
    for s in np.unique(strata):
        lab = labels[strata == s]; n = factorial(len(lab))
        for u in np.unique(lab):
            n //= factorial(int((lab == u).sum()))
        tot *= n
    return tot


def _arrangements(labels, strata):
    """Every distinct relabelling obtained by permuting `labels` within each stratum of `strata` (the observed one included)."""
    labels, strata = np.asarray(labels), np.asarray(strata)
    idx = [np.where(strata == s)[0] for s in np.unique(strata)]
    per = [sorted(set(permutations(labels[ix].tolist()))) for ix in idx]
    out = []
    for combo in product(*per):
        g = labels.copy()
        for ix, lab in zip(idx, combo):
            g[ix] = lab
        out.append(g)
    return out


def exact_tests(V, obj, fam) -> dict:
    """V: (n_diagnostics, n_models). Per-diagnostic arrays: exact objective p, the additional explained share of each
    factor given the other, and their exact restricted-permutation p-values (None where there are too many arrangements)."""
    V = np.asarray(V, float); n = V.shape[1]; Vc = V - V.mean(1, keepdims=True); sst = (Vc ** 2).sum(1)
    ss = lambda Pm: np.einsum("di,ij,dj->d", Vc, Pm, Vc)                       # explained sum of squares of every diagnostic
    obj, fam = np.asarray(obj), np.asarray(fam)
    one = np.ones((n, n)) / n                                                  # the intercept alone
    proj = lambda *labs: _projector([c for lab in labs for c in _indicators(lab)]) if any(len(np.unique(lab)) > 1 for lab in labs) else one
    P_obj, P_fam, P_both = proj(obj), proj(fam), proj(obj, fam)
    with np.errstate(invalid="ignore", divide="ignore"):
        s_obj = ss(P_obj) / sst
        d_obj = (ss(P_both) - ss(P_fam)) / sst; d_fam = (ss(P_both) - ss(P_obj)) / sst
        out = {"objective_given_family": d_obj, "family_given_objective": d_fam}
        k = int(obj.sum()); n_split = comb(n, k)
        if n_split <= MAX_ARRANGEMENTS:
            cnt = np.zeros(len(V))
            for c in combinations(range(n), k):
                g = np.zeros(n, int); g[list(c)] = 1
                cnt += ss(proj(g)) / sst >= s_obj - 1e-12
            out["objective_p_exact"] = cnt / n_split
        else:
            out["objective_p_exact"] = None
        n_o, n_f = _n_arrangements(obj, fam), _n_arrangements(fam, obj)
        if n_o <= MAX_ARRANGEMENTS:
            c_o = np.zeros(len(V))
            for g in _arrangements(obj, fam):
                c_o += (ss(proj(g, fam)) - ss(P_fam)) / sst >= d_obj - 1e-12
            out["objective_given_family_p"] = c_o / n_o
        else:
            out["objective_given_family_p"] = None
        if n_f <= MAX_ARRANGEMENTS:
            c_f = np.zeros(len(V))
            for g in _arrangements(fam, obj):
                c_f += (ss(proj(obj, g)) - ss(P_obj)) / sst >= d_fam - 1e-12
            out["family_given_objective_p"] = c_f / n_f
        else:
            out["family_given_objective_p"] = None
    out |= {"n_objective_splits": n_split, "n_objective_arrangements_within_family": n_o, "n_family_arrangements_within_objective": n_f}
    return out


def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


def attribution(cfg: Config) -> dict:
    A, OUT, reg, num = cfg.layout.aggregate_a, cfg.layout.aggregate_b, cfg.registry, cfg.numerics
    AI = [m for m in reg.ai if reg[m].architecture]
    OBJ = {m: 0 if reg[m].objective == "point" else 1 for m in AI}
    arch = reg.architecture
    stored = reg.extra.get("orders", {}).get("attribution_families", AI)
    fam_order = [m for m in stored if m in AI] + [m for m in AI if m not in stored]
    FAM = {m: arch[m] for m in fam_order}
    PAIRS = [tuple(p) for p in reg.pairs]
    T = read_json(A / "model_tables.json"); days = T["meta"]["days"]; T = T["tables"]
    Hj = read_json(A / "hmas_tables.json")
    H = {d: {r["model"]: r for r in Hj[d]["rows"]} for d in ("3", "5", "15")}
    E = read_json(A / "event_tables.json")["tables"]
    rng = np.random.default_rng(num.attribution_seed)
    nperm = num.attribution_permutations
    diag = {}
    for d in (3, 5, 10, 15):
        j = days.index(d)
        diag[f"SFI_d{d}"] = {m: T[f"{m}/m000"]["SFI_u500"][j] for m in AI}
        diag[f"SII_d{d}"] = {m: T[f"{m}/m000"]["SII_u500"][j] for m in AI}
        diag[f"leff_d{d}"] = {m: T[f"{m}/m000"]["l_eff_u500"][j] for m in AI}
        diag[f"lndiv_d{d}"] = {m: np.log(T[f"{m}/m000"]["bal_divergence_rel_era5"][j]) for m in AI}
        diag[f"lngeo_d{d}"] = {m: np.log(T[f"{m}/m000"]["bal_geostrophy_rel_era5"][j]) for m in AI}
    for h in (72, 120, 360):
        diag[f"lntw_{h}h"] = {m: np.log(T[f"{m}/m000"][f"bal_snap_{h}_rel_era5"][2]) for m in AI}
    for d in ("3", "5", "15"):
        for c in ("PCS", "EES", "HMAS7"):
            diag[f"{c}_d{d}"] = {m: H[d][m][c] for m in AI}
    diag["ASI"] = {m: T[f"{m}/m000"]["ASI"] for m in AI}
    for s in ("warm", "cold"):
        diag[f"alpha_{s}_d5"] = {m: E[f"{m}/m000"][f"t2m_{s}_all_regions_alpha_obs"][4] for m in AI}
    Bt = read_json(OUT / "beta_tables.json")["tables"]          # forecast-selected tail calibration
    for s in ("warm", "cold"):
        for d in (3, 5, 7):
            diag[f"betafc_{s}_d{d}"] = {m: Bt[m][f"t2m_{s}_beta_fc"][d - 1] for m in AI}
    diag["betafc_wind_d3"] = {m: Bt[m]["wind99_beta_fc"][2] for m in AI}
    n, n_fam = len(AI), len(set(FAM.values()))
    out = {"n_models": len(AI), "objective_groups": OBJ, "families": FAM, "tests": {}, "pairs": {}, "within_family_range": {},
           "chance_share": {"objective": chance_share(2, n), "family": chance_share(n_fam, n)}, "table_diagnostics": TABLE}
    used = {}
    for k, v in diag.items():
        use = [m for m in AI if np.isfinite(v[m])]               # forecasts that have this diagnostic (shorter runs may not)
        vals = [v[m] for m in use]
        so, po = perm(vals, [OBJ[m] for m in use], rng, nperm); sf, pf = perm(vals, [FAM[m] for m in use], rng, nperm)
        out["tests"][k] = {"objective_share": so, "objective_p": po, "family_share": sf, "family_p": pf}
        out["pairs"][k] = {f"{a}->{b}": float(v[b] - v[a]) for a, b in PAIRS}
        out["within_family_range"][k] = {F: [float(min(v[m] for m in use if FAM[m] == F)), float(max(v[m] for m in use if FAM[m] == F))]
                                         for F in sorted({FAM[m] for m in use})}
        out["within_family_range"][k]["all"] = [float(min(vals)), float(max(vals))]
        used[k] = tuple(use)
    # exact and conditional tests, adjusted shares, Holm adjustment over the diagnostics of the paper's table; diagnostics
    # are grouped by the forecasts that have them (all of them in the paper; fewer where a shorter forecast lacks one)
    num_f = lambda x, q: None if x is None else float(x[q])
    for use in dict.fromkeys(used.values()):
        keys = [k for k in diag if used[k] == use]
        if len(use) < 3:
            continue
        ex = exact_tests(np.array([[diag[k][m] for m in use] for k in keys], float), [OBJ[m] for m in use], [FAM[m] for m in use])
        nu, kf = len(use), len({FAM[m] for m in use})
        for q, k in enumerate(keys):
            t = out["tests"][k]
            t["objective_share_adjusted"] = adjusted_share(t["objective_share"], 2, nu)
            t["family_share_adjusted"] = adjusted_share(t["family_share"], kf, nu)
            for name in ("objective_p_exact", "objective_given_family", "objective_given_family_p", "family_given_objective", "family_given_objective_p"):
                t[name] = num_f(ex[name], q)
        if use == tuple(AI):
            out["exact"] = {name: int(ex[name]) for name in ("n_objective_splits", "n_objective_arrangements_within_family", "n_family_arrangements_within_objective")}
    for name, src in (("objective_p_exact", "holm_objective"), ("family_p", "holm_family"), ("family_given_objective_p", "holm_family_given_objective")):
        rows = [k for k in TABLE if k in out["tests"] and out["tests"][k].get(name) is not None and np.isfinite(out["tests"][k][name])]
        if rows:
            for k, a_ in zip(rows, holm([out["tests"][k][name] for k in rows])):
                out["tests"][k][src] = float(a_)
    write_text(OUT / "attribution.json", json.dumps(out, indent=1))
    print(f"attribution.json: {len(diag)} diagnostics x {nperm} permutations")
    return out
