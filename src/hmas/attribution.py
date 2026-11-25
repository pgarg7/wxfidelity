"""Objective-versus-architecture attribution of between-forecast variance -> aggregate_b/attribution.json.

For each diagnostic, the share of between-forecast variance across the 13 AI models explained by (i) the training
objective (point-estimate vs distributional, 2 groups) and (ii) the architecture family (graph, transformer, spherical
operator, latent; 4 groups), as the between-group sum of squares over the total (eta^2). Significance by permutation
of the group labels (20000 permutations; exact under exchangeability of models). Also the within-pair change for the
four matched pairs, and the range of each diagnostic within each architecture family.

All permutations are drawn from one random stream (seed 20261028) in the order of the diagnostics below, as in the
paper, so the p-values depend on that order; keep it to reproduce them.
"""
from __future__ import annotations

import json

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
    out = {"n_models": len(AI), "objective_groups": OBJ, "families": FAM, "tests": {}, "pairs": {}, "within_family_range": {}}
    for k, v in diag.items():
        use = [m for m in AI if np.isfinite(v[m])]               # forecasts that have this diagnostic (shorter runs may not)
        vals = [v[m] for m in use]
        so, po = perm(vals, [OBJ[m] for m in use], rng, nperm); sf, pf = perm(vals, [FAM[m] for m in use], rng, nperm)
        out["tests"][k] = {"objective_share": so, "objective_p": po, "family_share": sf, "family_p": pf}
        out["pairs"][k] = {f"{a}->{b}": float(v[b] - v[a]) for a, b in PAIRS}
        out["within_family_range"][k] = {F: [float(min(v[m] for m in use if FAM[m] == F)), float(max(v[m] for m in use if FAM[m] == F))]
                                         for F in sorted({FAM[m] for m in use})}
        out["within_family_range"][k]["all"] = [float(min(vals)), float(max(vals))]
    write_text(OUT / "attribution.json", json.dumps(out, indent=1))
    print(f"attribution.json: {len(diag)} diagnostics x {nperm} permutations")
    return out
