"""The Holistic Model Assessment Score (HMAS) -> aggregate_a/hmas_tables.json and figures_a/table_hmas_day{d}.csv.

HMAS (the paper's headline, "HMAS-7") is the weighted sum of seven components in [0, 1]:
  SFI 0.15, SII 0.15, l_eff 0.10, tau_d 0.10, EES 0.15, PCS 0.15, ASI 0.20.
HMAS-6 keeps the submission's six components and weights (SFI .20, l_eff .15, tau_d .15, EES .15, PCS .15, ASI .20)
with the corrected component definitions, for continuity.

Components (U500 anomalies and SH degrees 1..200 unless stated; date-mean spectra):
  SFI    max(0, 1 - 0.5 <|log10 R|>)
  SII    max(0, 1 - |1 - FI_band|), FI_band = sum C / sum E_a (Bonavita & Geer forecast information)
  l_eff  last degree before R first falls below 0.5, / 300, capped at 1
  tau_d  error-doubling time from a log-linear fit of global Z500 RMSE over 24-120 h, / 48 h, capped at 1
  EES    tail information FI_tail = 1 - alpha_obs of T2M at day 5 (``ees_day``), warm and cold averaged, 21 land
         regions, trend-aware sigma; the same day-5 value at every HMAS day
  PCS    mean over divergence and geostrophy (at the HMAS day) and thermal wind (the snapshot at the HMAS day: 72 h
         for day 3, 120 h for day 5, 360 h for day 15; ``thermal_wind_snapshot_h`` where a day has no snapshot) of
         1 - min(1, R_i / (2 R_i,ERA5)); ERA5 scores 0.5, more balanced scores higher.
         The companion PCS_close = 1 - min(1, |ln(R_i / R_i,ERA5)|) (closeness to ERA5) has its own HMAS variant.
         The hydrostatic residual is excluded (~0 for every field on these levels).
  ASI    max(0, 1 - |gamma| T / ln 2) from the 500 hPa kinetic-energy series, lead 0 excluded
Weight sensitivity: five schemes; Kendall's W over the forecasts; component correlations at day 5 with a bootstrap
over forecasts. No component is renormalised: a missing component makes the score NaN.
"""
from __future__ import annotations

import csv
import io
import json

import numpy as np

from ..config import Config
from ..io.results import read_json, write_text
from ..stats.ranking import kendall_w

COMPONENTS = ["SFI", "SII", "l_eff", "tau_d", "EES", "PCS", "ASI"]
W6 = {"SFI": .20, "l_eff": .15, "tau_d": .15, "EES": .15, "PCS": .15, "ASI": .20}
W7 = {"SFI": .15, "SII": .15, "l_eff": .10, "tau_d": .10, "EES": .15, "PCS": .15, "ASI": .20}
SCHEMES7 = {
    "default": W7,
    "equal": {k: 1 / 7 for k in W7},
    "accuracy": {"SFI": .10, "SII": .25, "l_eff": .05, "tau_d": .25, "EES": .10, "PCS": .10, "ASI": .15},
    "extremes": {"SFI": .10, "SII": .15, "l_eff": .05, "tau_d": .10, "EES": .35, "PCS": .10, "ASI": .15},
    "stability": {"SFI": .10, "SII": .10, "l_eff": .05, "tau_d": .10, "EES": .10, "PCS": .20, "ASI": .35},
}
CSV_COLUMNS = ["rank7", "model", "family", "SFI", "SII", "l_eff", "tau_d", "tau_d_hours", "EES", "PCS", "PCS_close",
               "ASI", "HMAS7", "HMAS6", "rank6", "HMAS7_PCSclose", "rank7_PCSclose"]


def hmas_score(components: dict, weights: dict = W7) -> float:
    """Weighted sum of components (no renormalisation)."""
    return sum(weights[c] * components[c] for c in weights)


def _cap(x, lo=0.0, hi=1.0):
    """x clipped to [lo, hi]; NaN stays NaN (Python's min/max would turn it into a bound)."""
    return float("nan") if not np.isfinite(x) else min(hi, max(lo, x))


def pcs_scores(ratios) -> tuple[float, float]:
    """(PCS, PCS_close) from residual ratios to ERA5 (divergence, geostrophy, thermal wind)."""
    if not np.isfinite(ratios).all():
        return float("nan"), float("nan")
    pcs = float(np.mean([1 - min(1.0, x / 2) for x in ratios]))
    pcs_close = float(np.mean([1 - min(1.0, abs(np.log(x))) for x in ratios]))
    return pcs, pcs_close


def components(model_tables: dict, event_tables: dict, day: int, ees_day: int = 5, tw_snapshot_h: int = 120,
               tw_at_day: bool = True) -> dict:
    """Per prediction object, the seven components at one HMAS day. The thermal-wind residual is archived as snapshots
    (72, 120 and 360 h); with ``tw_at_day`` each HMAS day uses its own snapshot, so that all three residuals of PCS are
    measured at that lead, and ``tw_snapshot_h`` is used where the day has no snapshot."""
    days = model_tables["meta"]["days"]; T = model_tables["tables"]; j = days.index(day)
    E = event_tables["tables"]
    ev_days = event_tables["meta"]["days"]
    d5 = ev_days.index(ees_day)
    rows = {}
    for key, t in T.items():
        if key == "era5":
            continue
        m, obj = key.split("/")
        e = E.get(key)
        if e is None:
            continue
        fi_tail = 0.5 * (e["t2m_warm_all_regions_FI"][d5] + e["t2m_cold_all_regions_FI"][d5])
        tw_key = f"bal_snap_{24 * day}_rel_era5" if tw_at_day and f"bal_snap_{24 * day}_rel_era5" in t else f"bal_snap_{tw_snapshot_h}_rel_era5"
        ratios = [t["bal_divergence_rel_era5"][j], t["bal_geostrophy_rel_era5"][j], t[tw_key][2]]
        pcs, pcs_close = pcs_scores(ratios)
        rows[key] = {"model": m, "object": obj, "family": t["family"],
                     "SFI": t["SFI_u500"][j], "SII": t["SII_u500"][j], "l_eff": t["l_eff_u500"][j],
                     "tau_d": _cap(t["tau_d_hours"] / 48.0, -np.inf), "tau_d_hours": t["tau_d_hours"],
                     "EES": _cap(fi_tail), "PCS": pcs, "PCS_close": pcs_close, "ASI": t["ASI"]}
    return rows


def hmas_tables(cfg: Config) -> dict:
    A, FA = cfg.layout.aggregate_a, cfg.layout.figures_a
    MT, ET = read_json(A / "model_tables.json"), read_json(A / "event_tables.json")
    comp = lambda day: components(MT, ET, day, cfg.composite.ees_day, cfg.composite.thermal_wind_snapshot_h,
                                  cfg.composite.thermal_wind_at_hmas_day)
    out_all, log = {}, []
    for day in cfg.registry.hmas_days:
        C = comp(day)
        keys = [k for k in C if k.endswith("/m000")]
        for k in keys:
            C[k]["HMAS6"] = sum(W6[c] * C[k][c] for c in W6)
            C[k]["HMAS7"] = sum(W7[c] * C[k][c] for c in W7)
        for k in keys:
            C[k]["HMAS7_PCSclose"] = sum(W7[c] * (C[k]["PCS_close"] if c == "PCS" else C[k][c]) for c in W7)
        # ranks: forecasts without a score at this day (shorter runs) come last and get no rank
        nan_last = lambda q: (lambda k: (not np.isfinite(C[k][q]), -C[k][q] if np.isfinite(C[k][q]) else 0.0))
        rkc = sorted(keys, key=nan_last("HMAS7_PCSclose"))
        for r, k in enumerate(rkc): C[k]["rank7_PCSclose"] = r + 1 if np.isfinite(C[k]["HMAS7_PCSclose"]) else None
        rk6 = sorted(keys, key=nan_last("HMAS6")); rk7 = sorted(keys, key=nan_last("HMAS7"))
        for r, k in enumerate(rk6): C[k]["rank6"] = r + 1 if np.isfinite(C[k]["HMAS6"]) else None
        for r, k in enumerate(rk7): C[k]["rank7"] = r + 1 if np.isfinite(C[k]["HMAS7"]) else None
        # weight sensitivity over the five schemes (HMAS-7), over the forecasts with a score
        scored = [k for k in keys if np.isfinite(C[k]["HMAS7"])]
        ranks = []
        for name, w in SCHEMES7.items():
            sc = np.array([sum(w[c] * C[k][c] for c in w) for k in scored])
            order = np.argsort(-sc); r = np.empty(len(scored)); r[order] = np.arange(1, len(scored) + 1); ranks.append(r)
        W = kendall_w(np.array(ranks)) if len(scored) > 1 else float("nan")
        for k in keys:
            vals = [sum(w[c] * C[k][c] for c in w) for w in SCHEMES7.values()]
            C[k]["HMAS7_scheme_min"], C[k]["HMAS7_scheme_max"] = (float(min(vals)), float(max(vals))) if np.isfinite(vals).all() else (float("nan"), float("nan"))
        for q, (name, w) in enumerate(SCHEMES7.items()):
            for k in keys:
                C[k][f"rank_{name}"] = int(ranks[q][scored.index(k)]) if k in scored else None
        out_all[day] = {"kendall_W_HMAS7": W, "rows": [C[k] for k in rk7]}
        buf = io.StringIO(newline="")
        wr = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, extrasaction="ignore"); wr.writeheader()
        for k in rk7:
            wr.writerow({c: (round(C[k][c], 3) if isinstance(C[k][c], float) else C[k][c]) for c in CSV_COLUMNS})
        write_text(FA / f"table_hmas_day{day}.csv", buf.getvalue())
        log.append(f"day {day}: Kendall's W (HMAS-7, 5 weight schemes) = {W:.3f}")
    # component cross-correlation at day 5 across the forecasts, with a bootstrap over forecasts for SFI-PCS
    C = comp(5); keys = [k for k in C if k.endswith("/m000")]
    M = np.array([[C[k][c] for c in COMPONENTS] for k in keys])
    corr = np.corrcoef(M.T)
    rng = np.random.default_rng(5); boots = []
    for _ in range(4000):
        ix = rng.integers(0, len(keys), len(keys)); boots.append(np.corrcoef(M[ix].T)[0, COMPONENTS.index("PCS")])
    ci = np.nanpercentile(boots, [5, 95])
    out_all["corr_day5"] = {"components": COMPONENTS, "matrix": corr.tolist(), "SFI_PCS_ci90_over_models": ci.tolist()}
    write_text(A / "hmas_tables.json", json.dumps(out_all, default=float, indent=1))
    print("\n".join(log))
    return out_all
