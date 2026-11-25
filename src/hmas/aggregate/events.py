"""Extremes tables from the events records -> aggregate_a/event_tables.json.

Temperature tails: pooled over dates and the 21 regions (and, separately, global land), per lead day and tail:
  FI_tail   = sum(w a f) / sum(w a^2)   on the observed tail a >= 2 (uncentred, as alpha is fitted through 0)
  alpha_obs = 1 - FI_tail               (exact identity for the through-origin slope of error on observed exceedance)
  beta      = sum(w a f) / sum(w f^2)   (observation-selected; the forecast-selected beta_tail is in beta_tables.json)
  the binned alpha from 0.5-sigma bins of mean error (through origin, bin centres 0.75-3.75 sigma), and the same with an
  intercept, to separate offset from slope; out-of-record points beyond the local 1990-2023 record.
Wind tails: FI and beta on the regional ERA5 99th-percentile set. Rainfall: FSS per threshold, window and day, and
frequency bias. Uncertainty: paired moving-block bootstrap over start dates (block 3).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import Config
from ..io.results import write_text
from ..stats.resampling import block_bootstrap_indices, ci90

DAYS = list(range(1, 11))
BIN_CENTRES = np.append(np.arange(0.25, 6.0, 0.5), 6.25)   # 13 bins as written by the events stage (last bin is ">= 6")


def _load(p):
    with np.load(p) as z:
        return {k.replace("__", "/"): z[k] for k in z.files if k != "meta"}


def event_tables(cfg: Config) -> dict:
    E, OUT = cfg.layout.events_a_files, cfg.layout.aggregate_a
    MODELS, FAMILY, num = cfg.registry.forecasts, cfg.registry.family, cfg.numerics
    boot_ix = lambda n: block_bootstrap_indices(n, num.bootstrap_resamples, num.bootstrap_block, num.bootstrap_seed)
    inits = sorted({p.name.split("_")[1] for p in Path(E).glob("gfs_*.npz")})
    tab = {}
    for m in MODELS:
        per_date = []
        for i in inits:
            fs = sorted(p for p in Path(E).glob(f"{m}_{i}_m*.npz") if not p.name.endswith(".partial.npz"))
            recs = [_load(f) for f in fs]
            per_date.append({"m000": recs[0], "all": recs})
        for obj in ("m000", "pooled"):
            if obj == "pooled" and all(len(x["all"]) == 1 for x in per_date):
                continue
            dates = [k for k, x in enumerate(per_date) if obj == "m000" or len(x["all"]) > 1]
            boot = boot_ix(len(dates))

            def summed(key):
                """per-date arrays (summed over members for 'pooled', which weights members equally)."""
                out = []
                for k in dates:
                    rs = [per_date[k]["m000"]] if obj == "m000" else per_date[k]["all"]
                    xs = [r[key] for r in rs if key in r]
                    out.append(np.sum(xs, axis=0) if xs else None)
                return out
            t = {"model": m, "family": FAMILY[m], "object": obj, "n_dates": len(dates)}
            regions = sorted({k.split("/")[2] for k in per_date[0]["m000"] if k.startswith("t2m_tail2/")})
            for sign in ("warm", "cold"):
                for scope in ("all_regions", "global_land"):
                    regs = [r for r in regions if r != "global_land"] if scope == "all_regions" else ["global_land"]
                    fi, beta, alpha_bin, alpha_icpt, offset, n = [], [], [], [], [], []
                    fi_b = []
                    for d in DAYS:
                        S = [sum(x for x in (summed(f"t2m_tail2/{sign}/{r}/d{d}")[k] for r in regs) if x is not None) for k in range(len(dates))]
                        S = np.array([s if isinstance(s, np.ndarray) else np.zeros(7) for s in S])
                        tot = S.sum(0)
                        fi.append(tot[5] / tot[3]); beta.append(tot[5] / tot[4]); n.append(tot[6])
                        fi_b.append(ci90(np.array([S[b].sum(0)[5] / S[b].sum(0)[3] for b in boot])))
                        B = [sum(x for x in (summed(f"t2m_bins/{sign}/{r}/d{d}")[k] for r in regs) if x is not None) for k in range(len(dates))]
                        B = [b for b in B if isinstance(b, np.ndarray)]
                        B = np.sum(B, axis=0) if B else np.zeros((2, len(BIN_CENTRES)))   # no records at this day
                        with np.errstate(invalid="ignore", divide="ignore"):
                            mean_err = B[0] / B[1]
                        sel = (BIN_CENTRES >= 0.75) & (BIN_CENTRES <= 3.75) & (B[1] > 0)
                        x, y = BIN_CENTRES[sel], mean_err[sel]
                        alpha_bin.append(float(-(x * y).sum() / (x * x).sum()) if sel.sum() >= 3 else np.nan)
                        if sel.sum() >= 3:
                            sl, ic = np.polyfit(x, y, 1); alpha_icpt.append(float(-sl)); offset.append(float(ic))
                        else:
                            alpha_icpt.append(np.nan); offset.append(np.nan)
                    key = f"t2m_{sign}_{scope}"
                    t[f"{key}_FI"] = fi; t[f"{key}_alpha_obs"] = list(1 - np.array(fi)); t[f"{key}_beta"] = beta
                    t[f"{key}_FI_ci"] = np.array(fi_b).tolist(); t[f"{key}_n"] = n
                    t[f"{key}_alpha_binned"] = alpha_bin; t[f"{key}_alpha_with_intercept"] = alpha_icpt; t[f"{key}_offset"] = offset
                # out-of-record: regional pooled
                rec = []
                for d in DAYS:
                    S = np.zeros(4)
                    for r in [r for r in regions if r != "global_land"]:
                        for k in range(len(dates)):
                            x = summed(f"t2m_record/{sign}/{r}/d{d}")[k]
                            if x is not None: S += x
                    rec.append([S[3], S[1] / S[0] if S[0] else np.nan, S[2] / S[0] if S[0] else np.nan])
                t[f"t2m_{sign}_record"] = rec       # [n points, mean exceedance K, mean signed error K (in the extreme direction)]
            # wind tails, pooled over regions
            wf, wb = [], []
            for d in DAYS:
                S = np.zeros(8)
                for k in range(len(dates)):
                    for key in [kk for kk in per_date[dates[k]]["m000"] if kk.startswith("wind_tail99/") and kk.endswith(f"/d{d}")]:
                        x = summed(key)[k]
                        if x is not None: S[:7] += x[:7]
                wf.append(S[5] / S[3]); wb.append(S[5] / S[4])
            t["wind99_FI"] = wf; t["wind99_beta"] = wb; t["wind99_alpha_obs"] = list(1 - np.array(wf))
            # rainfall
            if any(k.startswith("rain_fss/") for k in per_date[0]["m000"]):
                for thr in (50, 100):
                    for w in (1, 5, 11, 21):
                        fss = []
                        for d in DAYS:
                            S = np.zeros(3)
                            for k in range(len(dates)):
                                x = summed(f"rain_fss/{thr}/w{w}/d{d}")[k]
                                if x is not None: S += x
                            fss.append(1 - S[0] / (S[1] + S[2]) if (S[1] + S[2]) > 0 else np.nan)
                        t[f"rain_fss_{thr}_w{w}"] = fss
                    fb = []
                    for d in DAYS:
                        S = np.zeros(3)
                        for k in range(len(dates)):
                            x = summed(f"rain_freq/{thr}/d{d}")[k]
                            if x is not None: S += x
                        fb.append(S[0] / S[1] if S[1] else np.nan)
                    t[f"rain_freq_bias_{thr}"] = fb
            tab[f"{m}/{obj}"] = t
    out = {"meta": {"inits": inits, "days": DAYS}, "tables": tab}
    write_text(OUT / "event_tables.json", json.dumps(out, default=float))
    print(f"aggregated {len(tab)} event tables -> {OUT / 'event_tables.json'}")
    return out
