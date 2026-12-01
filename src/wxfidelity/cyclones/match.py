"""Match detected tracks to IBTrACS (genesis protocol, Step 3) -> genesis_a/{scores_headline,sens_*}/.

Writes one row per (forecast file, IBTrACS genesis event) and one row per false alarm, to CSV, plus a per-file summary.
Genesis events: IBTrACS storms whose first record is 6-216 h after the start (seasons >= 2023, spur tracks excluded).
Storms already present at the start are matched first (a track starting at lead <= 12 h within 300 km). A genesis hit
is the first node within ``dist`` km and +/- ``win`` h of genesis (cost km + 10 |dh|, greedy, one-to-one), or, by the
protocol's Amendment 1, >= 3 forecast nodes within 300 km of the contemporaneous best track in the storm's first 72 h.
Unmatched tracks are false alarms. The wind sensitivity can only be stricter than the 10 m/s used at detection.
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
from pathlib import Path

import numpy as np

from ..config import Config
from ..io.results import write_text
from .geometry import KM_PER_DEG, gcd_deg

# setting -> (output folder, matching arguments)
SETTINGS = {
    "headline": ("scores_headline", dict(dist=500.0, win=72.0, wind=None)),
    "d300": ("sens_d300", dict(dist=300.0, win=72.0, wind=None)),
    "d800": ("sens_d800", dict(dist=800.0, win=72.0, wind=None)),
    "w48": ("sens_w48", dict(dist=500.0, win=48.0, wind=None)),
    "w96": ("sens_w96", dict(dist=500.0, win=96.0, wind=None)),
    "v12": ("sens_v12", dict(dist=500.0, win=72.0, wind=12.0)),
}
LABELS = {"headline": "500 km, ±72 h, 10 m/s", "d300": "300 km", "d800": "800 km", "w48": "±48 h", "w96": "±96 h", "v12": "12 m/s"}


def load_ibtracs(path):
    """Storms of seasons >= 2023 from an IBTrACS CSV (two header rows), 6-hourly synoptic times only."""
    storms = {}
    with open(path) as fh:
        r = csv.reader(fh); h = next(r); next(r)
        ix = {k: h.index(k) for k in ["SID", "SEASON", "BASIN", "NAME", "ISO_TIME", "LAT", "LON", "USA_WIND", "WMO_WIND", "USA_PRES", "WMO_PRES", "TRACK_TYPE"]}
        for row in r:
            if int(row[ix["SEASON"]]) < 2023 or row[ix["TRACK_TYPE"]].endswith("_spur"):
                continue
            t = row[ix["ISO_TIME"]]
            if not t.endswith(("00:00:00", "06:00:00", "12:00:00", "18:00:00")):
                continue
            s = storms.setdefault(row[ix["SID"]], {"sid": row[ix["SID"]], "name": row[ix["NAME"]], "basin": row[ix["BASIN"]],
                                                   "track_type": row[ix["TRACK_TYPE"]], "pts": []})
            w = row[ix["USA_WIND"]].strip() or row[ix["WMO_WIND"]].strip()
            p = row[ix["USA_PRES"]].strip() or row[ix["WMO_PRES"]].strip()
            s["pts"].append((dt.datetime.strptime(t, "%Y-%m-%d %H:%M:%S"), float(row[ix["LAT"]]), float(row[ix["LON"]]) % 360,
                             float(w) if w else np.nan, float(p) if p else np.nan))
    for s in storms.values():
        s["pts"].sort()
        s["genesis"] = s["pts"][0]
        s["peak_kt"] = np.nanmax([x[3] for x in s["pts"]]) if any(np.isfinite(x[3]) for x in s["pts"]) else np.nan
        s["min_pres"] = np.nanmin([x[4] for x in s["pts"]]) if any(np.isfinite(x[4]) for x in s["pts"]) else np.nan
    return storms


def wind_filter(tracks, wind_min):
    """Sensitivity: keep tracks with >= 10 nodes (or all nodes if truncated) at or above wind_min. Only stricter
    thresholds than the 10 m/s used at detection are possible, because weaker tracks were not retained."""
    out = []
    for t in tracks:
        need = min(10, len(t["nodes"])) if t["truncated"] else 10
        if sum(n["wind"] >= wind_min for n in t["nodes"]) >= need:
            out.append(t)
    return out


def score_file(path, storms, dist_km=500.0, win_h=72.0, exist_km=300.0, wind_min=None):
    path = Path(path)
    d = json.load(open(path))
    init = dt.datetime.strptime(path.name.split("_")[1], "%Y%m%dT%H%M%SZ")
    tracks = d["tracks"] if wind_min is None else wind_filter(d["tracks"], wind_min)
    # genesis events up to 216 h, or 24 h before a shorter forecast ends (the 240 h detection window minus 24 h)
    reach = max((int(h) for h in d.get("n_nodes", {})), default=240)
    max_lag = min(216, reach - 24)
    events, existing = [], []
    for s in storms.values():
        g = s["genesis"][0]
        lag = (g - init).total_seconds() / 3600
        if 6 <= lag <= max_lag:
            events.append((s, lag))
        elif lag < 6 and any(p[0] == init for p in s["pts"]):
            existing.append(s)
    starts = [(ti, t["nodes"][0]) for ti, t in enumerate(tracks)]
    # existing storms: tracks starting within 300 km of the lead-0 IBTrACS position (and starting at lead <= 12 h)
    used = set()
    for s in existing:
        p0 = [p for p in s["pts"] if p[0] == init][0]
        for ti, n in starts:
            if ti not in used and n["lead"] <= 12 and gcd_deg(p0[1], p0[2], n["lat"], n["lon"]) * KM_PER_DEG <= exist_km:
                used.add(ti); break
    rows = []
    cand = []
    for ei, (s, lag) in enumerate(events):
        g = s["genesis"]
        for ti, n in starts:
            if ti in used:
                continue
            dkm = gcd_deg(g[1], g[2], n["lat"], n["lon"]) * KM_PER_DEG
            dh = n["lead"] - lag
            if dkm <= dist_km and abs(dh) <= win_h:
                cand.append((dkm + 10 * abs(dh), ei, ti, dkm, dh))
    match = {}
    for cost, ei, ti, dkm, dh in sorted(cand):
        if ei in match or ti in used:
            continue
        match[ei] = (ti, dkm, dh, "genesis"); used.add(ti)
    # Amendment 1: track-overlap rule. >= 3 forecast nodes within 300 km of the contemporaneous best-track position
    # during the first 72 h after IBTrACS genesis; errors measured at the first coincident node.
    for ei, (s, lag) in enumerate(events):
        if ei in match:
            continue
        g0 = s["genesis"][0]
        obs = {int(round((p[0] - init).total_seconds() / 3600)): p for p in s["pts"] if 0 <= (p[0] - g0).total_seconds() / 3600 <= 72}
        best = None
        for ti, t in enumerate(tracks):
            if ti in used:
                continue
            hits = [(n, obs[n["lead"]]) for n in t["nodes"] if n["lead"] in obs
                    and gcd_deg(obs[n["lead"]][1], obs[n["lead"]][2], n["lat"], n["lon"]) * KM_PER_DEG <= 300.0]
            if len(hits) >= 3 and (best is None or len(hits) > best[0]):
                n, p = hits[0]
                best = (len(hits), ti, gcd_deg(p[1], p[2], n["lat"], n["lon"]) * KM_PER_DEG, n["lead"] - lag)
        if best is not None:
            match[ei] = (best[1], best[2], best[3], "overlap"); used.add(best[1])
    for ei, (s, lag) in enumerate(events):
        r = {"file": path.stem, "sid": s["sid"], "name": s["name"], "basin": s["basin"], "track_type": s["track_type"],
             "genesis_lag_h": lag, "obs_peak_kt": s["peak_kt"], "obs_min_pres": s["min_pres"], "hit": ei in match}
        if ei in match:
            ti, dkm, dh, how = match[ei]; t = tracks[ti]
            r.update(pos_err_km=dkm, time_err_h=dh, fc_min_msl=t["min_msl_hPa"], fc_max_wind=t["max_wind"], match=how)
        rows.append(r)
    false_alarms = [{"file": path.stem, "start_lead": tracks[ti]["start_lead"], "lat": tracks[ti]["nodes"][0]["lat"],
                     "lon": tracks[ti]["nodes"][0]["lon"], "min_msl": tracks[ti]["min_msl_hPa"], "max_wind": tracks[ti]["max_wind"]}
                    for ti, _ in starts if ti not in used]
    return rows, false_alarms, len(existing), len(tracks)


def _csv_text(data):
    keys = sorted({k for d in data for k in d})
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=keys); w.writeheader(); w.writerows(data)
    return buf.getvalue()


def score_setting(cfg: Config, setting: str = "headline", storms=None, glob: str = "*.json",
                  dist: float | None = None, win: float | None = None, wind: float | None = None, out=None) -> Path:
    """Score every track file under one setting of SETTINGS (or explicit dist/win/wind); returns the output folder."""
    folder, args = SETTINGS[setting] if setting in SETTINGS else (setting, dict(dist=500.0, win=72.0, wind=None))
    dist = args["dist"] if dist is None else dist
    win = args["win"] if win is None else win
    wind = args["wind"] if wind is None else wind
    storms = storms if storms is not None else load_ibtracs(cfg.paths.reference / "ibtracs.csv")
    allrows, allfa, meta = [], [], []
    cohort = set(cfg.registry.forecasts) | {"era5"}            # tracks of forecasts outside the registry are left out
    for p in sorted(Path(cfg.layout.genesis_tracks).glob(glob)):
        if p.name.split("_")[0] not in cohort:
            continue
        rows, fa, n_exist, n_tr = score_file(p, storms, dist, win, wind_min=wind)
        allrows += rows; allfa += fa; meta.append({"file": p.stem, "n_events": len(rows), "n_hits": sum(r["hit"] for r in rows),
                                                    "n_false_alarms": len(fa), "n_existing": n_exist, "n_tracks": n_tr})
    outdir = Path(out) if out else cfg.layout.genesis / folder
    for name, data in (("events.csv", allrows), ("false_alarms.csv", allfa), ("per_file.csv", meta)):
        if data:
            write_text(outdir / name, _csv_text(data))
    print(f"{setting}: {len(meta)} files, {len(allrows)} event rows, {sum(r['hit'] for r in allrows)} hits, {len(allfa)} false alarms -> {outdir}")
    return outdir
