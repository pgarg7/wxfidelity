"""Apply PROTOCOL.md to the screening outputs and propose 30 initialization dates.

Strata and rules are as in PROTOCOL.md:
  - cyclones: IBTrACS peak >= 120 kt; >= 4 basins; <= 3 per basin; start = 00 UTC,
    5 days before peak (floored); greedy by peak intensity.
  - heat/cold: top regional daily-mean exceedance area (trend-aware); >= 30 days
    between selected events of the same kind; <= 2 per region; start = 00 UTC,
    3 days before peak day.
  - rain: CMORPH >= 100 mm/day over >= 10,000 km2 land; rank by area; prefer non-TC
    events. Start = 3 days before event day. Must verify by 2026-05-31.
  - wind: ERA5 10 m wind >= 25 m/s, 60S-60N, outside Greenland and Antarctica.
    Recorded as a secondary label only: almost no non-TC events qualify.
  - all starts: 2024-01-01 .. 2026-06-15, >= 7 days apart.
  - routine: 15th of a month, chosen to balance seasons 8/7/8/7 overall and to
    spread years; skips months already used.

Any start date gets every label whose event falls inside its 15-day window, so
cyclone and rain coverage is reported for the whole list, not just the date's
primary stratum.

Copied verbatim from the revision's screening/select_dates.py; only paths (set by configure), imports and the entry point differ.
"""
from __future__ import annotations

import csv
import json
import statistics as st
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

FIRST, LAST = date(2024, 1, 1), date(2026, 6, 15)
RAIN_LAST_VERIFY = date(2026, 5, 31)
SPACING = 7
N_TOTAL = 30
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
SEASON_TARGET = {"DJF": 8, "MAM": 7, "JJA": 8, "SON": 7}
# Amendment 1 (2026-10-10, before any 2024-2026 forecast was run): routine dates must not
# repeat a start date already used by the original 30-date study or its extensions.
PRIOR_STUDY_DATES = set()           # set by configure() from the registry ([screening] prior_study_dates)


def cyclones():
    rows = csv.reader(open(IBTRACS))
    hdr = next(rows)
    next(rows)
    ix = {h: i for i, h in enumerate(hdr)}
    storms = defaultdict(list)
    for r in rows:
        if r[ix["ISO_TIME"]][:4] in ("2024", "2025", "2026"):
            storms[r[ix["SID"]]].append(r)
    out = []
    for sid, rs in storms.items():
        best = None
        for r in rs:
            w = (r[ix["USA_WIND"]].strip() or r[ix["WMO_WIND"]].strip())
            try:
                w = float(w)
            except ValueError:
                continue
            if best is None or w > best[0]:
                p = r[ix["USA_PRES"]].strip() or r[ix["WMO_PRES"]].strip()
                best = (w, p, datetime.fromisoformat(r[ix["ISO_TIME"]]), r)
        if not best or best[0] < 120:
            continue
        first = datetime.fromisoformat(rs[0][ix["ISO_TIME"]])
        last = datetime.fromisoformat(rs[-1][ix["ISO_TIME"]])
        start = (best[2] - timedelta(days=5)).date()
        out.append({"sid": sid, "name": rs[0][ix["NAME"]], "basin": best[3][ix["BASIN"]],
                    "peak_kt": best[0], "min_hpa": best[1], "peak_time": best[2].isoformat(),
                    "first_obs": first.isoformat(), "last_obs": last.isoformat(),
                    "start": start, "storm_exists_at_start": first.date() <= start,
                    "days_observed_after_start": (last.date() - start).days})
    return sorted(out, key=lambda s: -s["peak_kt"])


def temperature_events():
    daily = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(OUT_DIR / "temperature_area_timeseries.csv")):
        d = r["time"][:10]
        k = (r["region"], d)
        daily[k]["heat"].append(float(r["heat_area"]))
        daily[k]["cold"].append(float(r["cold_area"]))
        daily[k]["zmax"].append(float(r["z_max"]))
        daily[k]["zmin"].append(float(r["z_min"]))
    ev = []
    for (reg, d), v in daily.items():
        ev.append({"region": reg, "day": date.fromisoformat(d),
                   "heat": st.mean(v["heat"]), "cold": st.mean(v["cold"]),
                   "zmax": max(v["zmax"]), "zmin": min(v["zmin"])})
    return ev


def rain_events():
    out = []
    for r in csv.DictReader(open(OUT_DIR / "rain_events.csv")):
        out.append({"day": date.fromisoformat(r["day"]), "area": float(r["area_km2"]),
                    "peak": float(r["peak"]), "lat": float(r["lat"]), "lon": float(r["lon"]),
                    "tc": r["tc_related"] == "True", "storm": r["nearest_storm"]})
    return out


def ok_spacing(start, chosen):
    return all(abs((start - c["start"]).days) >= SPACING for c in chosen)


def in_window(start):
    return FIRST <= start <= LAST


def main():
    chosen = []

    # 1. Cyclones: 8 storms. First pass takes the most intense storm in each basin,
    #    so at least four basins are represented. Second pass fills to 8 by intensity,
    #    with at most 3 per basin. The storm must already exist at the start date
    #    (preferred when ranking) and keep at least 5 days of observations after it.
    tcs = [s for s in cyclones() if in_window(s["start"]) and s["days_observed_after_start"] >= 5]
    order = sorted(tcs, key=lambda s: (not s["storm_exists_at_start"], -s["peak_kt"]))
    per_basin = defaultdict(int)

    def take(s):
        per_basin[s["basin"]] += 1
        chosen.append({"start": s["start"], "stratum": "tropical_cyclone",
                       "event": f"{s['name']} ({s['basin']}, {int(s['peak_kt'])} kt, {s['min_hpa']} hPa)",
                       "event_peak": s["peak_time"], "detail": s})

    for basin in sorted({s["basin"] for s in order}):
        for s in order:
            if s["basin"] == basin and ok_spacing(s["start"], chosen):
                take(s)
                break
    for s in order:
        if len([c for c in chosen if c["stratum"] == "tropical_cyclone"]) >= 8:
            break
        if s["sid"] in {c["detail"]["sid"] for c in chosen if "detail" in c}:
            continue
        if per_basin[s["basin"]] >= 3 or not ok_spacing(s["start"], chosen):
            continue
        take(s)
    basins = sorted({c["detail"]["basin"] for c in chosen})
    assert len(basins) >= 4, basins

    # 2. Temperature: 3 heat + 3 cold
    ev = temperature_events()
    for kind in ("heat", "cold"):
        per_region = defaultdict(int)
        picked = []
        for e in sorted(ev, key=lambda e: -e[kind]):
            if len(picked) == 3:
                break
            start = e["day"] - timedelta(days=3)
            if not in_window(start) or per_region[e["region"]] >= 2:
                continue
            if any(abs((e["day"] - p["peak_day"]).days) < 30 for p in picked):
                continue
            if not ok_spacing(start, chosen):
                continue
            per_region[e["region"]] += 1
            rec = {"start": start, "stratum": f"{kind}_extreme", "peak_day": e["day"],
                   "event": f"{e['region']} {kind}: {100 * e[kind]:.0f}% of region beyond 2 sigma, "
                            f"extreme z {e['zmax'] if kind == 'heat' else e['zmin']:+.1f}",
                   "event_peak": str(e["day"])}
            picked.append(rec)
            chosen.append(rec)

    # 3. Rain: add up to 4, preferring events no existing date already covers
    rain = [r for r in rain_events() if r["day"] <= RAIN_LAST_VERIFY]
    def covered(day):
        return any(c["start"] <= day <= c["start"] + timedelta(days=10) for c in chosen)
    added = 0
    for r in sorted(rain, key=lambda r: (r["tc"], -r["area"])):
        if added == 4:
            break
        start = r["day"] - timedelta(days=3)
        if covered(r["day"]) or not in_window(start) or not ok_spacing(start, chosen):
            continue
        chosen.append({"start": start, "stratum": "heavy_rain",
                       "event": f"{r['area'] / 1e3:.0f}k km2 >=100 mm/day, peak {r['peak']:.0f} mm at "
                                f"{r['lat']:.1f},{r['lon']:.1f}" + (f" ({r['storm']})" if r["tc"] else " (non-TC)"),
                       "event_peak": str(r["day"])})
        added += 1

    # 4. Routine: fill to 30 with the 15th of months, balancing seasons and years
    counts = defaultdict(int)
    for c in chosen:
        counts[SEASON[c["start"].month]] += 1
    used_months = {(c["start"].year, c["start"].month) for c in chosen}
    candidates = []
    y, m = 2024, 1
    while (y, m) <= (2026, 6):
        d = date(y, m, 15)
        if in_window(d) and (y, m) not in used_months and d not in PRIOR_STUDY_DATES:
            candidates.append(d)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    while len(chosen) < N_TOTAL:
        need = {s: SEASON_TARGET[s] - counts[s] for s in SEASON_TARGET}
        years = defaultdict(int)
        for c in chosen:
            years[c["start"].year] += 1
        options = [d for d in candidates if ok_spacing(d, chosen)]
        if not options:
            raise SystemExit("ran out of routine candidates")
        best = max(options, key=lambda d: (need[SEASON[d.month]], -years[d.year], -d.toordinal() % 97))
        chosen.append({"start": best, "stratum": "routine", "event": "", "event_peak": ""})
        counts[SEASON[best.month]] += 1
        candidates.remove(best)

    # Label every date with all events inside its 0-10 day window
    tcs_all = cyclones()
    for c in chosen:
        s = c["start"]
        lab = set()
        for t in tcs_all:
            first, last = date.fromisoformat(t["first_obs"][:10]), date.fromisoformat(t["last_obs"][:10])
            if first <= s + timedelta(days=10) and last >= s:
                lab.add(f"TC {t['name']}")
        for r in rain:
            if s <= r["day"] <= s + timedelta(days=10) and r["area"] >= 50_000:
                lab.add("heavy rain" + (" (TC)" if r["tc"] else ""))
        for e in ev:
            if s <= e["day"] <= s + timedelta(days=10):
                if e["heat"] >= 0.30:
                    lab.add(f"heat {e['region']}")
                if e["cold"] >= 0.30:
                    lab.add(f"cold {e['region']}")
        c["also_covers"] = sorted(lab)
        c["season"] = SEASON[s.month]

    chosen.sort(key=lambda c: c["start"])
    out = [{"init_time": f"{c['start']}T00:00:00Z", "season": c["season"], "stratum": c["stratum"],
            "event": c["event"], "event_peak": c["event_peak"], "also_covers": c["also_covers"]}
           for c in chosen]
    (OUT_DIR / "proposed_dates.json").write_text(json.dumps(out, indent=1))
    seasons = defaultdict(int)
    for c in chosen:
        seasons[c["season"]] += 1
    gaps = sorted((b["start"] - a["start"]).days for a, b in zip(chosen, chosen[1:]))
    print(json.dumps({"n": len(chosen), "seasons": seasons, "min_gap_days": gaps[0],
                      "strata": {k: sum(c["stratum"] == k for c in chosen)
                                 for k in sorted({c["stratum"] for c in chosen})}}, indent=1))
    for c in chosen:
        print(f"{c['start']}  {c['season']}  {c['stratum']:16s} {c['event'][:80]}")


if __name__ == "__main__":
    main()


IBTRACS = OUT_DIR = None


def configure(cfg):
    global IBTRACS, OUT_DIR
    IBTRACS = Path(cfg.paths.reference) / "ibtracs.csv"
    OUT_DIR = Path(cfg.layout.results) / "screening"
    PRIOR_STUDY_DATES.clear()
    PRIOR_STUDY_DATES.update(date.fromisoformat(d) for d in cfg.registry.extra.get("screening", {}).get("prior_study_dates", []))
