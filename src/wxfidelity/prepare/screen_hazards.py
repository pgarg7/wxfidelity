"""Screen 2024-01-01 .. 2026-05-31 for extreme rain (CMORPH) and extreme wind (ERA5).

Rain: daily CMORPH ADJ totals (mm/day, 60S-60N). For each day, find connected
land areas with at least 100 mm/day, and record their area (km2), centre and
peak total.

Wind: daily maximum of ERA5 10 m wind speed over the four 6-hourly times.
Record land and near-coast areas with at least 25 m/s.

Both lists are flagged when they lie within 600 km of an IBTrACS storm centre on
that day, so tropical-cyclone hazards can be told apart from other hazards.

Outputs: out/rain_events.csv and out/wind_events.csv.

Copied verbatim from the revision's screening/screen_hazards.py; only paths (set by configure), imports and the entry point differ.
"""
from __future__ import annotations

import csv
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import netCDF4 as nc
import numpy as np
from scipy import ndimage

from . import reference as br

R_EARTH = 6371.0


def storms_by_day():
    rows = csv.reader(open(IBTRACS))
    hdr = next(rows)
    next(rows)
    ix = {h: i for i, h in enumerate(hdr)}
    out = {}
    for r in rows:
        t = r[ix["ISO_TIME"]]
        if not t.startswith(("2024", "2025", "2026")):
            continue
        try:
            la, lo = float(r[ix["LAT"]]), float(r[ix["LON"]]) % 360
        except ValueError:
            continue
        out.setdefault(t[:10], []).append((la, lo, r[ix["NAME"]], r[ix["SID"]]))
    return out


def gc_km(la1, lo1, la2, lo2):
    p1, p2 = math.radians(la1), math.radians(la2)
    dl = math.radians(lo2 - lo1)
    c = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)
    return R_EARTH * math.acos(max(-1.0, min(1.0, c)))


def nearest_storm(storms, day, la, lo):
    best = (None, None, 1e9)
    for d in (day - timedelta(1), day, day + timedelta(1)):
        for sla, slo, name, sid in storms.get(str(d), []):
            km = gc_km(la, lo, sla, slo)
            if km < best[2]:
                best = (name, sid, km)
    return best


def cell_area_km2(lat):
    return (R_EARTH * math.radians(0.25)) ** 2 * np.cos(np.deg2rad(lat))


def label_events(mask, values, lat, lon, area, min_area):
    """Connected components; longitude wraps around the dateline."""
    lab, n = ndimage.label(mask)
    if n == 0:
        return []
    # join labels that touch across the 0/360 seam
    left, right = lab[:, 0], lab[:, -1]
    for a, b in zip(left, right):
        if a and b and a != b:
            lab[lab == b] = a
    out = []
    for k in np.unique(lab[lab > 0]):
        m = lab == k
        A = float(area[m].sum())
        if A < min_area:
            continue
        i, j = np.unravel_index(np.argmax(np.where(m, values, -np.inf)), values.shape)
        out.append({"area_km2": A, "peak": float(values[i, j]),
                    "lat": float(lat[i]), "lon": float(lon[j]),
                    "cells": int(m.sum())})
    return out


def rain_events(storms):
    with nc.Dataset(STATIC) as d:
        elat = np.asarray(d["latitude"][:])
        lsm = np.asarray(d["lsm"][:])
    rows = []
    for f in sorted((CMORPH_DIR).glob("cmorph_*.nc")):
        day = datetime.strptime(f.stem.split("_")[1], "%Y%m%d").date()
        with nc.Dataset(f) as d:
            lat = np.asarray(d["lat"][:])
            lon = np.asarray(d["lon"][:])
            r = np.ma.filled(d["cmorph"][0], np.nan).astype(np.float64)
        # CMORPH cell centres sit at x.125; land fraction from the nearest ERA5 cells
        li = np.clip(np.round((90 - lat) / 0.25).astype(int), 0, 720)
        lj = np.clip(np.round(lon / 0.25).astype(int) % 1440, 0, 1439)
        land = lsm[np.ix_(li, lj)] >= 0.5
        area = cell_area_km2(lat)[:, None] * np.ones((1, lon.size))
        for ev in label_events(np.nan_to_num(r) >= 100.0, np.nan_to_num(r), lat, lon,
                               area * land, 10_000.0):
            name, sid, km = nearest_storm(storms, day, ev["lat"], ev["lon"])
            rows.append({"day": str(day), **ev, "nearest_storm": name or "",
                         "storm_sid": sid or "", "storm_km": round(km, 0),
                         "tc_related": km <= 600})
    return rows


def wind_events(storms):
    with nc.Dataset(STATIC) as d:
        lsm = np.asarray(d["lsm"][:])
    lat = 90 - 0.25 * np.arange(721)
    lon = 0.25 * np.arange(1440)
    # land plus a one-cell coastal fringe
    landish = ndimage.binary_dilation(lsm >= 0.5, iterations=2)
    area = cell_area_km2(lat)[:, None] * np.ones((1, 1440))
    days = [date(2024, 1, 1) + timedelta(n) for n in range((date(2026, 5, 31) - date(2024, 1, 1)).days + 1)]

    def daymax(day):
        best = None
        for h in (0, 6, 12, 18):
            when = datetime(day.year, day.month, day.day, h)
            u = br.read_field("10m_u_component_of_wind", when).astype(np.float64)
            v = br.read_field("10m_v_component_of_wind", when).astype(np.float64)
            s = np.hypot(u, v)
            best = s if best is None else np.maximum(best, s)
        return day, best

    rows = []
    with ThreadPoolExecutor(12) as pool:
        for day, s in pool.map(daymax, days):
            for ev in label_events((s >= 25.0) & landish, s, lat, lon, area * landish, 2_000.0):
                name, sid, km = nearest_storm(storms, day, ev["lat"], ev["lon"])
                rows.append({"day": str(day), **ev, "nearest_storm": name or "",
                             "storm_sid": sid or "", "storm_km": round(km, 0),
                             "tc_related": km <= 600})
    return rows


def write(path, rows):
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def main(which="both"):
    storms = storms_by_day()
    if which in ("rain", "both"):
        rows = rain_events(storms)
        write(OUT_DIR / "rain_events.csv", rows)
        print("rain events:", len(rows))
    if which in ("wind", "both"):
        rows = wind_events(storms)
        write(OUT_DIR / "wind_events.csv", rows)
        print("wind events:", len(rows))


if __name__ == "__main__":
    main()


IBTRACS = STATIC = CMORPH_DIR = OUT_DIR = None


def configure(cfg):
    global IBTRACS, STATIC, CMORPH_DIR, OUT_DIR
    ref = Path(cfg.paths.reference)
    IBTRACS, STATIC, CMORPH_DIR = ref / "ibtracs.csv", ref / "era5_static.nc", ref / "cmorph"
    OUT_DIR = Path(cfg.layout.results) / "screening"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    br.configure(cfg)
