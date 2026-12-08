"""Screen 2024-01-01 .. 2026-06-30 for heat and cold extremes in 2 m temperature.

For each 6-hourly ERA5 time and each fixed region in regions.json, compute the
area-weighted fraction of land cells where z = (T - mu) / sigma is above +2
(heat) or below -2 (cold). mu and sigma come from the trend-aware reference
(build_reference.py). Where corrected_v2 sigma files exist, the fixed
WeatherBench2 1990-2019 mean with that sigma is computed alongside as a
sensitivity check.

Work is split by calendar day across processes, so memory stays bounded.

Outputs:
  out/temperature_area_timeseries.csv  per time and region
  out/reference_check.csv              global tail areas per time (2.3 % check)

Copied verbatim from the revision's screening/screen_temperature.py; only paths (set by configure), imports and the entry point differ.
"""
from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import netCDF4 as nc
import numpy as np

from . import reference as br

START, END = datetime(2024, 1, 1), datetime(2026, 6, 30, 18)
LAT = 90 - 0.25 * np.arange(721)
LON = 0.25 * np.arange(1440)
HOURS = [0, 6, 12, 18]
CLIM = None                         # set by configure(): the WB2 climatology of t2m
FIXED_SIGMA = None                  # optional fixed-climatology sigma files (sensitivity check)

_regions = None
_wglob = None


def setup():
    """Region index lists and weights, built once per process."""
    global _regions, _wglob
    if _regions is not None:
        return
    with nc.Dataset(STATIC) as d:
        assert np.allclose(np.asarray(d["latitude"][:]), LAT)
        lsm = np.asarray(d["lsm"][:], dtype=np.float64)
    cfg = json.loads((REGIONS_FILE).read_text())
    w = np.cos(np.deg2rad(LAT))[:, None] * np.ones((1, 1440))
    _wglob = (w / w.sum()).ravel()
    _regions = {}
    for name, (la0, la1, lo0, lo1) in cfg["regions"].items():
        lat_ok = (LAT >= la0) & (LAT <= la1)
        lon_ok = ((LON >= lo0) | (LON <= lo1 - 360)) if lo1 > 360 else ((LON >= lo0) & (LON <= lo1))
        m = (lat_ok[:, None] & lon_ok[None, :] & (lsm >= cfg["land_fraction_min"])).ravel()
        idx = np.flatnonzero(m)
        wr = w.ravel()[idx]
        _regions[name] = (idx, wr / wr.sum())


def fixed(when, clim):
    day, hour = when.timetuple().tm_yday, when.hour
    sp = FIXED_SIGMA / f"d{day:03d}_h{hour:02d}.nc"
    if not sp.exists():
        return None
    mu = np.asarray(clim["t2m"][HOURS.index(hour), day - 1], dtype=np.float64)
    with nc.Dataset(sp) as d:
        sig = np.asarray(d["sigma"][:], dtype=np.float64)   # 719 rows, poles excluded
    z_sigma = np.full((721, 1440), np.nan)
    z_sigma[1:720] = sig
    return mu, z_sigma


def process_day(day):
    setup()
    rows, checks = [], []
    clim = nc.Dataset(CLIM)
    try:
        for hour in HOURS:
            when = datetime(day.year, day.month, day.day, hour)
            if when > END:
                continue
            T = br.read_field("2m_temperature", when).astype(np.float64)
            mu, sigma = br.expected(when)
            z = ((T - mu) / sigma).ravel()
            fx = fixed(when, clim)
            zf = ((T - fx[0]) / fx[1]).ravel() if fx is not None else None
            chk = {"time": when.isoformat(),
                   "heat_area_trend": float(_wglob @ (z > 2)),
                   "cold_area_trend": float(_wglob @ (z < -2)),
                   "mean_z_trend": float(_wglob @ z)}
            if zf is not None:
                ok = np.isfinite(zf)
                wf = _wglob * ok
                wf = wf / wf.sum()
                chk.update({"heat_area_fixed": float(wf @ np.where(ok, zf > 2, 0)),
                            "cold_area_fixed": float(wf @ np.where(ok, zf < -2, 0)),
                            "mean_z_fixed": float(wf @ np.where(ok, zf, 0))})
            checks.append(chk)
            for name, (idx, wr) in _regions.items():
                zr = z[idx]
                rec = {"time": when.isoformat(), "region": name,
                       "heat_area": float(wr @ (zr > 2)),
                       "cold_area": float(wr @ (zr < -2)),
                       "heat_intensity": float(wr @ np.clip(zr - 2, 0, None)),
                       "cold_intensity": float(wr @ np.clip(-zr - 2, 0, None)),
                       "z_max": float(zr.max()), "z_min": float(zr.min())}
                if zf is not None:
                    zfr = zf[idx]
                    rec["heat_area_fixed"] = float(wr @ (zfr > 2))
                    rec["cold_area_fixed"] = float(wr @ (zfr < -2))
                rows.append(rec)
    finally:
        clim.close()
    return rows, checks


def write(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)


def main():
    days = []
    d = START
    while d <= END:
        days.append(d)
        d += timedelta(days=1)
    rows, checks = [], []
    with ProcessPoolExecutor(24) as pool:
        for i, (r, c) in enumerate(pool.map(process_day, days, chunksize=4), 1):
            rows.extend(r)
            checks.extend(c)
            if i % 100 == 0:
                print(f"{i}/{len(days)} days", flush=True)
    rows.sort(key=lambda r: (r["time"], r["region"]))
    checks.sort(key=lambda r: r["time"])
    write(OUT_DIR / "temperature_area_timeseries.csv", rows)
    write(OUT_DIR / "reference_check.csv", checks)
    print(f"{len(days)} days -> {len(rows)} region rows, {len(checks)} global rows")


if __name__ == "__main__":
    main()


STATIC = REGIONS_FILE = OUT_DIR = None


def configure(cfg):
    global CLIM, FIXED_SIGMA, STATIC, REGIONS_FILE, OUT_DIR
    from importlib import resources
    ref = Path(cfg.paths.reference)
    CLIM, STATIC = Path(cfg.era5.climatology.format(var="t2m")), ref / "era5_static.nc"
    FIXED_SIGMA = ref / "corrected_v2_sigma"
    REGIONS_FILE = ref / "regions.json" if (ref / "regions.json").exists() else resources.files("wxfidelity.data").joinpath("regions.json")
    OUT_DIR = Path(cfg.layout.results) / "screening"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    br.configure(cfg)
