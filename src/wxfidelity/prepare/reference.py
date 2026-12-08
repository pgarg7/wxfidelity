"""Trend-aware 2 m temperature reference for extreme events (option 2).

Model, per grid point, UTC hour h and calendar day d, using a centred 15-day
window of calendar days (offsets k = -7..+7) over the years 1990-2023:

    T(year, k) = c_k + b * (year - 2007) + e

- c_k  : per-offset intercepts. These absorb the seasonal cycle inside the window.
- b    : one linear trend shared by the window (K per year).
- e    : residual interannual variability; sigma**2 = RSS / (N - 16).

The expected mean for test year Y is mu = c(0) + b * (Y - 2007), where c(0)
comes from a weighted quadratic fit of c_k against k, which smooths day-to-day
sampling noise. The trend is fitted to 1990-2023 only, so no 2024-2026 test
data enters the reference.

Stage A (`moments`) reads each (year, day, hour) field once and stores per-day
centred sufficient statistics. Stage B (`reference`) combines 15 neighbouring
days into a, b and sigma.

Stage C (`records`, optional) writes the local record, the lowest and highest
value in the same 15-day window, over other periods of years, for example the
years a model was trained on: <reference>/t2m_records/d{day}_h{hour}.npz with
`periods` (P, 2), `tmin` and `tmax` (P, lat, lon). `wxfidelity record` then also asks
whether a forecast falls short by more beyond the record of its own training
period. It reads each (year, day, hour) field of the periods once.

Source: ERA5 2 m temperature, gs://gcp-public-data-arco-era5 (public, hourly,
0.25 degrees, latitude 90 -> -90, longitude 0 -> 359.75).

Copied verbatim from the revision's screening/build_reference.py; only paths (set by configure), imports and the entry point differ.
"""
from __future__ import annotations

import argparse
import calendar
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numcodecs
import numpy as np

from ..io.public_zarr import PublicStore

MOMENTS = None                      # set by configure(): <reference>/t2m_moments
REFERENCE = None                    # set by configure(): <reference>/t2m_reference
RECORDS = None                      # set by configure(): <reference>/t2m_records
INITS = ()                          # set by configure(): the registry's start dates (default days of `records`)
URI = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
META = None                         # optional local copy of the store's .zmetadata
YEARS = list(range(1990, 2024))
CENTRE_YEAR = 2007
HALF_WINDOW = 7
HOURS = (0, 6, 12, 18)
NLAT, NLON = 721, 1440

_store = None


def store():
    global _store
    if _store is None:
        _store = PublicStore(URI, META)
    return _store


def read_field(variable: str, when: datetime) -> np.ndarray:
    index = int((when - datetime(1900, 1, 1)).total_seconds() // 3600)
    meta = store().metadata[f"{variable}/.zarray"]
    raw = store()[f"{variable}/{index}.0.0"]
    data = np.frombuffer(numcodecs.get_codec(meta["compressor"]).decode(raw),
                         dtype=meta["dtype"]).reshape(NLAT, NLON)
    if not np.isfinite(data).all():
        raise ValueError(f"non-finite {variable} at {when}")
    return data


def calendar_time(year: int, day: int, hour: int):
    """Ordinal-day convention matching WeatherBench2 `dayofyear`."""
    if day == 366 and not calendar.isleap(year):
        return None
    return datetime(year, 1, 1) + timedelta(days=day - 1, hours=hour)


def window(day: int):
    return [((day + k - 1) % 366) + 1 for k in range(-HALF_WINDOW, HALF_WINDOW + 1)]


def moments(day: int, hour: int, threads: int) -> dict:
    dst = MOMENTS / f"d{day:03d}_h{hour:02d}.npz"
    if dst.exists():
        return {"stage": "moments", "day": day, "hour": hour, "reused": True}
    times = [(y, calendar_time(y, day, hour)) for y in YEARS]
    times = [(y, t) for y, t in times if t is not None]
    t0 = time.time()
    with ThreadPoolExecutor(threads) as pool:
        fields = list(pool.map(lambda yt: read_field("2m_temperature", yt[1]), times))
    fetch = time.time() - t0
    x = np.array([y - CENTRE_YEAR for y, _ in times], dtype=np.float64)
    T = np.stack(fields).astype(np.float64)
    xbar = x.mean()
    mean = T.mean(axis=0)
    dx = (x - xbar)[:, None, None]
    dT = T - mean
    cxy = (dx * dT).sum(axis=0)
    m2 = (dT * dT).sum(axis=0)
    MOMENTS.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".partial.npz")
    np.savez(tmp, n=np.int32(len(x)), xbar=np.float64(xbar),
             sxx=np.float64(((x - xbar) ** 2).sum()),
             mean=mean.astype(np.float32), cxy=cxy.astype(np.float32),
             m2=m2.astype(np.float32), tmin=T.min(axis=0).astype(np.float32),
             tmax=T.max(axis=0).astype(np.float32),
             years=np.array([y for y, _ in times], dtype=np.int32))
    tmp.replace(dst)
    return {"stage": "moments", "day": day, "hour": hour, "n": len(x),
            "fetch_s": round(fetch, 2), "total_s": round(time.time() - t0, 2)}


def reference(day: int, hour: int) -> dict:
    dst = REFERENCE / f"d{day:03d}_h{hour:02d}.npz"
    if dst.exists():
        return {"stage": "reference", "day": day, "hour": hour, "reused": True}
    parts = [np.load(MOMENTS / f"d{d:03d}_h{hour:02d}.npz") for d in window(day)]
    n = np.array([int(p["n"]) for p in parts], dtype=np.float64)
    xbar = np.array([float(p["xbar"]) for p in parts])
    sxx = np.array([float(p["sxx"]) for p in parts])
    cxy = np.stack([p["cxy"].astype(np.float64) for p in parts])
    m2 = np.stack([p["m2"].astype(np.float64) for p in parts])
    mean = np.stack([p["mean"].astype(np.float64) for p in parts])
    tmin = np.min(np.stack([p["tmin"] for p in parts]), axis=0)
    tmax = np.max(np.stack([p["tmax"] for p in parts]), axis=0)

    b = cxy.sum(axis=0) / sxx.sum()
    rss = m2.sum(axis=0) - b * cxy.sum(axis=0)
    dof = n.sum() - len(parts) - 1
    sigma = np.sqrt(np.maximum(rss, 0.0) / dof)
    c = mean - b[None] * xbar[:, None, None]          # intercept at year 2007, each offset
    k = np.arange(-HALF_WINDOW, HALF_WINDOW + 1, dtype=np.float64)
    V = np.stack([np.ones_like(k), k, k * k], axis=1)  # quadratic in offset
    W = np.diag(n)
    weights = np.linalg.solve(V.T @ W @ V, V.T @ W)[0]  # row giving the value at k=0
    a = np.tensordot(weights, c, axes=(0, 0))
    if not (np.isfinite(sigma).all() and (sigma > 0).all() and np.isfinite(a).all()):
        raise ValueError(f"invalid reference for day {day} hour {hour}")
    REFERENCE.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".partial.npz")
    np.savez(tmp, a=a.astype(np.float32), b=b.astype(np.float32),
             sigma=sigma.astype(np.float32), tmin=tmin, tmax=tmax,
             n=np.int32(n.sum()), dof=np.float64(dof),
             centre_year=np.int32(CENTRE_YEAR))
    tmp.replace(dst)
    return {"stage": "reference", "day": day, "hour": hour, "n": int(n.sum()),
            "sigma_median_K": round(float(np.median(sigma)), 3),
            "trend_median_K_per_decade": round(10 * float(np.median(b)), 3)}


def parse_periods(text) -> list[tuple[int, int]]:
    """'1979-2015,1980-2019' -> [(1979, 2015), (1980, 2019)] (first and last year, both included)."""
    out = []
    for part in str(text).replace(" ", "").split(","):
        if not part:
            continue
        lo, _, hi = part.partition("-")
        y0, y1 = int(lo), int(hi or lo)
        if y0 > y1:
            raise ValueError(f"period {part!r}: the first year is after the last")
        if (y0, y1) not in out:
            out.append((y0, y1))
    if not out:
        raise ValueError("no period given (e.g. --periods 1979-2015,1979-2023)")
    return out


def valid_days(inits, lead_days=range(1, 11)) -> list[int]:
    """Days of year of the valid dates 1-10 days after the start dates: the days the record files are needed for."""
    days = set()
    for i in inits:
        t = datetime.strptime(str(i)[:8], "%Y%m%d")
        days.update((t + timedelta(days=int(k))).timetuple().tm_yday for k in lead_days)
    return sorted(days)


def day_extremes(day: int, hour: int, periods, threads: int = 16) -> np.ndarray:
    """(P, 2, lat, lon) float32: lowest [0] and highest [1] value on one calendar day over the years of each period."""
    years = range(min(p[0] for p in periods), max(p[1] for p in periods) + 1)
    times = [(y, calendar_time(y, day, hour)) for y in years]
    times = [(y, t) for y, t in times if t is not None]
    with ThreadPoolExecutor(threads) as pool:
        T = np.stack(list(pool.map(lambda yt: read_field("2m_temperature", yt[1]), times)))
    yy = np.array([y for y, _ in times])
    out = np.empty((len(periods), 2, NLAT, NLON), np.float32)
    for k, (y0, y1) in enumerate(periods):
        sel = (yy >= y0) & (yy <= y1)
        if not sel.any():
            raise ValueError(f"no year of {y0}-{y1} has day {day}")
        out[k, 0] = T[sel].min(axis=0); out[k, 1] = T[sel].max(axis=0)
    return out


def records(days, hour: int, periods, jobs: int = 4, threads: int = 16) -> list[dict]:
    """Record files of the given days of year: per period, the extremes over the 15-day window and the period's years.

    Each calendar day is read once: days are processed in order, a record file is written as soon as the 15 days of
    its window are there, and a day is dropped from memory when no unwritten file needs it. Existing files with the
    same periods are kept."""
    periods = [tuple(p) for p in periods]
    P = np.array(periods, dtype=np.int32)

    def have(day):
        dst = RECORDS / f"d{day:03d}_h{hour:02d}.npz"
        if not dst.exists():
            return False
        with np.load(dst) as z:
            return z["periods"].shape == P.shape and bool((z["periods"] == P).all())
    pending = {d: set(window(d)) for d in sorted(set(days)) if not have(d)}
    log = [{"stage": "records", "day": d, "hour": hour, "reused": True} for d in sorted(set(days)) if d not in pending]
    need = sorted({x for w in pending.values() for x in w})
    users = {x: {d for d, w in pending.items() if x in w} for x in need}
    cache, t0 = {}, time.time()
    RECORDS.mkdir(parents=True, exist_ok=True)

    def write(day):
        parts = [cache[x] for x in window(day)]
        dst = RECORDS / f"d{day:03d}_h{hour:02d}.npz"
        tmp = dst.with_name(dst.stem + ".partial.npz")
        np.savez_compressed(tmp, periods=P, tmin=np.min([p[:, 0] for p in parts], axis=0), tmax=np.max([p[:, 1] for p in parts], axis=0),
                            half_window=np.int32(HALF_WINDOW))
        tmp.replace(dst)
        return {"stage": "records", "day": day, "hour": hour, "periods": len(periods)}
    with ThreadPoolExecutor(jobs) as pool:
        for n, (x, ext) in enumerate(zip(need, pool.map(lambda x: day_extremes(x, hour, periods, threads), need)), 1):
            cache[x] = ext
            for d in sorted(d for d in users[x] if d in pending and pending[d] <= cache.keys()):
                log.append(write(d)); del pending[d]
                for y in window(d):
                    users[y].discard(d)
                    if not users[y]:
                        cache.pop(y, None)
            if n % 20 == 0 or n == len(need):
                print(f"records: {n}/{len(need)} calendar days read, {len(log)}/{len(set(days))} files, {time.time() - t0:.0f}s", flush=True)
    return log


def expected(valid: datetime):
    """Return (mu, sigma) in K for a valid time, using the reference files."""
    # The trend is coded by integer calendar year in the fit, so use it the same way here.
    day = valid.timetuple().tm_yday
    with np.load(REFERENCE / f"d{day:03d}_h{valid.hour:02d}.npz") as ref:
        mu = ref["a"].astype(np.float64) + ref["b"].astype(np.float64) * (valid.year - CENTRE_YEAR)
        sigma = ref["sigma"].astype(np.float64)
    return mu, sigma


def main(argv=None):
    p = argparse.ArgumentParser(prog="wxfidelity prepare reference")
    p.add_argument("stage", choices=["moments", "reference", "records"])
    p.add_argument("--days", default=None, help="days of year, e.g. 1-366 (default; for records: the days the start dates need)")
    p.add_argument("--hours", default=None, help="UTC hours (default 0,6,12,18; for records: 0)")
    p.add_argument("--jobs", type=int, default=6, help="concurrent day-hour tasks")
    p.add_argument("--threads", type=int, default=8, help="fetch threads per task")
    p.add_argument("--periods", default=None, help="records: periods of years, e.g. 1979-2015,1979-2023")
    args = p.parse_args(argv)
    days = []
    for part in (args.days or "1-366").split(","):
        lo, _, hi = part.partition("-")
        days.extend(range(int(lo), int(hi or lo) + 1))
    if args.stage == "records":
        if not args.periods:
            p.error("records needs --periods, e.g. --periods 1979-2015,1979-2023")
        if args.days is None and INITS:
            days = valid_days(INITS)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with (LOG_DIR / "records_log.jsonl").open("a") as f:
            for hour in (int(h) for h in (args.hours or "0").split(",")):
                for rec in records(days, hour, parse_periods(args.periods), args.jobs, args.threads):
                    rec["at"] = datetime.utcnow().isoformat() + "Z"; f.write(json.dumps(rec) + "\n")
        return
    args.hours = args.hours or "0,6,12,18"
    tasks = [(d, int(h)) for d in days for h in args.hours.split(",")]
    log = LOG_DIR / f"{args.stage}_log.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    fn = (lambda t: moments(t[0], t[1], args.threads)) if args.stage == "moments" \
        else (lambda t: reference(t[0], t[1]))
    t0 = time.time()
    with ThreadPoolExecutor(args.jobs) as pool, log.open("a") as f:
        for i, rec in enumerate(pool.map(fn, tasks), 1):
            rec["at"] = datetime.utcnow().isoformat() + "Z"
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} done, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()


LOG_DIR = None


def configure(cfg):
    """Moments and reference files under the settings' reference folder (where the extremes stage reads them)."""
    global MOMENTS, REFERENCE, RECORDS, INITS, META, LOG_DIR, _store
    ref = Path(cfg.paths.reference)
    MOMENTS, REFERENCE, LOG_DIR = ref / "t2m_moments", ref / "t2m_reference", ref / "t2m_reference_logs"
    RECORDS, INITS = ref / "t2m_records", tuple(cfg.registry.inits)
    META = ref / "arco_era5.zmetadata.json" if (ref / "arco_era5.zmetadata.json").exists() else None
    _store = None
