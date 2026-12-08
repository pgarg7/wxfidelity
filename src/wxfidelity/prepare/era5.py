"""ERA5 inputs from public sources: ``wxfidelity prepare era5 | static | climatology`` (no account needed).

``era5 --inits 2024-01-10 ...`` writes the three per-start-date files the stages read (paths from [era5]):

    verification   z500 t2m u500 v500 t850 q700, leads 0..360 h every 6 h           16 days x 6 source files
    tc_surface     msl u10m v10m, the same leads                                     16 days x 3 source files
    balance        u850 v850 z850 t500 t600 t700 q500 q600 q850 sp at 72, 120, 360 h  3 days x 10 source files

from the ARCO-ERA5 raw daily files (the original per-level CDS files, gs://gcp-public-data-arco-era5/raw, about 50 MB
each), with geopotential divided by g = 9.80665 in float32. These are the sources and the conversion recorded in the
paper's files (their ``source_files`` attribute); the reader follows the revision's data_pipeline/acquire.py
(``read_raw_day``). The code that wrote the paper's tc_surface and balance files was not kept; this builder writes the
same values (checked on the balance file of 2024-01-10: every array identical).

``static`` writes <reference>/era5_static.nc (land-sea mask ``lsm``, which the stages use, plus the surface geopotential,
orography and soil fields of the paper's file) from the ARCO-ERA5 Zarr store at 2024-10-15 00 UTC, as the paper's file
(checked: every field identical).

``climatology --inits ...`` writes [era5] climatology (<reference>/clim/{var}.nc: hour x dayofyear x lat x lon) from the
WeatherBench 2 ERA5 climatology 1990-2019 (6-hourly), filling only the days of year the given start dates need (the
full files are about 6 GB each); run it again for more start dates and it adds their days.
"""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import os
from pathlib import Path

import numpy as np

RAW = "https://storage.googleapis.com/gcp-public-data-arco-era5/raw/"
WB2_CLIMATOLOGY = "gs://weatherbench2/datasets/era5-hourly-climatology/1990-2019_6h_1440x721.zarr"
GRAVITY = np.float32(9.80665)
LAT = np.linspace(90, -90, 721, dtype=np.float32)
LON = np.arange(1440, dtype=np.float32) * np.float32(0.25)
LEADS = tuple(range(0, 361, 6))
BALANCE_LEADS = (72, 120, 360)
UNITS = {"z": "m", "t": "K", "u": "m s-1", "v": "m s-1", "q": "kg kg-1", "msl": "Pa", "sp": "Pa"}

VERIFICATION = {"z500": ("geopotential", 500), "t2m": ("2m_temperature", None), "u500": ("u_component_of_wind", 500),
                "v500": ("v_component_of_wind", 500), "t850": ("temperature", 850), "q700": ("specific_humidity", 700)}
TC_SURFACE = {"msl": ("mean_sea_level_pressure", None), "u10m": ("10m_u_component_of_wind", None),
              "v10m": ("10m_v_component_of_wind", None)}
BALANCE = {"u850": ("u_component_of_wind", 850), "v850": ("v_component_of_wind", 850), "z850": ("geopotential", 850),
           "t500": ("temperature", 500), "t600": ("temperature", 600), "t700": ("temperature", 700),
           "q500": ("specific_humidity", 500), "q600": ("specific_humidity", 600), "q850": ("specific_humidity", 850),
           "sp": ("surface_pressure", None)}

# kind -> fields, leads, chunk shape (None = one map), deflate level, global attributes (the paper's files' layout)
KINDS = {
    "verification": (VERIFICATION, LEADS, None, 1, {"title": "Six-field ERA5 verification through day 15"}),
    "tc_surface": (TC_SURFACE, LEADS, (1, 90, 180), 2, {"title": "ERA5 surface fields for the tropical-cyclone diagnostics"}),
    "balance": (BALANCE, BALANCE_LEADS, (1, 90, 180), 2, {"purpose": "ERA5 layer fields for the physical-balance reference",
                                                          "grid": "full 721x1440; analysis code drops the polar rows"}),
}


def _units(alias: str) -> str:
    if alias in ("t2m",):
        return "K"
    if alias in ("u10m", "v10m"):
        return "m s-1"
    return UNITS.get(alias, UNITS.get(alias[0], ""))


_session = None


def session():
    global _session
    if _session is None:
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        _session = requests.Session()
        _session.mount("https://", HTTPAdapter(max_retries=Retry(total=5, backoff_factor=0.8, status_forcelist=[429, 500, 502, 503, 504]),
                                               pool_maxsize=16))
    return _session


def parse_init(s: str) -> dt.datetime:
    """'2024-01-10', '2024-01-10T00' or '20240110T000000Z' -> datetime (UTC, naive)."""
    s = s.strip().removesuffix("Z")
    for f in ("%Y%m%dT%H%M%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%dT%H", "%Y-%m-%d", "%Y%m%d"):
        try:
            return dt.datetime.strptime(s, f)
        except ValueError:
            pass
    raise ValueError(f"start date {s!r}: use YYYY-MM-DD or YYYYMMDDTHHMMSSZ")


def tag(t: dt.datetime) -> str:
    return t.strftime("%Y%m%dT%H%M%SZ")


def raw_url(variable: str, level: int | None, day: dt.date) -> str:
    d = day.strftime("%Y/%m/%d")
    path = f"date-variable-pressure_level/{d}/{variable}/{level}.nc" if level is not None else f"date-variable-single_level/{d}/{variable}/surface.nc"
    return RAW + path


def read_raw_day(variable: str, level: int | None, times: list[dt.datetime]):
    """The fields at the given times (all on one day) from one ARCO-ERA5 raw daily file: (values float32, url, units)."""
    import netCDF4
    url = raw_url(variable, level, times[0].date())
    r = session().get(url, timeout=(20, 300))
    if r.status_code == 404:
        raise FileNotFoundError(url)
    r.raise_for_status()
    with netCDF4.Dataset("era5_source.nc", memory=r.content) as f:
        if not (np.array_equal(f["latitude"][:], LAT) and np.array_equal(f["longitude"][:], LON)):
            raise ValueError(f"{url}: not the 721 x 1440 ERA5 grid")
        tn = "time" if "time" in f.variables else "valid_time"
        st = f[tn]
        want = netCDF4.date2num(times, st.units, calendar=getattr(st, "calendar", "standard"))
        have = st[:]
        ids = []
        for w in np.atleast_1d(want):
            k = np.flatnonzero(have == w)
            if len(k) != 1:
                raise ValueError(f"{url}: no unique field at {w} {st.units}")
            ids.append(int(k[0]))
        fields = [v for v in f.variables.values() if {"latitude", "longitude", tn} <= set(v.dimensions)]
        if len(fields) != 1:
            raise ValueError(f"{url}: expected one field, found {[v.name for v in fields]}")
        v = fields[0]
        sel = tuple(ids if d == tn else slice(None) if d in ("latitude", "longitude") else 0 for d in v.dimensions)
        values = np.ma.filled(v[sel], np.nan).astype(np.float32)
        if values.shape != (len(times), 721, 1440):
            raise ValueError(f"{url}: unexpected shape {values.shape}")
        return values, url, v.units


def _target(cfg, kind: str, init: str) -> Path:
    return Path(getattr(cfg.era5, kind).format(init=init))


def build(cfg, init, kind: str, jobs: int = 4, overwrite: bool = False, out: str | Path | None = None) -> Path:
    """One per-start-date ERA5 file (kind: verification, tc_surface or balance)."""
    import netCDF4
    fields, leads, chunks, level, attrs = KINDS[kind]
    t0 = parse_init(init) if isinstance(init, str) else init
    path = Path(out) if out else _target(cfg, kind, tag(t0))
    if path.exists() and not overwrite:
        print(f"{path} exists (use --overwrite to rebuild)")
        return path
    times = [t0 + dt.timedelta(hours=h) for h in leads]
    days = sorted({t.date() for t in times})
    tasks = [(alias, var, lev, day, [i for i, t in enumerate(times) if t.date() == day])
             for alias, (var, lev) in fields.items() for day in days]
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    sources = set()
    try:
        _write(netCDF4, partial, kind, t0, fields, leads, chunks, level, attrs, tasks, times, jobs, sources)
    except BaseException:                              # interrupted or failed: no half-written file is left behind
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, path)
    print(f"written {path}")
    return path


def _write(netCDF4, partial, kind, t0, fields, leads, chunks, level, attrs, tasks, times, jobs, sources):
    with netCDF4.Dataset(partial, "w", format="NETCDF4") as d:
        d.createDimension("time", len(leads)); d.createDimension("latitude", 721); d.createDimension("longitude", 1440)
        tv = d.createVariable("time", "i8", ("time",))
        tv.units = f"hours since {t0:%Y-%m-%d %H:%M:%S}"; tv.calendar = "proleptic_gregorian"; tv[:] = np.array(leads, np.int64)
        d.createVariable("lead_hours", "i4", ("time",))[:] = np.array(leads, np.int32)
        d.createVariable("latitude", "f4", ("latitude",), fill_value=np.float32(np.nan))[:] = LAT
        d.createVariable("longitude", "f4", ("longitude",), fill_value=np.float32(np.nan))[:] = LON
        out_v = {}
        for alias, (var, lev) in fields.items():
            v = d.createVariable(alias, "f4", ("time", "latitude", "longitude"), zlib=True, complevel=level, shuffle=True,
                                 chunksizes=chunks or (1, 721, 1440), fill_value=np.float32(np.nan))
            v.units = _units(alias); v.source_variable = var
            if lev is not None:
                v.pressure_level_hpa = np.int64(lev)
            if var == "geopotential":
                v.conversion = "ERA5 geopotential / 9.80665"
            v.coordinates = "lead_hours"
            out_v[alias] = v
        with concurrent.futures.ThreadPoolExecutor(max(1, jobs)) as pool:
            futs = {pool.submit(read_raw_day, var, lev, [times[i] for i in ids]): (alias, var, ids) for alias, var, lev, day, ids in tasks}
            for n, fu in enumerate(concurrent.futures.as_completed(futs), 1):
                alias, var, ids = futs[fu]
                values, url, _units_src = fu.result()
                if var == "geopotential":
                    values = values / GRAVITY
                for j, i in enumerate(ids):
                    out_v[alias][i] = values[j]
                sources.add(url)
                print(f"[{tag(t0)}] {kind}: {n}/{len(tasks)} source files", flush=True)
        d.initialization = t0.strftime("%Y-%m-%dT%H:%M:%SZ")
        d.source = "ARCO ERA5 original per-level daily CDS files (gs://gcp-public-data-arco-era5/raw)"
        d.source_files = json.dumps(sorted(sources)); d.fallbacks = "[]"
        for k, v in attrs.items():
            d.setncattr(k, v)


def era5(cfg, inits, kinds=("verification", "tc_surface", "balance"), jobs: int = 4, overwrite: bool = False) -> list[Path]:
    return [build(cfg, i, k, jobs=jobs, overwrite=overwrite) for i in inits for k in kinds]


# --------------------------------------------------------------------------------------------- static fields
STATIC = {"lsm": "land_sea_mask", "z": "geopotential_at_surface", "sdor": "standard_deviation_of_orography",
          "slor": "slope_of_sub_gridscale_orography", "slt": "soil_type"}


def static(cfg, when: dt.datetime = dt.datetime(2024, 10, 15), out: str | Path | None = None) -> Path:
    """<reference>/era5_static.nc: land-sea mask (lsm, the one the stages use), surface geopotential and the orography
    and soil fields of the paper's static file, from the ARCO-ERA5 Zarr store."""
    import netCDF4
    from . import reference
    path = Path(out) if out else Path(cfg.paths.reference) / "era5_static.nc"
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    meta = reference.store().metadata
    with netCDF4.Dataset(partial, "w", format="NETCDF4") as d:
        d.createDimension("latitude", 721); d.createDimension("longitude", 1440)
        d.createVariable("latitude", "f4", ("latitude",))[:] = LAT
        d.createVariable("longitude", "f4", ("longitude",))[:] = LON
        for alias, var in STATIC.items():
            v = d.createVariable(alias, "f4", ("latitude", "longitude"), zlib=True, complevel=2)
            v[:] = reference.read_field(var, when).astype(np.float32)
            for k, x in meta.get(f"{var}/.zattrs", {}).items():
                if k != "_ARRAY_DIMENSIONS":
                    v.setncattr(k, x)
        d.title = "Shared ERA5 static fields"; d.source = reference.URI; d.reference_time = when.strftime("%Y-%m-%dT%H:%M:%SZ")
    os.replace(partial, path)
    print(f"written {path}")
    return path


# --------------------------------------------------------------------------------------------- climatology
def needed_days(inits, leads=LEADS) -> dict[int, set[int]]:
    """hour -> days of year (1..366, the valid date's ordinal day as WB2 uses it) that the start dates need."""
    need: dict[int, set[int]] = {}
    for i in inits:
        t0 = parse_init(i) if isinstance(i, str) else i
        for h in leads:
            t = t0 + dt.timedelta(hours=h)
            need.setdefault(t.hour, set()).add(t.timetuple().tm_yday)
    return need


def climatology(cfg, inits, variables=None, uri: str = WB2_CLIMATOLOGY) -> list[Path]:
    """Fill [era5] climatology files with the WB2 1990-2019 mean at the hours and days of year the start dates need."""
    import netCDF4
    from ..constants import CLIM_VARS
    from ..io.public_zarr import PublicStore, array_meta, read_array, read_block
    g = PublicStore(uri)
    lat = read_array(g, "latitude"); flip = lat[0] < lat[-1]
    if not np.allclose(lat[::-1] if flip else lat, LAT) or not np.allclose(read_array(g, "longitude"), LON):
        raise ValueError(f"{uri}: not the 721 x 1440 ERA5 grid")
    hours = [int(h) for h in read_array(g, "hour")]; doys = [int(x) for x in read_array(g, "dayofyear")]
    levels = [int(x) for x in read_array(g, "level")]
    need = needed_days(inits)
    out = []
    for alias in variables or CLIM_VARS:
        var, lev = VERIFICATION[alias]
        path = Path(cfg.era5.climatology.format(var=alias)); path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        with netCDF4.Dataset(path, "w" if new else "a", format="NETCDF4") as d:
            if new:
                d.createDimension("hour", len(hours)); d.createDimension("dayofyear", len(doys))
                d.createDimension("latitude", 721); d.createDimension("longitude", 1440)
                d.createVariable("hour", "i8", ("hour",))[:] = hours
                d.createVariable("dayofyear", "i8", ("dayofyear",))[:] = doys
                d.createVariable("latitude", "f4", ("latitude",))[:] = LAT
                d.createVariable("longitude", "f4", ("longitude",))[:] = LON
                v = d.createVariable(alias, "f4", ("hour", "dayofyear", "latitude", "longitude"), zlib=True, complevel=1,
                                     shuffle=True, chunksizes=(1, 1, 721, 1440), fill_value=np.float32(np.nan))
                v.units = _units(alias); v.source_variable = var
                if lev is not None:
                    v.pressure_level_hpa = np.int64(lev)
                d.title = "WeatherBench2 ERA5 climatological mean subset"; d.source = uri
                d.climatology_start_year = 1990; d.climatology_end_year = 2019; d.statistic = "mean"
                d.filled = "days of year needed by the start dates; other entries are empty (NaN)"
            v = d[alias]
            todo = [(hours.index(h), doys.index(doy)) for h, days in sorted(need.items()) for doy in sorted(days)]
            if not new:
                todo = [(hi, di) for hi, di in todo if not np.isfinite(v[hi, di, 360, 720])]   # already filled
            meta = array_meta(g, var)
            ch, cd = meta["chunks"][:2]
            if any(c != s for c, s in zip(meta["chunks"][-2:], meta["shape"][-2:])) or (lev is not None and meta["chunks"][2] != 1):
                raise ValueError(f"{uri}/{var}: unexpected block layout {meta['chunks']}")
            blocks: dict[tuple[int, int], list] = {}
            for hi, di in todo:                                    # read each stored block once
                blocks.setdefault((hi // ch, di // cd), []).append((hi, di))
            for (bh, bd), cells in sorted(blocks.items()):
                h0, d0 = bh * ch, bd * cd
                idx = (bh, bd) + (() if lev is None else (levels.index(lev),)) + (0, 0)
                slab = read_block(g, var, idx).astype(np.float32)   # (ch, cd, [1,] lat, lon)
                if lev is not None:
                    slab = slab[:, :, 0]
                if var == "geopotential":
                    slab = slab / GRAVITY
                for hi, di in cells:
                    a = slab[hi - h0, di - d0]
                    v[hi, di] = a[::-1] if flip else a
            n = len(todo)
        print(f"{path}: {n} (hour, day of year) maps")
        out.append(path)
    return out


def main(cfg, action: str, inits=(), kinds=None, jobs: int = 4, overwrite: bool = False, variables=None):
    if action == "era5":
        return era5(cfg, inits or cfg.registry.inits, kinds or ("verification", "tc_surface", "balance"), jobs, overwrite)
    if action == "static":
        return static(cfg)
    if action == "climatology":
        return climatology(cfg, inits or cfg.registry.inits, variables)
    raise ValueError(action)
