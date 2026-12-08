"""Convert model output to wxfidelity forecast files: ``wxfidelity convert SOURCE... --model NAME`` (the [convert]
extra).

Reads anything xarray opens: zarr stores (zarr format 2 or 3, local or an fsspec URL), netCDF files, and GRIB files
through cfgrib (GFS and IFS; one file per lead is fine). Writes one netCDF file per start date and member in the
format of docs/DATA.md, at the [forecasts] location (or ``--out``), ready for ``wxfidelity validate`` and the stages.

Recognised without options (names and dimensions are matched case-insensitively):

* Earth2Studio output: variables ``z500``, ``t850``, ``u10m``, ``msl``, ... ("channel" names, also as the values of a
  ``variable``/``channel`` dimension), dimensions (ensemble), time, lead_time, lat, lon;
* WeatherBench 2 / ECMWF long names: ``geopotential``, ``temperature``, ``u_component_of_wind``,
  ``specific_humidity`` on ``level``; ``2m_temperature``, ``10m_u_component_of_wind``, ``mean_sea_level_pressure``,
  ``total_precipitation_6hr``; dimensions time, prediction_timedelta, level, latitude, longitude;
* GRIB through cfgrib: ``gh`` or ``z``, ``t``, ``u``, ``v``, ``q`` on isobaricInhPa; ``t2m``, ``u10``, ``v10``,
  ``prmsl`` or ``msl``; the ensemble dimension ``number``.

Anything else: ``--map z500=hgt@500 t2m=tas ...`` (target = source variable[@level in hPa]).

Normalisation, each step recorded in the file's ``conversion_json`` attribute: geopotential -> geopotential height
(/ 9.80665; from the units, or from the magnitude when there are none), hPa -> Pa, deg C -> K, g/kg -> kg/kg,
mm -> m; latitudes south to north are flipped; longitudes -180..180 are rolled to 0..359.75; levels in Pa become
hPa; the ensemble members become m000, m001, ...; the balance snapshots (u850, v850, z850, t500, t600, t700, q500,
q600, q850 at 72, 120, 360 h) are taken from the pressure levels.

Shorter forecasts (e.g. 10 days) are converted with a note of the scores they cannot have; they must hold the first
leads of the ERA5 files without gaps. Refused, with the reason: a grid other than 0.25 degrees (no regridding here),
leads with gaps or another step (``--allow-short`` writes them anyway, for checking a conversion only), or a missing
required variable. Precipitation is optional: ``tp06``/``total_precipitation_6hr`` are taken as 6-hour
totals; for ``tp`` say ``--tp accumulated`` (since the start, e.g. IFS) or ``--tp interval`` (per 6 h).
"""
from __future__ import annotations

import datetime as dt
import glob as _glob
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import Config
from .constants import LAT, LON
from .io.forecast_file import FORECAST_VARS, SNAPSHOT_LEADS, SNAPSHOT_VARS, STANDARD_LEADS, ForecastWriter

G = 9.80665
TARGETS = {"z500": ("z", 500), "t2m": ("t2m", None), "u500": ("u", 500), "v500": ("v", 500), "t850": ("t", 850),
           "q700": ("q", 700), "msl": ("msl", None), "u10m": ("u10", None), "v10m": ("v10", None)}
SNAP_TARGETS = {"u850": ("u", 850), "v850": ("v", 850), "z850": ("z", 850), "t500": ("t", 500), "t600": ("t", 600),
                "t700": ("t", 700), "q500": ("q", 500), "q600": ("q", 600), "q850": ("q", 850)}
# source names of each quantity, most specific first
NAMES = {
    "z": ["geopotential", "z", "gh", "geopotential_height", "hgt", "zg", "phi"],
    "t": ["temperature", "t", "ta", "tmp", "air_temperature"],
    "u": ["u_component_of_wind", "u", "ua", "ugrd", "eastward_wind"],
    "v": ["v_component_of_wind", "v", "va", "vgrd", "northward_wind"],
    "q": ["specific_humidity", "q", "hus", "spfh"],
    "t2m": ["2m_temperature", "t2m", "2t", "tas", "t2", "tmp2m", "2m_air_temperature"],
    "msl": ["mean_sea_level_pressure", "msl", "prmsl", "mslp", "psl", "air_pressure_at_mean_sea_level", "mslet"],
    "u10": ["10m_u_component_of_wind", "u10m", "u10", "10u", "uas"],
    "v10": ["10m_v_component_of_wind", "v10m", "v10", "10v", "vas"],
}
CHANNEL = {"z": "z", "t": "t", "u": "u", "v": "v", "q": "q"}          # Earth2Studio channel prefixes: z500, t850, ...
TP_INTERVAL = ["tp06", "total_precipitation_6hr", "tp6", "precipitation_6hr"]
TP_ACCUM = ["tp", "total_precipitation", "apcp", "pr", "precipitation"]
DIMS = {
    "lat": ["latitude", "lat", "y"], "lon": ["longitude", "lon", "x"],
    "level": ["level", "isobaricinhpa", "pressure_level", "plev", "lev", "pressure", "isobaric"],
    "init": ["init_time", "initialization_time", "forecast_reference_time", "reference_time", "time"],
    "lead": ["lead_time", "prediction_timedelta", "step", "lead", "forecast_period", "leadtime", "lead_hours"],
    "member": ["ensemble", "member", "number", "realization", "sample", "ens"],
    "channel": ["variable", "channel", "channels", "var"],
}


class ConvertError(ValueError):
    """A conversion that cannot give a correct forecast file; the message says why and what to do."""


def _lower(names):
    return {n.lower(): n for n in names}


def _find(names_present, candidates):
    low = _lower(names_present)
    for c in candidates:
        if c.lower() in low:
            return low[c.lower()]
    return None


@dataclass
class Loc:
    """Where one target field is: source index, variable, level value (as stored), channel value."""
    source: int
    var: str
    level: float | None = None
    channel: str | None = None

    def label(self, sources):
        return f"{self.channel or self.var}" + (f"@{self.level:g}" if self.level is not None else "") + f" ({sources[self.source].label})"


class Source:
    """One opened dataset, with its dimensions resolved."""

    def __init__(self, ds, label: str, init_override: np.datetime64 | None = None):
        self.ds, self.label = ds, label
        coords = list(ds.coords) + list(ds.dims)
        self.d = {k: _find(coords, v) for k, v in DIMS.items()}
        if not self.d["lat"] or not self.d["lon"]:
            raise ConvertError(f"{label}: no latitude/longitude coordinates (found {sorted(set(coords))})")
        self.lat = np.asarray(ds[self.d["lat"]].values, float)
        self.lon = np.asarray(ds[self.d["lon"]].values, float)
        lead_name, init_name = self.d["lead"], self.d["init"]
        self.time_dim = None                          # set when the time axis holds valid times (with --init)
        if lead_name is not None:                     # start dates x lead times (Earth2Studio, WB2, cfgrib's step)
            self.inits = np.atleast_1d(np.asarray(ds[init_name].values, "datetime64[s]")) if init_name else None
            lv = np.atleast_1d(ds[lead_name].values)
            if np.issubdtype(lv.dtype, np.timedelta64):
                self.leads = (lv / np.timedelta64(1, "h")).astype(float)
            else:
                units = str(ds[lead_name].attrs.get("units", "hours")).lower()
                self.leads = lv.astype(float) * (24.0 if units.startswith("day") else 1 / 60 if units.startswith("min") else 1.0)
        else:                                         # one time axis: valid times of one forecast
            tname = _find(coords, ["valid_time", "time", "date"])
            times = np.atleast_1d(np.asarray(ds[tname].values, "datetime64[s]")) if tname else np.array([], "datetime64[s]")
            if init_override is not None:
                self.inits = np.array([init_override], "datetime64[s]")
                self.leads = ((times - self.inits[0]) / np.timedelta64(1, "h")).astype(float) if len(times) else np.array([0.0])
                self.time_dim = tname if tname in ds.dims else None
            elif len(times) > 1:
                raise ConvertError(f"{label}: the time axis {tname!r} has {len(times)} values but there is no lead-time "
                                   "dimension, so these look like valid times of one forecast; pass --init YYYY-MM-DDTHH")
            else:
                self.inits = times if len(times) else None
                self.leads = np.array([0.0])
        self.members = list(np.atleast_1d(ds[self.d["member"]].values)) if self.d["member"] else [None]
        lev = self.d["level"]
        self.levels = np.atleast_1d(np.asarray(ds[lev].values, float)) if lev else np.array([])
        self.level_scale = 0.01 if self.levels.size and self.levels.max() > 2000 else 1.0     # Pa -> hPa
        ch = self.d["channel"]
        self.channels = [str(c) for c in np.atleast_1d(ds[ch].values)] if ch and ds[ch].dtype.kind in "OUS" else []
        self.vars = [v for v in ds.data_vars if {self.d["lat"], self.d["lon"]} <= set(ds[v].dims)]

    # ------------------------------------------------------------------ finding a target
    def find(self, qty: str, level, idx: int, explicit: str | None = None):
        if explicit is not None:
            name, _, lv = explicit.partition("@")
            lvv = float(lv) if lv else None
            if name in self.channels:
                return Loc(idx, self._channel_var(), None, name)
            if name in self.vars:
                if lvv is not None:
                    return self._at_level(idx, name, lvv)
                return Loc(idx, name)
            return None
        if level is not None and qty in CHANNEL:            # channel style: z500, t850 (variable or channel value)
            names = [f"{CHANNEL[qty]}{level}"]
            for n in names:
                hit = _find(self.vars, [n])
                if hit and not self._has_level(hit):
                    return Loc(idx, hit)
                hit = _find(self.channels, [n])
                if hit:
                    return Loc(idx, self._channel_var(), None, hit)
        if level is not None:                               # on pressure levels
            for n in NAMES[qty]:
                hit = _find(self.vars, [n])
                if hit and self._has_level(hit):
                    loc = self._at_level(idx, hit, level)
                    if loc:
                        return loc
            return None
        for n in NAMES[qty]:                                # single-level fields
            hit = _find(self.vars, [n])
            if hit and not self._has_level(hit):
                return Loc(idx, hit)
            hit = _find(self.channels, [n])
            if hit:
                return Loc(idx, self._channel_var(), None, hit)
        return None

    def _has_level(self, var):
        return bool(self.d["level"]) and self.d["level"] in self.ds[var].dims

    def _at_level(self, idx, var, level_hpa):
        if not self._has_level(var):
            return None
        want = level_hpa / self.level_scale
        k = np.flatnonzero(np.isclose(self.levels, want))
        return Loc(idx, var, float(self.levels[k[0]])) if len(k) else None

    def _channel_var(self):
        return [v for v in self.vars if self.d["channel"] in self.ds[v].dims][0]

    def has_init(self, init):
        return self.inits is None or init in self.inits

    # ------------------------------------------------------------------ reading
    def read(self, loc: Loc, init, member, leads_h) -> tuple[np.ndarray, np.ndarray]:
        """(values (n, lat, lon) float64 at the leads this source has, the boolean mask of leads_h it covered)."""
        da = self.ds[loc.var]
        sel = {}
        if loc.channel is not None:
            sel[self.d["channel"]] = loc.channel
        if loc.level is not None:
            sel[self.d["level"]] = loc.level
        if self.d["member"] and self.d["member"] in da.dims and member is not None:
            sel[self.d["member"]] = member
        if self.inits is not None and self.d["init"] in da.dims and self.time_dim is None:
            sel[self.d["init"]] = init
        da = da.sel(sel) if sel else da
        have = np.isin(np.round(leads_h, 6), np.round(self.leads, 6))
        if not have.any():
            return np.empty((0,)), have
        pos = [int(np.flatnonzero(np.isclose(self.leads, h))[0]) for h in np.asarray(leads_h)[have]]
        tdim = self.d["lead"] if self.d["lead"] in da.dims else (self.time_dim if self.time_dim in da.dims else
                                                                  ("valid_time" if "valid_time" in da.dims else None))
        if tdim is not None:
            da = da.isel({tdim: pos})
        else:
            da = da.expand_dims("_lead")
        extra = [d for d in da.dims if d not in (tdim or "_lead", self.d["lat"], self.d["lon"]) and da.sizes[d] == 1]
        if extra:
            da = da.isel({d: 0 for d in extra})
        rest = [d for d in da.dims if d not in (tdim or "_lead", self.d["lat"], self.d["lon"])]
        if rest:
            raise ConvertError(f"{self.label}: {loc.var} has extra dimensions {rest}; select them first or use --map")
        da = da.transpose(tdim or "_lead", self.d["lat"], self.d["lon"])
        return np.asarray(da.values, np.float64), have


# ---------------------------------------------------------------------------------------------- opening
def _kind(path: str, fmt: str) -> str:
    if fmt != "auto":
        return fmt
    p = path.rstrip("/").lower()
    if p.endswith((".zarr", ".zarr.zip")) or (Path(path).is_dir() and any((Path(path) / f).exists() for f in (".zgroup", ".zmetadata", "zarr.json"))):
        return "zarr"
    if p.endswith((".grib", ".grib2", ".grb", ".grb2", ".grib1")) or ".pgrb2" in p:
        return "grib"
    if Path(path).is_file():
        with open(path, "rb") as f:
            head = f.read(8)
        if head[:4] == b"GRIB":
            return "grib"
        if head[:4] in (b"CDF\x01", b"CDF\x02", b"\x89HDF"):
            return "netcdf"
    if p.endswith((".nc", ".nc4", ".netcdf", ".h5")):
        return "netcdf"
    raise ConvertError(f"{path}: cannot tell the format; use --format zarr|netcdf|grib")


def open_sources(paths, fmt: str = "auto", init=None, storage_options=None) -> list[Source]:
    try:
        import xarray as xr
    except ImportError as e:
        raise ConvertError('wxfidelity convert needs xarray: pip install "wxfidelity[convert]"') from e
    expanded = []
    for p in paths:
        hits = sorted(_glob.glob(p)) if any(c in p for c in "*?[") and "://" not in p else [p]
        if not hits:
            raise ConvertError(f"{p}: no such file")
        expanded += hits
    io = np.datetime64(init, "s") if init else None
    out = []
    for p in expanded:
        k = _kind(p, fmt)
        if k == "zarr":
            kw = {"storage_options": storage_options} if storage_options and "://" in p else {}
            ds = xr.open_dataset(p, engine="zarr", chunks=None, decode_timedelta=True, **kw)
            out.append(Source(ds, Path(p).name, io))
        elif k == "netcdf":
            out.append(Source(xr.open_dataset(p, decode_timedelta=True), Path(p).name, io))
        elif k == "grib":
            try:
                import cfgrib
            except ImportError as e:
                raise ConvertError('GRIB needs cfgrib and eccodes: pip install "wxfidelity[convert]"') from e
            import warnings
            with warnings.catch_warnings():                # cfgrib's own merge warnings are not the user's concern
                warnings.simplefilter("ignore")
                dsets = cfgrib.open_datasets(p, backend_kwargs={"indexpath": ""}, decode_timedelta=True)
            for j, ds in enumerate(dsets):
                if any(d in ds.dims or d in ds.coords for d in ("latitude", "lat")):
                    out.append(Source(ds, f"{Path(p).name}[{j}]", io))
        else:
            raise ConvertError(f"unknown format {k!r}")
    return out


# ---------------------------------------------------------------------------------------------- units and grid
def _units_rule(target: str, units: str, sample: np.ndarray):
    """(scale, offset, note) that brings a field to the units of docs/DATA.md."""
    u = (units or "").lower().replace(" ", "").replace("**", "").replace("^", "")
    med = float(np.nanmedian(sample)) if np.isfinite(sample).any() else np.nan
    q = target.rstrip("0123456789") if target not in ("t2m", "u10m", "v10m", "tp06") else target
    if q == "z":
        if u in ("m2s-2", "m2/s2", "m2s2", "m+2s-2", "j/kg", "jkg-1") or (not u and med > (20000 if target == "z500" else 5000)) or med > 20000:
            return 1 / G, 0.0, "geopotential / 9.80665"
        if u in ("dam", "decameter", "decametre") or 30 < med < 700:
            return 10.0, 0.0, "decametres x 10"
        return 1.0, 0.0, ""
    if target == "msl":
        if u in ("hpa", "mb", "mbar", "millibar") or med < 2000:
            return 100.0, 0.0, "hPa x 100"
        return 1.0, 0.0, ""
    if q == "t" or target == "t2m":
        if u in ("degc", "c", "°c", "celsius", "degreesc", "degree_celsius") or med < 150:
            return 1.0, 273.15, "deg C + 273.15"
        return 1.0, 0.0, ""
    if q == "q":
        if u in ("g/kg", "gkg-1", "g kg-1") or med > 0.1:
            return 1e-3, 0.0, "g/kg / 1000"
        return 1.0, 0.0, ""
    if target == "tp06":
        if u in ("mm", "kgm-2", "kg/m2", "mm/6h") or (not u and float(np.nanpercentile(sample, 99.9)) > 1.0):
            return 1e-3, 0.0, "mm / 1000"
        return 1.0, 0.0, ""
    return 1.0, 0.0, ""


def _grid(src: Source):
    """(row order, column roll, output latitudes) that bring the source grid to 0.25 degrees, 90 -> -90, 0 -> 359.75."""
    lat, lon = src.lat, src.lon
    dlat = float(np.median(np.abs(np.diff(lat)))) if len(lat) > 1 else 0
    dlon = float(np.median(np.abs(np.diff(lon)))) if len(lon) > 1 else 0
    if not (np.isclose(dlat, 0.25) and np.isclose(dlon, 0.25) and len(lon) == 1440 and len(lat) in (720, 721)):
        raise ConvertError(f"{src.label}: grid {len(lat)} x {len(lon)} at {dlat:g} x {dlon:g} deg; wxfidelity needs the 0.25 deg "
                           "ERA5 grid (721 x 1440). Regrid first (e.g. xesmf or CDO remapbil), then convert")
    flip = lat[0] < lat[-1]
    lat_out = lat[::-1] if flip else lat
    lon_m = np.mod(lon, 360.0)
    roll = -int(np.argmin(lon_m))
    lon_out = np.roll(lon_m, roll)
    if not np.allclose(lon_out, LON) or not (np.allclose(lat_out, LAT) or np.allclose(lat_out, LAT[:720])):
        raise ConvertError(f"{src.label}: grid is 0.25 deg but not aligned with the ERA5 grid (lat {lat_out[0]:g}..{lat_out[-1]:g}, "
                           f"lon {lon_out[0]:g}..{lon_out[-1]:g}); regrid to the ERA5 cell centres first")
    return flip, roll, lat_out, bool(np.any(lon < 0))


# ---------------------------------------------------------------------------------------------- the plan
@dataclass
class Plan:
    model: str
    sources: list
    locs: dict = field(default_factory=dict)          # target -> [Loc in every source that has it]
    snapshots: bool = False
    tp: str | None = None                            # None | "interval" | "accumulated"
    inits: list = field(default_factory=list)
    members: list = field(default_factory=list)
    leads: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    grid: dict = field(default_factory=dict)

    def summary(self, cfg: Config, out: str | None = None) -> dict:
        files = [str(_path(cfg, self.model, i, k, out)) for i in self.inits for k in range(len(self.members))]
        per_file = gb_per_file(len(self.leads), self.snapshots, bool(self.tp))
        return {"model": self.model, "sources": [s.label for s in self.sources],
                "mapping": {t: ls[0].label(self.sources) for t, ls in self.locs.items()},
                "snapshots": self.snapshots, "precipitation": self.tp, "grid": self.grid,
                "start_dates": [_tag(i) for i in self.inits], "members": len(self.members),
                "leads": {"first": int(self.leads[0]), "last": int(self.leads[-1]), "count": len(self.leads)} if self.leads else {},
                "files": files, "disk_gb_estimate": round(per_file * len(files), 2), "warnings": self.warnings}


def _tag(t) -> str:
    return dt.datetime.utcfromtimestamp(int(np.datetime64(t, "s").astype(int))).strftime("%Y%m%dT%H%M%SZ")


def _path(cfg: Config, model, init, k, out):
    if out:
        return Path(out) / cfg.forecasts.template_for(model).format(model=model, init=_tag(init), member=f"m{k:03d}")
    return Path(cfg.forecasts.location(model, _tag(init), f"m{k:03d}"))


def plan(cfg: Config, model: str, sources: list[Source], mapping=None, inits=None, members=None, tp=None,
         allow_short: bool = False) -> Plan:
    from .registry import Model, _checked
    _checked(Model(model, model, "point"))
    mapping = dict(mapping or {})
    p = Plan(model, sources)
    want = {**TARGETS, **SNAP_TARGETS}
    for t, (q, lev) in want.items():
        locs = [loc for i, s in enumerate(sources) if (loc := s.find(q, lev, i, mapping.get(t)))]
        if locs:
            p.locs[t] = locs
    missing = [t for t in TARGETS if t not in p.locs]
    if missing:
        found = sorted({v for s in sources for v in s.vars + s.channels})
        raise ConvertError(f"cannot find {', '.join(missing)} in the sources (they hold: {', '.join(found[:40])}"
                           f"{' ...' if len(found) > 40 else ''}); name them with --map, e.g. --map {missing[0]}=NAME"
                           + ("@LEVEL" if TARGETS[missing[0]][1] else ""))
    snap_missing = [t for t in SNAP_TARGETS if t not in p.locs]
    p.snapshots = not snap_missing
    if snap_missing:
        p.warnings.append(f"no {', '.join(snap_missing)}: the balance-snapshot group is not written, so the thermal-wind "
                          "balance, PCS and HMAS will be undefined (add these pressure levels to the model output)")
        for t in SNAP_TARGETS:
            p.locs.pop(t, None)
    # precipitation
    if "tp06" in mapping:
        name = mapping["tp06"]
        p.locs["tp06"] = [Loc(i, name) for i, s in enumerate(sources) if name in s.vars]
        p.tp = tp or "interval"
    else:
        hit = [Loc(i, v) for i, s in enumerate(sources) if (v := _find(s.vars, TP_INTERVAL)) and not s._has_level(v)]
        if hit:
            p.locs["tp06"], p.tp = hit, "interval"
        else:
            hit = [Loc(i, v) for i, s in enumerate(sources) if (v := _find(s.vars, TP_ACCUM)) and not s._has_level(v)]
            if hit and tp:
                p.locs["tp06"], p.tp = hit, tp
            elif hit:
                p.warnings.append(f"precipitation {hit[0].var!r} found but its accumulation is unknown: pass --tp accumulated "
                                  "(since the start) or --tp interval (per 6 h) to include it; rain scores are skipped")
            else:
                p.warnings.append("no precipitation: the rain scores are skipped (optional)")
    # grid (every source must be on the same 0.25 deg grid)
    g = {s.label: _grid(s) for s in sources}
    first = next(iter(g.values()))
    p.grid = {"latitudes_flipped": bool(first[0]), "longitudes_rolled": bool(first[3]), "rows": int(len(first[2]))}
    # start dates
    have = sorted({np.datetime64(t, "s") for s in sources if s.inits is not None for t in s.inits})
    if not have:
        raise ConvertError("the sources have no start-date coordinate (time / init_time); pass --init YYYY-MM-DDTHH")
    if inits:
        req = [np.datetime64(_parse(i), "s") for i in inits]
        absent = [i for i in req if i not in have]
        if absent:
            raise ConvertError(f"start dates {', '.join(_tag(i) for i in absent)} are not in the sources (they hold {_tag(have[0])}..{_tag(have[-1])})")
        p.inits = req
    else:
        p.inits = have
        reg = set(cfg.registry.inits)
        if reg:
            extra = [i for i in have if _tag(i) not in reg]
            if extra:
                p.warnings.append(f"{len(extra)} start date(s) are not in the registry (e.g. {_tag(extra[0])}); they are converted "
                                  "but not analysed unless the registry lists them")
            notyet = sorted(reg - {_tag(i) for i in have})
            if notyet:
                p.warnings.append(f"{len(notyet)} registry start date(s) are not in the sources (e.g. {notyet[0]}): "
                                  "the model is compared on the dates it has")
    # members
    mem = []
    for s in sources:
        for m in s.members:
            if m not in mem:
                mem.append(m)
    mem = [m for m in mem if m is not None] or [None]
    if members:
        mem = mem[:int(members)]
    p.members = mem
    # leads
    lead_sets = []
    for t in TARGETS:
        hs = set()
        for loc in p.locs[t]:
            hs |= {float(h) for h in sources[loc.source].leads}
        lead_sets.append(hs)
    common = set.intersection(*lead_sets)
    from .validate import _era5_leads                 # the stages need the leads of the ERA5 files (0..360 h every 6 h)
    std = [float(h) for h in _era5_leads(cfg, _tag(p.inits[0]))]
    if std != [float(h) for h in STANDARD_LEADS]:
        step = sorted({b - a for a, b in zip(std, std[1:])})
        p.warnings.append(f"the leads follow this setup's ERA5 files ({std[0]:g}..{std[-1]:g} h every {'/'.join(f'{x:g}' for x in step)} h) "
                          "rather than the standard 0..360 h every 6 h (the demo's ERA5 files are daily)")
    lacking = [h for h in std if h not in common]
    if lacking:
        last = max(common) if common else 0
        reached = [h for h in std if h <= last]
        if reached and all(h in common for h in reached) and len(reached) >= 2:
            # a shorter forecast with the first leads of the ERA5 files: scored at the leads it reaches
            from .validate import reach_note
            p.warnings.append(reach_note(last, std[-1]))
            p.leads = reached
        else:
            msg = (f"leads {', '.join(f'{h:g}' for h in lacking[:6])}{' ...' if len(lacking) > 6 else ''} h are missing "
                   f"(wxfidelity needs 0, 6, 12, ... h without gaps, the leads of the ERA5 files, up to 360 h)")
            if not allow_short:
                raise ConvertError(msg + "; --allow-short writes the leads there are, for checking a conversion only "
                                   "(the stages refuse such files)")
            p.warnings.append(msg + " (written anyway: --allow-short)")
            p.leads = [h for h in std if h in common]
    else:
        p.leads = std
    if p.snapshots and not [h for h in SNAPSHOT_LEADS if float(h) in p.leads]:
        p.snapshots = False
        p.warnings.append("no snapshot leads (72, 120, 360 h) in the forecasts: the balance-snapshot group is not written")
        for t in SNAP_TARGETS:
            p.locs.pop(t, None)
    return p


def gb_per_file(n_leads: int, snapshots: bool = True, precipitation: bool = False) -> float:
    """Upper estimate of one converted file: float32 maps at ~2x compression (real fields)."""
    maps = n_leads * (len(FORECAST_VARS) + (1 if precipitation else 0)) + (27 if snapshots else 0)
    return maps * 721 * 1440 * 4 / 2 / 1e9


def _parse(s: str) -> dt.datetime:
    from .prepare.era5 import parse_init
    return parse_init(s)


# ---------------------------------------------------------------------------------------------- converting
def _series(p: Plan, target: str, init, member, leads, required: bool = True) -> np.ndarray:
    """One target at the given leads, on the output grid: (lead, lat, lon); NaN where no source has it (if not
    required)."""
    leads = np.asarray(leads, float)
    out, filled = None, np.zeros(len(leads), bool)
    for loc in p.locs[target]:
        s = p.sources[loc.source]
        if not s.has_init(init) or filled.all():
            continue
        mem = member if member in s.members else (s.members[0] if s.members != [None] else None)
        vals, have = s.read(loc, init, mem, leads)
        new = have & ~filled
        if not new.any():
            continue
        flip, roll, _, _ = _grid(s)
        if flip:
            vals = vals[:, ::-1]
        if roll:
            vals = np.roll(vals, roll, axis=-1)
        if out is None:
            out = np.full((len(leads),) + vals.shape[1:], np.nan)
        out[new] = vals[np.flatnonzero(new[have])]
        filled |= new
    if required and not filled.all():
        raise ConvertError(f"{target}: no values at leads {', '.join(f'{h:g}' for h in leads[~filled][:6])} h for {_tag(init)}")
    if out is None:
        raise ConvertError(f"{target}: no values for {_tag(init)}")
    return out


def convert(cfg: Config, model: str, sources: list[Source], mapping=None, inits=None, members=None, tp=None,
            out=None, overwrite=False, dry_run=False, allow_short=False, digits=None) -> dict:
    p = plan(cfg, model, sources, mapping, inits, members, tp, allow_short)
    res = p.summary(cfg, out)
    res["written"], res["skipped"], res["units"] = [], [], {}
    if dry_run:                                       # the unit conversions, from one lead of the first file
        h = p.leads[min(1, len(p.leads) - 1):][len(p.leads[1:]) // 2] if len(p.leads) > 1 else p.leads[0]
        for t in [*FORECAST_VARS, *(SNAPSHOT_VARS if p.snapshots else ())]:
            hh = [x for x in SNAPSHOT_LEADS if float(x) in p.leads][0] if t in SNAPSHOT_VARS else h
            try:
                _apply_units(p, t, _series(p, t, p.inits[0], p.members[0], [hh]), res["units"])
            except ConvertError as e:
                p.warnings.append(str(e))
        return res
    from . import __version__
    snap_leads = [h for h in SNAPSHOT_LEADS if float(h) in p.leads]
    for i in p.inits:
        for k, m in enumerate(p.members):
            path = _path(cfg, model, i, k, out)
            if path.exists() and not overwrite:
                res["skipped"].append(str(path)); continue
            first = _series(p, "z500", i, m, p.leads)
            lat_rows = _grid(p.sources[p.locs["z500"][0].source])[2]
            notes = {}
            with ForecastWriter(path, FORECAST_VARS, [int(h) for h in p.leads], SNAPSHOT_VARS if p.snapshots else (),
                                lat=lat_rows, snap_leads=snap_leads, precipitation=p.tp is not None, digits=digits) as w:
                for t in FORECAST_VARS:
                    a = first if t == "z500" else _series(p, t, i, m, p.leads)
                    a = _apply_units(p, t, a, notes)
                    w.write_variable(t, a)
                if p.snapshots:
                    for t in SNAPSHOT_VARS:
                        w.write_snapshot(t, _apply_units(p, t, _series(p, t, i, m, snap_leads), notes))
                if p.tp is not None:
                    tp06, avail = _precip(p, i, m, notes)
                    w.write_precipitation(tp06, avail)
                info = {"wxfidelity_version": __version__, "sources": res["sources"], "mapping": res["mapping"], "units": notes,
                        "grid": p.grid, "member": None if m is None else str(m), "precipitation": p.tp}
                w.d.setncattr("conversion_json", json.dumps(info, default=str))
                w.d.setncattr("prediction_object", "converted")
                w.d.setncattr("inference_provenance_json", json.dumps({"seed": -1, "source": res["sources"]}))
            res["written"].append(str(path)); res["units"] = notes
    return res


def _apply_units(p: Plan, t: str, a: np.ndarray, notes: dict) -> np.ndarray:
    loc = p.locs[t][0]; s = p.sources[loc.source]
    units = str(s.ds[loc.var].attrs.get("units", "")) if loc.channel is None else ""
    if t not in notes:
        sample = (a[1:] if len(a) > 1 else a).ravel()[::97]          # every lead but the first (rain is 0 there)
        scale, offset, note = _units_rule(t, units, sample)
        notes[t] = {"scale": scale, "offset": offset, "note": note, "source_units": units}
    r = notes[t]
    return a * r["scale"] + r["offset"] if (r["scale"] != 1.0 or r["offset"] != 0.0) else a


def _precip(p: Plan, init, member, notes):
    """tp06 (lead, lat, lon) in m and its availability, from 6-hour totals or from totals accumulated since the start."""
    leads = np.asarray(p.leads, float)
    raw = _series(p, "tp06", init, member, leads, required=False)
    if p.tp == "interval":
        vals = raw
    else:
        vals = np.full_like(raw, np.nan)
        for j, h in enumerate(leads):
            prev = np.flatnonzero(np.isclose(leads, h - 6))
            if h == 6 and (not len(prev) or not np.isfinite(raw[prev[0]]).all()):
                vals[j] = raw[j]                                  # accumulation from 0 h to 6 h
            elif len(prev):
                vals[j] = raw[j] - raw[prev[0]]
    avail = np.isfinite(vals).reshape(len(leads), -1).all(-1) & (leads > 0)
    vals = _apply_units(p, "tp06", np.where(np.isfinite(vals), vals, 0.0), notes)
    return np.maximum(vals, 0.0), avail


def print_result(r: dict, dry_run: bool = False):
    print(f"{r['model']}: {len(r['sources'])} source(s); {len(r['start_dates'])} start date(s) x {r['members']} member(s); "
          f"leads {r['leads']['first']}..{r['leads']['last']} h ({r['leads']['count']})")
    print("  mapping: " + ", ".join(f"{t} <- {v}" for t, v in r["mapping"].items()))
    for t, u in (r.get("units") or {}).items():
        if u["note"]:
            print(f"  units: {t}: {u['note']}")
    g = r["grid"]
    print(f"  grid: {g['rows']} rows" + (", latitudes flipped" if g["latitudes_flipped"] else "") + (", longitudes rolled to 0..359.75" if g["longitudes_rolled"] else ""))
    print(f"  balance snapshots: {'yes' if r['snapshots'] else 'no'}; precipitation: {r['precipitation'] or 'no'}")
    for w in r["warnings"]:
        print(f"  warning: {w}")
    if dry_run:
        print(f"dry run: would write {len(r['files'])} file(s) (~{r['disk_gb_estimate']:g} GB), e.g. {r['files'][0]}")
    else:
        print(f"wrote {len(r['written'])} file(s)" + (f", skipped {len(r['skipped'])} existing (use --overwrite)" if r["skipped"] else "")
              + (f", e.g. {r['written'][0]}" if r["written"] else "") + "; next: wxfidelity validate " + r["model"])
