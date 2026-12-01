"""Extremes stage: per forecast file -> events_a/per_file/{name}.npz and events_a/tc/{name}.json.

  * 2 m temperature tails against the trend-aware reference (reference/t2m_reference/d{doy}_h{HH}.npz; built by
    ``wxfidelity prepare reference``): standardised anomalies z = (T - mu)/sigma, warm (z) and cold (-z) tails, weighted
    sufficient statistics on all points and on the observed tail z_a >= 2 per region (21 land regions + global land) and
    lead day 1..10, the 0.5-sigma binned mean error, and out-of-record points beyond the local 1990-2023 record
  * 10 m wind: the same statistics on the regional ERA5 99th-percentile set at each valid time (no land mask)
  * rainfall: daily totals from four tp06 against CMORPH (reference/cmorph/cmorph_YYYYMMDD.nc) on its 60S-60N grid,
    FSS counts at 1, 5, 11, 21-cell windows (50 and 100 mm) and frequency bias
  * first-pass tropical-cyclone tracker: every IBTrACS storm present at lead 0 (not extratropical) followed separately
    in the forecast and in ERA5 by the MSLP minimum within 500 km of the tracker's own previous centre (250 km at lead
    0), with vmax within 300 km and the position error against the best track; tracking stops when IBTrACS does.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import time
from importlib import resources
from pathlib import Path

import netCDF4 as nc
import numpy as np
import torch
import torch.nn.functional as F

from ..config import Config
from ..constants import LAT, LON, NLAT, NLON
from ..io.results import save_npz, write_text
from ..io.storage import open_store
from ..sphere.grid import W_ROW, to_721
from ._runner import Runner

BINS = np.arange(0.0, 6.01, 0.5)
FSS_WINDOWS = (1, 5, 11, 21)
TC_SEARCH_KM = 500.0
TC_WIND_KM = 300.0
W2D = np.broadcast_to(W_ROW[:, None], (NLAT, NLON)).astype(np.float64)
LAT2 = np.broadcast_to(LAT[:, None], (NLAT, NLON))
LON2 = np.broadcast_to(LON[None, :], (NLAT, NLON))


def load_regions(path: Path | None = None) -> dict:
    """The 21 fixed land regions {name: [lat_min, lat_max, lon_min, lon_max]} (packaged data/regions.json)."""
    text = Path(path).read_text() if path else resources.files("wxfidelity.data").joinpath("regions.json").read_text()
    return json.loads(text)["regions"]


def region_mask(box):
    la0, la1, lo0, lo1 = box
    lat = LAT[:, None]; lon = LON[None, :]
    lon_ok = ((lon >= lo0) & (lon <= lo1)) | ((lon + 360 >= lo0) & (lon + 360 <= lo1))
    return (lat >= la0) & (lat <= la1) & lon_ok


class Context:
    """Reference data of the extremes stage, loaded once per run."""

    def __init__(self, cfg: Config):
        ref = Path(cfg.paths.reference)
        self.ref = ref
        self.regions = load_regions(ref / "regions.json" if (ref / "regions.json").exists() else None)
        with nc.Dataset(ref / "era5_static.nc") as d:
            land = np.array(d["lsm"][:], dtype=np.float32) >= 0.5
            assert np.isclose(d["latitude"][0], 90)
        self.land = land
        self.masks = {k: region_mask(v) & land for k, v in self.regions.items()}
        self.masks["global_land"] = land.copy()
        self.mask_region_only = {k: region_mask(v) for k, v in self.regions.items()}
        self.cmorph_dir = ref / "cmorph"
        self._tracks = None

    def t2m_reference(self, valid: dt.datetime):
        """mu, sigma, tmin, tmax (K) at a valid time from the trend-aware reference."""
        day = valid.timetuple().tm_yday
        with np.load(self.ref / "t2m_reference" / f"d{day:03d}_h{valid.hour:02d}.npz") as r:
            mu = r["a"].astype(np.float64) + r["b"].astype(np.float64) * (valid.year - int(r["centre_year"]))
            return mu, r["sigma"].astype(np.float64), r["tmin"].astype(np.float64), r["tmax"].astype(np.float64)

    def t2m_records(self, valid: dt.datetime):
        """Local records over other periods of years (``wxfidelity prepare reference records``): (periods (P, 2), tmin,
        tmax (P, lat, lon)) at a valid time, or None when there is no such file."""
        path = self.ref / "t2m_records" / f"d{valid.timetuple().tm_yday:03d}_h{valid.hour:02d}.npz"
        if not path.exists():
            return None
        with np.load(path) as r:
            return r["periods"].astype(int), r["tmin"].astype(np.float64), r["tmax"].astype(np.float64)

    @property
    def tracks(self):
        if self._tracks is None:
            self._tracks = load_tracks(self.ref / "ibtracs.csv")
        return self._tracks


def tail_stats(za, zf, w, mask):
    """Weighted sufficient statistics on a mask; w are cell-area weights:
    [sum w, sum w a, sum w f, sum w a^2, sum w f^2, sum w a f, count]."""
    m = mask & np.isfinite(za) & np.isfinite(zf)
    ww = w[m]; a = za[m]; f = zf[m]
    if ww.size == 0:
        return np.zeros(7)
    return np.array([ww.sum(), (ww * a).sum(), (ww * f).sum(), (ww * a * a).sum(), (ww * f * f).sum(), (ww * a * f).sum(), m.sum()])


def binned_error(za, zf, w, mask):
    """Area-weighted sum of (zf - za) and weight per 0.5-sigma bin of za (bins 0..6, last open)."""
    m = mask & np.isfinite(za) & np.isfinite(zf)
    idx = np.clip(np.digitize(za[m], BINS) - 1, 0, len(BINS) - 1)
    ok = za[m] >= 0
    s = np.bincount(idx[ok], weights=(w[m] * (zf[m] - za[m]))[ok], minlength=len(BINS))
    n = np.bincount(idx[ok], weights=w[m][ok], minlength=len(BINS))
    return np.stack([s, n])


def temperature_extremes(fc_t2m, era_t2m, init_dt, leads, ctx: Context):
    out = {}
    for i, h in enumerate(leads):
        if h == 0 or h > 240 or h % 24:
            continue
        valid = init_dt + dt.timedelta(hours=int(h))
        mu, sig, tmin, tmax = ctx.t2m_reference(valid)
        za = (era_t2m[i] - mu) / sig
        zf = (fc_t2m[i] - mu) / sig
        rec_hi = era_t2m[i] > tmax
        rec_lo = era_t2m[i] < tmin
        for sign, name in ((1.0, "warm"), (-1.0, "cold")):
            a, f = sign * za, sign * zf
            rec = rec_hi if sign > 0 else rec_lo
            delta = sign * (era_t2m[i] - (tmax if sign > 0 else tmin))
            for reg, mask in ctx.masks.items():
                key = f"{name}/{reg}/d{h // 24}"
                out[f"t2m_all/{key}"] = tail_stats(a, f, W2D, mask)
                out[f"t2m_tail2/{key}"] = tail_stats(a, f, W2D, mask & (a >= 2))
                out[f"t2m_bins/{key}"] = binned_error(a, f, W2D, mask)
                mr = mask & rec
                err = sign * (fc_t2m[i] - era_t2m[i])
                out[f"t2m_record/{key}"] = np.array([W2D[mr].sum(), (W2D[mr] * delta[mr]).sum(), (W2D[mr] * err[mr]).sum(), mr.sum()])
    return out


def wind_extremes(fu, fv, eu, ev, leads, ctx: Context):
    out = {}
    for i, h in enumerate(leads):
        if h == 0 or h > 240 or h % 24:
            continue
        sf = np.hypot(fu[i], fv[i]); se = np.hypot(eu[i], ev[i])
        for reg, mask in ctx.mask_region_only.items():
            thr = np.quantile(se[mask], 0.99)
            m = mask & (se >= thr)
            out[f"wind_tail99/{reg}/d{h // 24}"] = np.array([W2D[m].sum(), (W2D[m] * se[m]).sum(), (W2D[m] * sf[m]).sum(),
                                                            (W2D[m] * se[m] ** 2).sum(), (W2D[m] * sf[m] ** 2).sum(), (W2D[m] * se[m] * sf[m]).sum(), m.sum(), thr])
            out[f"wind_all/{reg}/d{h // 24}"] = tail_stats(se, sf, W2D, mask)
    return out


# ---------------------------------------------------------------- tropical cyclones (first-pass tracker)
def load_tracks(path):
    rows = []
    with open(path) as fh:
        r = csv.reader(fh)
        hdr = next(r); next(r)
        ix = {k: hdr.index(k) for k in ["SID", "SEASON", "NAME", "ISO_TIME", "LAT", "LON", "WMO_WIND", "WMO_PRES", "USA_WIND", "USA_PRES", "TRACK_TYPE", "NATURE"]}
        for row in r:
            if int(row[ix["SEASON"]]) < 2024:
                continue
            t = row[ix["ISO_TIME"]]
            if not t.endswith(("00:00:00", "06:00:00", "12:00:00", "18:00:00")):
                continue
            p = row[ix["USA_PRES"]].strip() or row[ix["WMO_PRES"]].strip()
            wind = row[ix["USA_WIND"]].strip() or row[ix["WMO_WIND"]].strip()
            rows.append({"sid": row[ix["SID"]], "name": row[ix["NAME"]], "time": dt.datetime.strptime(t, "%Y-%m-%d %H:%M:%S"),
                         "lat": float(row[ix["LAT"]]), "lon": float(row[ix["LON"]]) % 360, "pres": float(p) if p else math.nan,
                         "wind_kt": float(wind) if wind else math.nan, "track_type": row[ix["TRACK_TYPE"]], "nature": row[ix["NATURE"]]})
    return rows


def great_circle_km(la1, lo1, la2, lo2):
    p1, p2 = np.deg2rad(la1), np.deg2rad(la2)
    dl = np.deg2rad(lo2 - lo1)
    return 6371.0 * np.arccos(np.clip(np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl), -1, 1))


def find_centre(msl, lat0, lon0, radius_km=TC_SEARCH_KM):
    """Minimum of MSLP within radius of (lat0, lon0): returns (lat, lon, pmin_Pa)."""
    rows = np.where(np.abs(LAT - lat0) <= radius_km / 111.0 + 0.5)[0]
    sub_d = great_circle_km(lat0, lon0, LAT2[rows], LON2[rows])
    m = sub_d <= radius_km
    if not m.any():
        return math.nan, math.nan, math.nan
    x = np.where(m, msl[rows], np.inf)
    k = np.unravel_index(np.argmin(x), x.shape)
    return float(LAT[rows[k[0]]]), float(LON[k[1]]), float(x[k])


def max_wind_near(u, v, lat0, lon0, radius_km=TC_WIND_KM):
    rows = np.where(np.abs(LAT - lat0) <= radius_km / 111.0 + 0.5)[0]
    m = great_circle_km(lat0, lon0, LAT2[rows], LON2[rows]) <= radius_km
    s = np.hypot(u[rows], v[rows])
    return float(s[m].max()) if m.any() else math.nan


def tc_diagnostics(fc, era, init_dt, leads, tracks):
    """Track each IBTrACS storm present at lead 0 independently in forecast and ERA5 (tracker uses own previous centre)."""
    by_sid = {}
    for r in tracks:
        by_sid.setdefault(r["sid"], []).append(r)
    out = []
    for sid, obs in by_sid.items():
        o0 = [r for r in obs if r["time"] == init_dt]
        if not o0 or o0[0]["nature"] in ("ET",):
            continue
        obs_t = {r["time"]: r for r in obs}
        pos = {"fc": (o0[0]["lat"], o0[0]["lon"]), "era": (o0[0]["lat"], o0[0]["lon"])}
        for i, h in enumerate(leads):
            if h > 240:
                break
            t = init_dt + dt.timedelta(hours=int(h))
            ob = obs_t.get(t)
            if ob is None:          # verify only within the observed lifetime; stop tracking at its end
                break
            rec = {"sid": sid, "name": o0[0]["name"], "track_type": o0[0]["track_type"], "lead": int(h),
                   "obs_lat": ob["lat"] if ob else math.nan, "obs_lon": ob["lon"] if ob else math.nan,
                   "obs_pres_hPa": ob["pres"] if ob else math.nan, "obs_wind_kt": ob["wind_kt"] if ob else math.nan}
            for src, fields in (("fc", fc), ("era", era)):
                la, lo, p = find_centre(fields["msl"][i], *pos[src], radius_km=TC_SEARCH_KM if h else 250.0)
                if np.isfinite(la):
                    pos[src] = (la, lo)
                rec[f"{src}_lat"], rec[f"{src}_lon"], rec[f"{src}_pmin_hPa"] = la, lo, p / 100 if np.isfinite(p) else math.nan
                rec[f"{src}_vmax"] = max_wind_near(fields["u10m"][i], fields["v10m"][i], la, lo) if np.isfinite(la) else math.nan
                rec[f"{src}_err_km"] = float(great_circle_km(la, lo, ob["lat"], ob["lon"])) if (ob and np.isfinite(la)) else math.nan
            out.append(rec)
    return out


# ---------------------------------------------------------------- rainfall vs CMORPH
def cmorph_day(cmorph_dir: Path, day: dt.date):
    p = Path(cmorph_dir) / f"cmorph_{day:%Y%m%d}.nc"
    if not p.exists():
        return None
    with nc.Dataset(p) as d:
        x = np.ma.filled(d["cmorph"][0].astype(np.float64), np.nan)
        lat = np.array(d["lat"][:])
    if lat[0] < lat[-1]:
        x = x[::-1]
    return x  # 480 x 1440, 59.875N -> 59.875S, cell centres at .125


def to_cmorph_grid(x721):
    """Average the 0.25-degree node grid onto CMORPH's half-offset 0.25-degree grid (mean of the 4 surrounding nodes)."""
    rows = np.where((LAT <= 60.0) & (LAT >= -60.0))[0]  # 90..-90 every 0.25 -> 60.0..-60.0 = 481 rows
    s = x721[rows]
    s = 0.5 * (s[:-1] + s[1:])
    return 0.5 * (s + np.roll(s, -1, axis=-1))


def fss_counts(fbin, obin, window):
    """Sums needed for the fractions skill score at a square window (cells), with zero padding."""
    if window == 1:
        pf, po = fbin, obin
    else:
        k = torch.ones(1, 1, window, window, dtype=torch.float64, device=fbin.device) / window ** 2
        pf = F.conv2d(fbin[None, None], k, padding=window // 2)[0, 0]
        po = F.conv2d(obin[None, None], k, padding=window // 2)[0, 0]
    return torch.stack([((pf - po) ** 2).sum(), (pf ** 2).sum(), (po ** 2).sum()]).cpu().numpy()


def rainfall(tp06, available, bounds, init_dt, leads, dev, cmorph_dir):
    out = {}
    L = list(leads)
    for dday in range(1, 11):
        end = 24 * dday
        need = [end - 18, end - 12, end - 6, end]
        if not all(h in L and available[L.index(h)] for h in need):
            continue
        if not all(tuple(bounds[L.index(h)]) == (h - 6, h) for h in need):
            raise ValueError(f"tp06 bounds not (h-6,h) at {need}")
        day = (init_dt + dt.timedelta(hours=end - 24)).date()
        obs = cmorph_day(cmorph_dir, day)
        if obs is None:
            continue
        tot = sum(tp06[L.index(h)] for h in need) * 1000.0      # m -> mm/day
        f = to_cmorph_grid(tot)
        ok = np.isfinite(obs)
        wlat = np.cos(np.deg2rad(np.linspace(59.875, -59.875, 480)))[:, None] * np.ones((1, 1440))
        for thr in (50.0, 100.0):
            fb = torch.as_tensor(np.where(ok, f >= thr, 0).astype(np.float64), device=dev)
            ob = torch.as_tensor(np.where(ok, obs >= thr, 0).astype(np.float64), device=dev)
            for wdw in FSS_WINDOWS:
                out[f"rain_fss/{int(thr)}/w{wdw}/d{dday}"] = fss_counts(fb, ob, wdw)
            out[f"rain_freq/{int(thr)}/d{dday}"] = np.array([(wlat * (f >= thr) * ok).sum(), (wlat * (obs >= thr) * ok).sum(), (wlat * ok).sum()])
        out[f"rain_mean/d{dday}"] = np.array([(wlat * np.where(ok, f, 0)).sum(), (wlat * np.where(ok, obs, 0)).sum(), (wlat * ok).sum()])
    return out


# ---------------------------------------------------------------- per file
def _dataset(source):
    if isinstance(source, (bytes, bytearray, memoryview)):
        return nc.Dataset("mem.nc", memory=bytes(source))
    return nc.Dataset(str(source))


def read_event_fields(source):
    """The surface fields of the extremes stage up to 240 h (float64) and the precipitation group, on the 721-row grid."""
    with _dataset(source) as d:
        leads = np.array(d["lead_hours"][:], dtype=int)
        lat = np.array(d["latitude"][:], float)
        n = len([h for h in leads if h <= 240])
        fc = {v: to_721(np.array(d[v][:n], dtype=np.float64), lat) for v in ("t2m", "msl", "u10m", "v10m")}
        rain = None
        if "precipitation" in d.groups and "tp06" in d["precipitation"].variables:
            g = d["precipitation"]
            rain = (to_721(np.array(g["tp06"][:n], dtype=np.float64), lat), np.array(g["available"][:n]), np.array(g["forecast_period_bounds"][:n]))
    return leads[:n], fc, rain


def analyse(source, model, init, member, family, era_fields, dev, ctx: Context):
    init_dt = dt.datetime.strptime(init, "%Y%m%dT%H%M%SZ")
    leads, fc, rain = read_event_fields(source)
    n = len(leads)
    res = {"model": model, "init": init, "member": member, "family": family}
    res.update(temperature_extremes(fc["t2m"], era_fields["t2m"][:n], init_dt, leads, ctx))
    res.update(wind_extremes(fc["u10m"], fc["v10m"], era_fields["u10m"][:n], era_fields["v10m"][:n], leads, ctx))
    if rain is not None:
        res.update(rainfall(*rain, init_dt, leads, dev, ctx.cmorph_dir))
    tcs = tc_diagnostics(fc, {k: era_fields[k][:n] for k in ("msl", "u10m", "v10m")}, init_dt, leads, ctx.tracks)
    return res, tcs


def era_fields(cfg: Config, init: str) -> dict:
    with nc.Dataset(cfg.era5.verification.format(init=init)) as d:
        f = {"t2m": np.array(d["t2m"][:41], dtype=np.float64)}
    with nc.Dataset(cfg.era5.tc_surface.format(init=init)) as d:
        for v in ("msl", "u10m", "v10m"):
            f[v] = np.array(d[v][:41], dtype=np.float64)
    return f


def save(cfg: Config, res, tcs, name, runner: Runner | None = None):
    meta = {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}
    arr = {k: v for k, v in res.items() if isinstance(v, np.ndarray)}
    p = save_npz(cfg.layout.events_a_files / f"{name}.npz", arr, meta)
    q = write_text(cfg.layout.events_a_tc / f"{name}.json", json.dumps(tcs, default=float))
    if runner:
        runner.mirror(p); runner.mirror(q)


def run(cfg: Config, inits, models=None, members: str = "all", device: str | None = None, store=None, overwrite=False) -> int:
    reg = cfg.registry
    models = models or reg.forecasts
    store = store or open_store(cfg.forecasts)
    dev = device or cfg.numerics.device
    ctx = Context(cfg)
    runner = Runner(cfg, "events")
    for init in inits:
        ef = era_fields(cfg, init)
        for model, member in store.jobs(init, models):
            if members == "m000" and member != "m000":
                continue
            name = f"{model}_{init}_{member}"
            if runner.done(cfg.layout.events_a_files / f"{name}.npz", overwrite):
                continue
            t0 = time.time()
            try:
                src = store.read(model, init, member); t1 = time.time()
                res, tcs = analyse(src, model, init, member, reg.family[model], ef, dev, ctx); del src
                save(cfg, res, tcs, name, runner)
                print(f"[{init}] events {name}: read {t1 - t0:.0f}s analyse {time.time() - t1:.0f}s, {len(tcs)} TC rows", flush=True)
            except Exception as e:                                     # noqa: BLE001 - logged, the run carries on
                runner.failed(name, e)
    return runner.summary()
