"""Streaming stage: per forecast file -> run_a/per_file/{model}_{init}_{member}.npz; per start date the ERA5 record
run_a/per_file/era5_{init}_m000.npz.

Per lead (0..360 h, 6-hourly, identical to ERA5's):
  * grid-point RMSE, bias and ACC (9 variables x 4 latitude bands) and the Bonavita & Geer decomposition, on the GPU in
    float64 (definitions identical to ``wxfidelity.scores``); Aurora's padded south-pole row is masked
  * spherical-harmonic spectra E_f, C (with ERA5), and their climatological-anomaly versions, error energy, l = 0..359
  * 500 hPa kinetic energy and the geostrophy and divergence residuals; at the ERA5 snapshot leads (72, 120, 360 h)
    also the thermal-wind and hydrostatic residuals (t700/q700/t850 from the main fields at those leads)
Inputs: the forecast netCDF (variables (lead, lat, lon); group physical_balance_snapshots), ERA5 verification and
cyclone-surface files of the start date, the ERA5 balance snapshots, and the WB2 climatology at every valid time.
"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

import netCDF4 as nc
import numpy as np
import torch

from ..backends import torch_ops as gcore
from ..config import Config
from ..constants import BANDS, BG_VARS, CLIM_VARS, LAT, SPEC_VARS, VARS
from ..io.results import save_npz
from ._leads import check_prefix, pad
from ..io.storage import ForecastFields, open_store
from ..sphere.grid import area_mean, to_721
from ..sphere.sht import Spectral
from ._runner import Runner

SNAP_VARS = ["u850", "v850", "z850", "t500", "t600", "t700", "q500", "q600", "q850"]
REG_ROWS = {k: ((LAT >= lo) & (LAT <= hi)).astype(float) for k, (lo, hi) in BANDS.items()}


class ERA5Init:
    """ERA5 verification for one start date, the WB2 climatology at every valid time, and cached ERA5 spectra."""

    def __init__(self, cfg: Config, init: str, sp: Spectral):
        self.init = init
        e = cfg.era5
        t0 = dt.datetime.strptime(init, "%Y%m%dT%H%M%SZ")
        with nc.Dataset(e.verification.format(init=init)) as d:
            self.leads = np.array(d["lead_hours"][:], dtype=int)
            self.f = {v: np.array(d[v][:], dtype=np.float32) for v in CLIM_VARS}
            assert np.isclose(d["latitude"][0], 90) and np.isclose(d["longitude"][1] - d["longitude"][0], 0.25)
        with nc.Dataset(e.tc_surface.format(init=init)) as d:
            assert list(np.array(d["lead_hours"][:], dtype=int)) == list(self.leads)
            for v in ["msl", "u10m", "v10m"]:
                self.f[v] = np.array(d[v][:], dtype=np.float32)
        valid = [t0 + dt.timedelta(hours=int(h)) for h in self.leads]
        # WB2 'dayofyear' is the ordinal day 1..366 of the valid date (Feb 29 -> 60, non-leap Mar 1 -> 60 as in WB2)
        doy = np.array([v.timetuple().tm_yday for v in valid]); hour = np.array([v.hour for v in valid])
        self.clim = {}
        for v in CLIM_VARS:
            with nc.Dataset(e.climatology.format(var=v)) as d:
                hrs = list(np.array(d["hour"][:]))
                self.clim[v] = np.stack([np.array(d[v][hrs.index(h), k - 1], dtype=np.float32) for k, h in zip(doy, hour)])
        dev = sp.device
        self.g = {v: torch.as_tensor(self.f[v], dtype=torch.float64, device=dev) for v in self.f}
        self.gclim = {v: torch.as_tensor(self.clim[v], dtype=torch.float64, device=dev) for v in self.clim}
        for v in SPEC_VARS:
            self.f[v + "_clim"] = self.clim[v]
        self.spec = {}
        for v in SPEC_VARS:
            ca = sp.coeffs(self.f[v]); cc = sp.coeffs(self.f[v] - self.clim[v])
            self.spec[v] = {"coef": ca, "coef_anom": cc, "E": sp.energy(ca), "E_anom": sp.energy(cc)}
        self.snap = {}
        with nc.Dataset(e.balance.format(init=init)) as d:
            sl = list(np.array(d["lead_hours"][:], dtype=int))
            for v in SNAP_VARS:
                self.snap[v] = {h: np.array(d[v][sl.index(h)], dtype=np.float64) for h in sl}
            self.snap_leads = sl


def _truncated(era: "ERA5Init", n: int) -> "ERA5Init":
    """A view of the ERA5 reference on its first n leads (for a forecast that stops earlier)."""
    import copy
    e = copy.copy(era)
    e.leads = era.leads[:n]
    e.f = {k: v[:n] for k, v in era.f.items()}
    e.clim = {k: v[:n] for k, v in era.clim.items()}
    e.g = {k: v[:n] for k, v in era.g.items()}
    e.gclim = {k: v[:n] for k, v in era.gclim.items()}
    e.spec = {v: {kk: a[:n] for kk, a in d.items()} for v, d in era.spec.items()}
    last = int(e.leads[-1])
    e.snap_leads = [h for h in era.snap_leads if h <= last]
    e.snap = {v: {h: a for h, a in d.items() if h <= last} for v, d in era.snap.items()}
    return e


def read_forecast(source) -> ForecastFields:
    """A forecast netCDF (path or bytes) as ForecastFields; latitudes as stored (``to_721`` is applied later)."""
    if isinstance(source, ForecastFields):
        return source
    ds = nc.Dataset("mem.nc", memory=bytes(source)) if isinstance(source, (bytes, bytearray, memoryview)) else nc.Dataset(str(source))
    with ds as d:
        leads = np.array(d["lead_hours"][:], dtype=int)
        lat = np.array(d["latitude"][:], dtype=float)
        lon = np.array(d["longitude"][:], dtype=float)
        prov = json.loads(d.getncattr("inference_provenance_json")) if "inference_provenance_json" in d.ncattrs() else {}
        po = d.getncattr("prediction_object") if "prediction_object" in d.ncattrs() else ""
        fields = {v: np.array(d[v][:], dtype=np.float32) for v in VARS if v in d.variables}
        snap = {}
        if "physical_balance_snapshots" in d.groups:
            g = d["physical_balance_snapshots"]
            sl = list(np.array(g["lead_hours"][:], dtype=int))
            for v in g.variables:
                if v != "lead_hours":
                    snap[v] = {h: np.array(g[v][sl.index(h)], dtype=np.float64) for h in sl}
    return ForecastFields(leads, lat, lon, fields, snap, po, prov.get("seed", -1))


def analyse_fields(ff: ForecastFields, model: str, init: str, member: str, family: str, era: ERA5Init, sp: Spectral,
                   thermal_wind_temperature: str = "T") -> dict:
    out = {"model": model, "init": init, "member": member, "family": family}
    leads, lat, lon = ff.lead_hours, ff.lat, ff.lon
    if list(leads) != list(era.leads):
        raise ValueError(f"lead mismatch {leads[:3]}..{leads[-1]}")
    if not (np.isclose(lon[0], 0) and np.isclose(lon[1] - lon[0], 0.25) and len(lon) == 1440):
        raise ValueError("unexpected longitudes")
    out["prediction_object"] = ff.prediction_object
    out["seed"] = ff.seed
    fc = {v: to_721(x, lat) for v, x in ff.fields.items()}
    snap = {v: {h: to_721(x, lat) for h, x in d.items()} for v, d in ff.snapshots.items()}
    out["lead_hours"] = leads
    dev = sp.device
    T = lambda x: torch.as_tensor(x, dtype=torch.float64, device=dev)
    pole_ok = np.isfinite(fc["z500"][0]).all(axis=-1).astype(float)    # 0 for Aurora's padded south-pole row
    # ---------------- grid-point scores (GPU float64; definitions identical to wxfidelity.scores)
    for v in VARS:
        if v not in fc:
            continue
        f, a = T(fc[v]), era.g[v]
        for r, rows in REG_ROWS.items():
            out[f"rmse/{v}/{r}"] = gcore.rmse(f, a, rows * pole_ok).cpu().numpy()
            out[f"bias/{v}/{r}"] = gcore.area_mean(f - a, rows * pole_ok).cpu().numpy()
            if v in era.gclim:
                out[f"acc/{v}/{r}"] = gcore.acc(f, a, era.gclim[v], rows * pole_ok).cpu().numpy()
        if v in BG_VARS:
            for r in ("nhx", "tropics", "shx"):
                for k, x in gcore.bonavita_geer(f, a, era.gclim[v], REG_ROWS[r] * pole_ok).items():
                    out[f"bg/{v}/{r}/{k}"] = x.cpu().numpy()
        del f
    # ---------------- spectra (SH, l = 0..359); anomaly versions remove the WB2 climatology from both fields
    for v in SPEC_VARS:
        if v not in fc:
            continue
        cf = sp.coeffs(fc[v]); cfa = sp.coeffs(fc[v] - era.f[v + "_clim"])
        out[f"spec/{v}/Ef"] = sp.energy(cf).astype(np.float32)
        out[f"spec/{v}/C"] = sp.cross(cf, era.spec[v]["coef"]).astype(np.float32)
        out[f"spec/{v}/Ef_anom"] = sp.energy(cfa).astype(np.float32)
        out[f"spec/{v}/C_anom"] = sp.cross(cfa, era.spec[v]["coef_anom"]).astype(np.float32)
        out[f"spec/{v}/E_err"] = sp.energy(cf - era.spec[v]["coef"]).astype(np.float32)
        del cf, cfa
    # ---------------- energy and balance at every lead (recomputed from the fields)
    zz, uu, vv = T(np.nan_to_num(fc["z500"], nan=0.0)), T(np.nan_to_num(fc["u500"])), T(np.nan_to_num(fc["v500"]))
    if not pole_ok[-1]:      # Aurora: fill the missing pole row with the row above's zonal mean (outside 30-60 band)
        zz[:, -1] = zz[:, -2].mean(-1, keepdim=True); uu[:, -1] = 0; vv[:, -1] = 0
    out["ke500"] = (0.5 * gcore.area_mean(uu ** 2 + vv ** 2, pole_ok)).cpu().numpy()
    b = gcore.balance_residuals(zz, uu, vv)
    for k in ("geostrophy", "divergence"):
        out[f"balance/{k}"] = b[k].cpu().numpy()
    # thermal wind + hydrostatic at the snapshot leads (q700 and t850 come from the main fields, t700 from the snapshots)
    if snap:
        for h in era.snap_leads:
            i = list(leads).index(h)
            extra = {v: T(np.nan_to_num(snap[v][h])) for v in snap}
            extra["q700"] = T(np.nan_to_num(fc["q700"][i])) if "q700" in fc else torch.full_like(extra["t700"], float("nan"))
            extra["t850"] = T(np.nan_to_num(fc["t850"][i]))
            bb = gcore.balance_residuals(zz[i], uu[i], vv[i], extra, thermal_wind_temperature)
            out[f"balance_snap/{h}"] = np.array([float(bb[k]) for k in ("geostrophy", "divergence", "thermal_wind", "hydrostatic")])
    del zz, uu, vv
    return out


def era5_reference(era: ERA5Init, thermal_wind_temperature: str = "T") -> dict:
    """ERA5's own spectra, KE and balance residuals (the reference for SFI, SII, PCS and ASI)."""
    out = {"model": "era5", "init": era.init, "member": "m000", "family": "reference", "lead_hours": era.leads}
    for v in SPEC_VARS:
        out[f"spec/{v}/Ea"] = era.spec[v]["E"].astype(np.float32)
        out[f"spec/{v}/Ea_anom"] = era.spec[v]["E_anom"].astype(np.float32)
    out["ke500"] = (0.5 * gcore.area_mean(era.g["u500"] ** 2 + era.g["v500"] ** 2)).cpu().numpy()
    b = gcore.balance_residuals(era.g["z500"], era.g["u500"], era.g["v500"])
    out["balance/geostrophy"], out["balance/divergence"] = b["geostrophy"].cpu().numpy(), b["divergence"].cpu().numpy()
    for h in era.snap_leads:
        i = list(era.leads).index(h)
        extra = {v: torch.as_tensor(era.snap[v][h], device=era.g["z500"].device) for v in era.snap}
        extra["q700"] = era.g["q700"][i]; extra["t850"] = era.g["t850"][i]
        bb = gcore.balance_residuals(era.g["z500"][i], era.g["u500"][i], era.g["v500"][i], extra, thermal_wind_temperature)
        out[f"balance_snap/{h}"] = np.array([float(bb[k]) for k in ("geostrophy", "divergence", "thermal_wind", "hydrostatic")])
    # climatological-mean KE: the regression-optimal energy floor
    out["ke500_climmean"] = 0.5 * area_mean(era.clim["u500"].astype(np.float64) ** 2 + era.clim["v500"].astype(np.float64) ** 2)
    return out


def save_record(res: dict, path: Path) -> Path:
    meta = {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}
    arrays = {k: v for k, v in res.items() if isinstance(v, np.ndarray)}
    return save_npz(path, arrays, meta, meta_default=str)


def run(cfg: Config, inits, models=None, members: str = "all", device: str | None = None, store=None, overwrite=False) -> int:
    """Stream every (model, member) of each start date; returns the number of failures."""
    reg, lay, num = cfg.registry, cfg.layout, cfg.numerics
    models = models or reg.forecasts
    store = store or open_store(cfg.forecasts)
    sp = Spectral(device or num.device, num.sht_dtype)
    tw = num.thermal_wind_temperature
    runner = Runner(cfg, "stream")
    for init in inits:
        t0 = time.time(); era = ERA5Init(cfg, init, sp)
        p = save_record(era5_reference(era, tw), lay.era5_record(init)); runner.mirror(p)
        print(f"[{init}] ERA5 loaded and reference saved in {time.time() - t0:.0f}s", flush=True)
        for model, member in store.jobs(init, models):
            if members == "m000" and member != "m000":
                continue
            name, path = f"{model}_{init}_{member}", lay.stream_record(model, init, member)
            if runner.done(path, overwrite):
                continue
            t1 = time.time()
            try:
                ff = read_forecast(store.read(model, init, member)); t2 = time.time()
                n, N = check_prefix(ff.lead_hours, era.leads), len(era.leads)
                res = analyse_fields(ff, model, init, member, reg.family[model], era if n == N else _truncated(era, n), sp, tw)
                if n < N:                                              # a shorter forecast: NaN beyond its last lead
                    pad(res, n, N); res["lead_hours"] = np.array(era.leads)
                    for h in era.snap_leads:
                        res.setdefault(f"balance_snap/{h}", np.full(4, np.nan))
                    res["last_lead_h"] = int(ff.lead_hours[-1])
                del ff
                runner.mirror(save_record(res, path))
                print(f"[{init}] {name}: read {t2 - t1:.0f}s, analyse {time.time() - t2:.0f}s", flush=True)
            except Exception as e:                                     # noqa: BLE001 - logged, the run carries on
                runner.failed(name, e)
        del era
    return runner.summary()
