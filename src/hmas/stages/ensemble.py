"""Ensemble stage: all members of one (model, init) together -> ensemble_a/per_group/{model}_{init}.npz.

Prediction objects are kept separate: single member (streaming stage), ensemble mean and predictive distribution (here).
Per (model, init), daily leads 0..360 h, for M_sub in (2, 5, 10) nested members (the first M_sub members, fixed order):
  * ensemble-mean RMSE (global, nhx) and uncentred ACC (nhx) for z500, t850, t2m, u500
  * Bonavita & Geer FI/IE/NE (nhx) of the ensemble mean for z500, t850
  * fair CRPS (area mean, global and nhx); spread (sqrt of the mean member variance)
  * rank histogram of the verifying value among the members (t850, t2m) on every 4th grid point
Per degree (SH, l = 0..359, climatological anomalies), for u500 and z500, full member set:
  * mean member energy and member-truth cross, ensemble-mean energy and cross
  * mean cross-member covariance cov_ij = (|sum c|^2 - sum |c|^2)/(M(M-1)) (an ERA5-independent predictable energy)
  * mean pairwise member distance E|f_i - f_j|^2 and mean member-truth distance E|f_i - a|^2
"""
from __future__ import annotations

import datetime as dt
import time
from concurrent.futures import ThreadPoolExecutor

import netCDF4 as nc
import numpy as np
import torch

from ..backends import torch_ops as gcore
from ..config import Config
from ..io.results import save_npz
from ..io.storage import open_store
from ..sphere.grid import to_721
from ..sphere.sht import Spectral
from ._leads import pad
from ._runner import Runner
from .events import _dataset
from .stream import REG_ROWS

VARS = ["z500", "t850", "t2m", "u500"]
SPECV = ["u500", "z500"]
DAILY = list(range(0, 361, 24))
SUBS = (2, 5, 10)
REG = {"global": REG_ROWS["global"], "nhx": REG_ROWS["nhx"]}


def read_member(source):
    """The daily fields of one member; a shorter forecast gives its first daily leads only."""
    with _dataset(source) as d:
        leads = list(np.array(d["lead_hours"][:], dtype=int))
        days = [h for h in DAILY if h in leads]
        if days != DAILY[:len(days)]:
            raise ValueError(f"daily leads {days[:3]}..{days[-1]} are not the first of 0..360 h")
        idx = [leads.index(h) for h in days]
        lat = np.array(d["latitude"][:], float)
        return {v: to_721(np.array(d[v][idx], dtype=np.float32), lat) for v in VARS}


def era_daily(cfg: Config, init):
    with nc.Dataset(cfg.era5.verification.format(init=init)) as d:
        leads = list(np.array(d["lead_hours"][:], dtype=int)); idx = [leads.index(h) for h in DAILY]
        return {v: np.array(d[v][idx], dtype=np.float32) for v in VARS}


def clim_daily(cfg: Config, init):
    t0 = dt.datetime.strptime(init, "%Y%m%dT%H%M%SZ")
    out = {}
    for v in VARS:
        with nc.Dataset(cfg.era5.climatology.format(var=v)) as d:
            hrs = list(np.array(d["hour"][:]))
            out[v] = np.stack([np.array(d[v][hrs.index((t0 + dt.timedelta(hours=h)).hour), (t0 + dt.timedelta(hours=h)).timetuple().tm_yday - 1], dtype=np.float32) for h in DAILY])
    return out


def crps_fair_t(members: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    """Fair CRPS per grid point on GPU; members (M, ...)."""
    M = members.shape[0]
    t1 = (members - obs[None]).abs().mean(0)
    xs, _ = torch.sort(members, dim=0)
    i = torch.arange(1, M + 1, dtype=members.dtype, device=members.device).view((M,) + (1,) * obs.dim())
    t2 = 2 * ((2 * i - M - 1) * xs).sum(0) / (M * (M - 1))
    return t1 - 0.5 * t2


def analyse_group(model, init, members, sp, dev, era, clim):
    pole = np.isfinite(members[0]["z500"][0]).all(-1).astype(float)
    T = lambda x: torch.as_tensor(np.nan_to_num(x), dtype=torch.float64, device=dev)
    nl = members[0]["z500"].shape[0]                    # daily leads all members reach (all 16 for 15-day forecasts)
    out = {"model": model, "init": init, "n_members": len(members), "lead_hours": np.array(DAILY[:nl])}
    for v in VARS:
        a = T(era[v]); c = T(clim[v])
        stack = torch.stack([T(m[v]) for m in members])                         # (M, nlead, 721, 1440)
        for Msub in SUBS:
            if Msub > len(members):
                continue
            s = stack[:Msub]; em = s.mean(0)
            for r, rows in REG.items():
                rr = rows * pole
                out[f"ensmean_rmse/{v}/{r}/M{Msub}"] = gcore.rmse(em, a, rr).cpu().numpy()
                out[f"crps/{v}/{r}/M{Msub}"] = gcore.area_mean(crps_fair_t(s, a), rr).cpu().numpy()
                out[f"spread/{v}/{r}/M{Msub}"] = gcore.area_mean(s.var(0, unbiased=True), rr).sqrt().cpu().numpy()
            out[f"ensmean_acc/{v}/nhx/M{Msub}"] = gcore.acc(em, a, c, REG["nhx"] * pole).cpu().numpy()
            if v in ("z500", "t850"):
                for k, x in gcore.bonavita_geer(em, a, c, REG["nhx"] * pole).items():
                    out[f"ensmean_bg/{v}/nhx/{k}/M{Msub}"] = x.cpu().numpy()
        if v in ("t850", "t2m"):
            sub = stack[:, :, ::4, ::4]; obs = a[:, ::4, ::4]
            rank = (sub < obs[None]).sum(0)                                     # 0..M
            out[f"rank_hist/{v}"] = np.stack([torch.bincount(rank[j].flatten(), minlength=len(members) + 1).cpu().numpy() for j in range(nl)])
        del stack
    for v in SPECV:
        ca = sp.coeffs(era[v] - clim[v])
        cm = [sp.coeffs(m[v] - clim[v]) for m in members]
        csum = sum(cm); M = len(cm)
        Esum = sum(sp.energy(c) for c in cm)
        out[f"spec_ens/{v}/E_member"] = (Esum / M).astype(np.float32)
        out[f"spec_ens/{v}/C_member"] = (sum(sp.cross(c, ca) for c in cm) / M).astype(np.float32)
        out[f"spec_ens/{v}/E_mean"] = sp.energy(csum / M).astype(np.float32)
        out[f"spec_ens/{v}/C_mean"] = sp.cross(csum / M, ca).astype(np.float32)
        out[f"spec_ens/{v}/cov_between"] = ((sp.energy(csum) - Esum) / (M * (M - 1))).astype(np.float32)
        out[f"spec_ens/{v}/E_a"] = sp.energy(ca).astype(np.float32)
        out[f"spec_ens/{v}/dist_member_truth"] = (sum(sp.energy(c - ca) for c in cm) / M).astype(np.float32)
        out[f"spec_ens/{v}/dist_pairs"] = (2 * (Esum / M - (sp.energy(csum) - Esum) / (M * (M - 1)))).astype(np.float32)
        del cm, csum
    return out


def run(cfg: Config, inits, models=None, device: str | None = None, store=None, overwrite=False) -> int:
    models = models or cfg.registry.distributional
    store = store or open_store(cfg.forecasts)
    dev = device or cfg.numerics.device
    sp = Spectral(dev, cfg.numerics.sht_dtype)
    runner = Runner(cfg, "ensemble")
    for init in inits:
        era = clim = None
        for model in models:
            mems = store.members(model, init)
            name = f"{model}_{init}"
            path = cfg.layout.ensemble_groups / f"{name}.npz"
            if len(mems) < 2 or runner.done(path, overwrite):
                continue
            t0 = time.time()
            try:
                if era is None:
                    era, clim = era_daily(cfg, init), clim_daily(cfg, init)
                # remote reads in parallel threads; netCDF/HDF5 decoding is not thread-safe, so decode sequentially
                members = []
                with ThreadPoolExecutor(4) as pool:
                    for src in pool.map(lambda m: store.read(model, init, m), mems):
                        members.append(read_member(src)); del src
                t1 = time.time()
                n = min(m["z500"].shape[0] for m in members); N = len(DAILY)
                if n < N:                                      # shorter forecasts: their common daily leads
                    members = [{v: a[:n] for v, a in m.items()} for m in members]
                res = analyse_group(model, init, members, sp, dev, era if n == N else {v: a[:n] for v, a in era.items()},
                                    clim if n == N else {v: a[:n] for v, a in clim.items()})
                if n < N:
                    pad(res, n, N); res["lead_hours"] = np.array(DAILY)
                meta = {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}
                arr = {k: v for k, v in res.items() if isinstance(v, np.ndarray)}
                runner.mirror(save_npz(path, arr, meta))
                print(f"[{init}] ensemble {name}: {len(mems)} members, read {t1 - t0:.0f}s, analyse {time.time() - t1:.0f}s", flush=True)
                del members
            except Exception as e:                                     # noqa: BLE001 - logged, the run carries on
                runner.failed(name, e)
    return runner.summary()
