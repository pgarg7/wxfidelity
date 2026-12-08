"""Shared-error stage: per start date -> consensus_a/per_init/consensus_{init}.npz.

For each start date, the m000 forecast of every model, plus member m001 of each stochastic model (the within-model
reference: two draws of the same pipeline), are read together. Errors e_i = f_i - ERA5 at daily leads 1..15 d are
reduced to:
  * Gram matrices G_ij = <e_i e_j> (cell-area weighted, uncentred) and means m_i = <e_i>, per variable, lead and
    latitude band, from which ECR, the intraclass correlation and every pairwise error correlation of any subset of
    forecasts follow exactly (rows invalid in any forecast, Aurora's pole row, are dropped from the weights);
  * per-degree error cross-spectra X_ij(l) = sum_m Re(c_i c_j*) / 4 pi for z500 and u500 at days 1, 3, 5, 7, 10, 15.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import netCDF4 as nc
import numpy as np
import torch

from ..config import Config
from ..constants import NLAT, NLON
from ..io.results import save_npz
from ..io.storage import open_store
from ..sphere.grid import W_ROW, to_721
from ..sphere.sht import Spectral
from ._runner import Runner
from .events import _dataset
from .stream import REG_ROWS

VARS = ["z500", "t850", "t2m", "u500"]
SPECV = ["z500", "u500"]
DAYS = list(range(1, 16))
SPEC_DAYS = [1, 3, 5, 7, 10, 15]


def objects_for(store, init, forecasts, stochastic):
    have = set(store.jobs(init, forecasts))
    objs = [(m, "m000") for m in forecasts if (m, "m000") in have]
    objs += [(m, "m001") for m in stochastic if (m, "m001") in have]
    return objs


def read(source):
    """Days 1..15 of one forecast; days a shorter forecast does not reach are NaN and marked in ``_valid``."""
    with _dataset(source) as d:
        L = list(np.array(d["lead_hours"][:], dtype=int))
        valid = np.array([24 * k in L for k in DAYS])
        idx = [L.index(24 * k) for k in DAYS if 24 * k in L]
        lat = np.array(d["latitude"][:], float)
        out = {}
        for v in VARS:
            a = to_721(np.array(d[v][idx], dtype=np.float32), lat)
            if not valid.all():
                full = np.full((len(DAYS),) + a.shape[1:], np.nan, np.float32); full[valid] = a; a = full
            out[v] = a
        out["_valid"] = valid
        return out


def era(cfg: Config, init):
    with nc.Dataset(cfg.era5.verification.format(init=init)) as d:
        L = list(np.array(d["lead_hours"][:], dtype=int)); idx = [L.index(24 * k) for k in DAYS]
        return {v: np.array(d[v][idx], dtype=np.float32) for v in VARS}


def analyse(init, objs, fields, sp, dev, a):
    common = np.ones(NLAT)
    for f in fields:
        common *= np.isfinite(f["z500"][0]).all(-1)            # rows valid in every forecast (drops Aurora's pole row)
    out = {"init": init, "objects": [f"{m}/{k}" for m, k in objs], "days": np.array(DAYS)}
    W = torch.as_tensor(np.broadcast_to((W_ROW * common)[:, None], (NLAT, NLON)), dtype=torch.float64, device=dev)
    for v in VARS:
        av = torch.as_tensor(a[v], dtype=torch.float64, device=dev)
        E = torch.stack([torch.as_tensor(np.nan_to_num(f[v]), dtype=torch.float64, device=dev) - av for f in fields])   # (M, T, 721, 1440)
        for reg, rows in REG_ROWS.items():
            w = W * torch.as_tensor(rows[:, None], dtype=torch.float64, device=dev)
            w = w / w.sum()
            sw = w.sqrt().reshape(-1)
            G = torch.stack([(E[:, t].reshape(E.shape[0], -1) * sw) @ (E[:, t].reshape(E.shape[0], -1) * sw).T for t in range(len(DAYS))])
            mu = torch.stack([(E[:, t].reshape(E.shape[0], -1) * w.reshape(-1)).sum(-1) for t in range(len(DAYS))])
            out[f"gram/{v}/{reg}"] = G.cpu().numpy()             # (T, M, M)
            out[f"mean/{v}/{reg}"] = mu.cpu().numpy()            # (T, M)
        if v in SPECV:
            sel = [DAYS.index(d) for d in SPEC_DAYS]
            X = []
            for t in sel:
                e = E[:, t].float().cpu().numpy()
                e[:, common == 0, :] = 0.0
                c = sp.coeffs(e)                                   # (M, LMAX, LMAX) complex
                wm = torch.full((c.shape[-1],), 2.0, device=c.device); wm[0] = 1.0
                re, im = c.real * wm.sqrt(), c.imag * wm.sqrt()
                X.append((torch.einsum("ilm,jlm->ijl", re, re) + torch.einsum("ilm,jlm->ijl", im, im)).double().cpu().numpy() / (4 * np.pi))
            out[f"xspec/{v}"] = np.stack(X).astype(np.float32)   # (6, M, M, LMAX)
        del E
    # a shorter forecast has no error at the days it does not reach: NaN in every matrix entry involving it
    V = np.stack([f.get("_valid", np.ones(len(DAYS), bool)) for f in fields])    # (M, T)
    if not V.all():
        for k in [k for k in out if k.startswith(("gram/", "mean/", "xspec/"))]:
            a = out[k].astype(np.float64) if out[k].dtype != np.float64 else out[k]
            for i, t in zip(*np.nonzero(~V)):
                if k.startswith("xspec/"):
                    if DAYS[t] in SPEC_DAYS:
                        j = SPEC_DAYS.index(DAYS[t]); a[j, i, :] = np.nan; a[j, :, i] = np.nan
                elif k.startswith("gram/"):
                    a[t, i, :] = np.nan; a[t, :, i] = np.nan
                else:
                    a[t, i] = np.nan
            out[k] = a.astype(out[k].dtype)
    return out


def run(cfg: Config, inits, device: str | None = None, store=None, overwrite=False) -> int:
    store = store or open_store(cfg.forecasts)
    dev = device or cfg.numerics.device
    sp = Spectral(dev, cfg.numerics.sht_dtype)
    runner = Runner(cfg, "consensus")
    for init in inits:
        name = f"consensus_{init}"
        path = cfg.layout.consensus_inits / f"{name}.npz"
        if runner.done(path, overwrite):
            continue
        t0 = time.time()
        try:
            objs = objects_for(store, init, cfg.registry.forecasts, cfg.registry.distributional)
            fields = []
            with ThreadPoolExecutor(4) as pool:          # parallel remote reads; netCDF decoding stays sequential
                for src in pool.map(lambda o: store.read(o[0], init, o[1]), objs):
                    fields.append(read(src)); del src
            t1 = time.time()
            res = analyse(init, objs, fields, sp, dev, era(cfg, init))
            meta = {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}
            arr = {k: v for k, v in res.items() if isinstance(v, np.ndarray)}
            runner.mirror(save_npz(path, arr, meta))
            print(f"[{init}] consensus: {len(objs)} forecasts, read {t1 - t0:.0f}s, analyse {time.time() - t1:.0f}s", flush=True)
            del fields
        except Exception as e:                                     # noqa: BLE001 - logged, the run carries on
            runner.failed(name, e)
    return runner.summary()
