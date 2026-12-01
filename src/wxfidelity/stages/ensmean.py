"""Ensemble means as forecasts: the mean of the first M members of a stochastic model, scored as a forecast of its own.

A forecast named ``<model>mean<M>`` in the registry (for example ``fcn3mean10``, added with ``[[registry.add]]`` and
``objective = "point"``) is the mean of the members m000 .. m<M-1> of the distributional model ``<model>``. This stage
reads those members once per start date, forms the means and runs the analyses of the streaming, extremes and
tail-calibration stages on them. It writes the records those stages write (run_a, events_a, events_b) under the mean's
own name, so every table, HMAS and the report card treat the mean as one more forecast. No forecast file of the mean
is written.

Why: the mean of M members of a calibrated sampler estimates the conditional mean, the optimum of a point-estimate
objective (Theorem 1). Its anomaly energy is that of the predictable part plus 1/M of the rest, R_M = P + (1 - P)/M,
so as M grows the network that draws realistic members gives a forecast with the activity, balance and energy of a
point-estimate model trained to the lead. Architecture and weights are held fixed; only what is estimated changes
(``wxfidelity.aggregate.ensmean`` puts the member, its means and the predictions side by side).

Start dates on which the model has fewer than M members get no mean of that size.
"""
from __future__ import annotations

import datetime as dt
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from ..config import Config
from ..io.results import save_npz
from ..io.storage import ForecastFields, open_store
from ..sphere.grid import to_721
from ..sphere.sht import Spectral
from . import beta, events
from ._runner import Runner
from .stream import ERA5Init, analyse_fields, era5_reference, read_forecast, save_record

MEMBER = "m000"                      # the mean is stored as the single member of its own forecast


def mean_models(registry, models=None) -> dict[str, tuple[str, int]]:
    """{name: (base model, M)} for the forecasts of the registry (or of ``models``) that are ensemble means
    (``Registry.ensemble_mean``)."""
    return {n: p for n in (models or registry.forecasts) if n in registry and (p := registry.ensemble_mean(n))}


def member_means(members, sizes):
    """Yield (M, the mean of the first M members as ForecastFields) for each M in ``sizes``; ``members`` is an iterable
    of ForecastFields in member order and is read only as far as the largest M."""
    sizes = sorted(set(int(s) for s in sizes)); first = acc = snap = None
    for k, ff in enumerate(members, 1):
        if first is None:
            first = ff
            acc = {v: np.asarray(x, np.float64).copy() for v, x in ff.fields.items()}
            snap = {v: {h: np.asarray(x, np.float64).copy() for h, x in d.items()} for v, d in ff.snapshots.items()}
        else:
            if list(ff.lead_hours) != list(first.lead_hours) or len(ff.lat) != len(first.lat):
                raise ValueError(f"member {k} has other leads or another grid than member 1")
            if set(ff.fields) != set(acc) or set(ff.snapshots) != set(snap):
                raise ValueError(f"member {k} has other variables than member 1")
            for v in acc:
                acc[v] += ff.fields[v]
            for v, d in snap.items():
                for h in d:
                    d[h] += ff.snapshots[v][h]
        if k in sizes:
            yield k, ForecastFields(first.lead_hours, first.lat, first.lon, {v: (x / k).astype(np.float32) for v, x in acc.items()},
                                    {v: {h: x / k for h, x in d.items()} for v, d in snap.items()}, f"ensemble_mean_of_{k}", -1)
        if k >= sizes[-1]:
            return
    raise ValueError(f"{sizes[-1]} members needed, {0 if first is None else k} given")


def outputs(cfg: Config, name: str, init: str) -> list:
    """The three records of one mean on one start date."""
    lay = cfg.layout; stem = f"{name}_{init}_{MEMBER}"
    return [lay.stream_record(name, init, MEMBER), lay.events_a_files / f"{stem}.npz", lay.events_b_files / f"{stem}.npz"]


def analyse_mean(ff: ForecastFields, name: str, init: str, cfg: Config, era: ERA5Init, ef: dict, sp: Spectral, ctx, runner=None) -> None:
    """The streaming, extremes and tail-calibration records of one mean forecast, as those stages write them."""
    family = cfg.registry.family[name]; lay = cfg.layout; stem = f"{name}_{init}_{MEMBER}"
    mirror = runner.mirror if runner else (lambda p: None)
    res = analyse_fields(ff, name, init, MEMBER, family, era, sp, cfg.numerics.thermal_wind_temperature)
    mirror(save_record(res, lay.stream_record(name, init, MEMBER)))
    init_dt = dt.datetime.strptime(init, "%Y%m%dT%H%M%SZ")
    n = int((np.asarray(ff.lead_hours) <= 240).sum()); leads = np.asarray(ff.lead_hours, dtype=int)[:n]
    fc = {v: to_721(np.asarray(ff.fields[v][:n], np.float64), ff.lat) for v in ("t2m", "msl", "u10m", "v10m")}
    ev = {"model": name, "init": init, "member": MEMBER, "family": family}
    ev.update(events.temperature_extremes(fc["t2m"], ef["t2m"][:n], init_dt, leads, ctx))
    ev.update(events.wind_extremes(fc["u10m"], fc["v10m"], ef["u10m"][:n], ef["v10m"][:n], leads, ctx))
    tcs = events.tc_diagnostics(fc, {k: ef[k][:n] for k in ("msl", "u10m", "v10m")}, init_dt, leads, ctx.tracks)
    events.save(cfg, ev, tcs, stem, runner)
    b = beta.beta_stats(fc["t2m"], ef["t2m"][:n], fc["u10m"], fc["v10m"], ef["u10m"][:n], ef["v10m"][:n], init_dt, leads, ctx)
    mirror(save_npz(lay.events_b_files / f"{stem}.npz", b, {"model": name, "init": init, "member": MEMBER}))


def _read(job):
    store, model, init, member = job
    return read_forecast(store.read(model, init, member))


def run(cfg: Config, inits, models=None, device: str | None = None, store=None, overwrite=False, workers: int = 8) -> int:
    """Every ensemble mean of the registry (or of ``models``) on each start date; returns the number of failures.
    ``workers`` processes read the members in parallel (1: in this process)."""
    reg, lay, num = cfg.registry, cfg.layout, cfg.numerics
    means = mean_models(reg, models)
    if not means:
        print("ensemble-mean: no forecast named <distributional model>mean<M> in the registry "
              "(add one with [[registry.add]], for example name = \"fcn3mean10\", objective = \"point\")")
        return 0
    store = store or open_store(cfg.forecasts)
    by_base: dict[str, dict[int, str]] = {}
    for name, (base, size) in means.items():
        by_base.setdefault(base, {})[size] = name
    sp = Spectral(device or num.device, num.sht_dtype)
    ctx = events.Context(cfg); runner = Runner(cfg, "ensmean")
    pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn")) if workers > 1 else None
    try:
        for init in inits:
            todo = {}
            for base, sizes in by_base.items():
                have = set(store.members(base, init))
                for size, name in sizes.items():
                    if all(f"m{k:03d}" in have for k in range(size)) and not all(runner.done(p, overwrite) for p in outputs(cfg, name, init)):
                        todo.setdefault(base, {})[size] = name
            if not todo:
                continue
            t0 = time.time(); era = ERA5Init(cfg, init, sp); ef = events.era_fields(cfg, init)
            if not lay.era5_record(init).exists():
                runner.mirror(save_record(era5_reference(era, num.thermal_wind_temperature), lay.era5_record(init)))
            print(f"[{init}] ERA5 loaded in {time.time() - t0:.0f}s", flush=True)
            for base, sizes in todo.items():
                jobs = [(store, base, init, f"m{k:03d}") for k in range(max(sizes))]
                t1 = time.time()
                try:
                    members = pool.map(_read, jobs) if pool else map(_read, jobs)
                    for size, ff in member_means(members, sizes):
                        t2 = time.time()
                        analyse_mean(ff, sizes[size], init, cfg, era, ef, sp, ctx, runner)
                        print(f"[{init}] {sizes[size]}: mean of {size} members of {base} ready after {t2 - t1:.0f}s, analysed in {time.time() - t2:.0f}s", flush=True)
                        del ff
                except Exception as e:                                 # noqa: BLE001 - logged, the run carries on
                    runner.failed(f"{base}mean_{init}", e)
            del era, ef
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    return runner.summary()
