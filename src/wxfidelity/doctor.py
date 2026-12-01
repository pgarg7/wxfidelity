"""What is installed, what exists, what is missing, and the next command: ``wxfidelity doctor [--json]``.

Written for people and for coding agents: every missing piece comes with the exact command that makes it and an
estimate of its download, disk use and time (``COSTS``; sizes measured on the public sources). ``--json`` prints one
dict: environment, settings, inputs, forecasts, outputs, next_steps (each step: command, why, download_gb, disk_gb,
minutes, needs_confirmation). Only the netCDF4 library is needed beyond the core (to look into climatology files).
"""
from __future__ import annotations

import datetime as dt
import importlib
import json
import platform
from pathlib import Path

from .config import Config

# measured sizes (2026-11): ARCO-ERA5 raw daily files are 49.8 MB each; an ARCO Zarr 2 m temperature hour 2.3 MB;
# a WB2 climatology chunk (3 hours x 3 days of one level) ~19 MB; IBTrACS since-1980 CSV 145 MB
COSTS = {
    "era5_download_gb_per_init": 174 * 0.0498,       # 96 verification + 48 cyclone-surface + 30 balance daily files
    "era5_disk_gb_per_init": 1.5,
    "clim_chunk_gb": 0.019,
    "moments_download_gb_per_day": 34 * 0.0023,      # 1990-2023, one hour
    "moments_disk_gb_per_day": 0.02, "reference_disk_gb_per_day": 0.02,
    "static_download_gb": 0.012, "ibtracs_download_gb": 0.145,
    "stage_minutes_per_file_gpu": 1.5, "stage_minutes_per_file_cpu": 15.0,
    "forecast_disk_gb_per_file": 1.2,
}
CONFIRM_GB = 5.0                     # downloads above this need the user's go-ahead (AGENTS.md)
MB_PER_S = 50.0                      # assumed download speed for the time estimates
REF_LEADS = range(24, 241, 24)       # leads at which the extremes stages read the T2M reference
EXTRAS = {"stages": ["torch", "torch_harmonics", "netCDF4"], "figures": ["matplotlib", "PIL"],
          "prepare": ["requests", "numcodecs", "zarr", "scipy", "netCDF4"], "convert": ["xarray", "zarr"],
          "grib": ["cfgrib", "eccodes"], "remote": ["fsspec", "s3fs"]}


def _version(mod: str):
    try:
        m = importlib.import_module(mod)
        return getattr(m, "__version__", "installed")
    except Exception:                                  # noqa: BLE001
        return None


def environment() -> dict:
    mods = sorted({m for ms in EXTRAS.values() for m in ms} | {"numpy"})
    have = {m: _version(m) for m in mods}
    env = {"python": platform.python_version(), "packages": have,
           "extras": {e: all(have.get(m) for m in ms) for e, ms in EXTRAS.items()}, "gpu": None}
    if have.get("torch"):
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            env["gpu"] = {"name": p.name, "memory_gb": round(p.total_memory / 1e9, 1), "count": torch.cuda.device_count()}
    return env


def _parse(init: str) -> dt.datetime:
    return dt.datetime.strptime(init, "%Y%m%dT%H%M%SZ")


def _window(day: int, half: int = 7):
    return [((day + k - 1) % 366) + 1 for k in range(-half, half + 1)]


def _ranges(days) -> str:
    """[1, 2, 3, 7, 8] -> '1-3,7-8' (the --days syntax of wxfidelity prepare reference)."""
    days = sorted(set(days)); out = []
    for d in days:
        if out and d == out[-1][1] + 1:
            out[-1][1] = d
        else:
            out.append([d, d])
    return ",".join(f"{a}-{b}" if a != b else str(a) for a, b in out)


def inputs(cfg: Config, inits) -> dict:
    """Which per-start-date ERA5 files, climatology maps, reference files and static inputs exist for these inits."""
    from .constants import CLIM_VARS
    from .prepare.era5 import KINDS, needed_days
    from .validate import _era5_leads
    era5 = {k: [i for i in inits if not Path(getattr(cfg.era5, k).format(init=i)).exists()] for k in KINDS}
    need = {}
    for i in inits:                                    # the leads of the ERA5 files if they exist (else 0..360 every 6 h)
        for h, ds in needed_days([i], _era5_leads(cfg, i)).items():
            need.setdefault(h, set()).update(ds)
    clim_missing, clim_chunks = {}, set()
    for v in CLIM_VARS:
        p = Path(cfg.era5.climatology.format(var=v))
        miss = [(h, d) for h, ds in need.items() for d in ds]
        if p.exists():
            try:
                import netCDF4 as nc
                with nc.Dataset(p) as f:
                    hrs = [int(x) for x in f["hour"][:]]; var = f[v]
                    miss = [(h, d) for h, d in miss if not (h in hrs and _finite(var[hrs.index(h), d - 1, 360, 720]))]
            except Exception:                          # noqa: BLE001
                pass
        if miss:
            clim_missing[v] = len(miss)
            clim_chunks |= {(v, h // 6 // 3, (d - 1) // 3) for h, d in miss}
    ref = Path(cfg.paths.reference)
    ref_need = sorted({((_parse(i) + dt.timedelta(hours=h)).timetuple().tm_yday, (_parse(i) + dt.timedelta(hours=h)).hour)
                       for i in inits for h in REF_LEADS})
    ref_missing = [(d, h) for d, h in ref_need if not (ref / "t2m_reference" / f"d{d:03d}_h{h:02d}.npz").exists()]
    mom_need = sorted({(w, h) for d, h in ref_missing for w in _window(d)})
    mom_missing = [(d, h) for d, h in mom_need if not (ref / "t2m_moments" / f"d{d:03d}_h{h:02d}.npz").exists()]
    return {"era5_missing": era5, "climatology_missing_maps": clim_missing, "climatology_missing_chunks": len(clim_chunks),
            "t2m_reference_missing": ref_missing, "t2m_moments_missing": mom_missing,
            "static": (ref / "era5_static.nc").exists(), "ibtracs": (ref / "ibtracs.csv").exists()}


def _finite(x) -> bool:
    import numpy as np
    return bool(np.isfinite(np.ma.filled(x, np.nan)))


def forecasts(cfg: Config, inits) -> dict:
    from .io.storage import open_store
    store = open_store(cfg.forecasts)
    out = {}
    for m in cfg.registry.forecasts:
        try:
            mem = {i: store.members(m, i) for i in inits}
        except Exception as e:                         # noqa: BLE001
            out[m] = {"error": str(e)}; continue
        out[m] = {"start_dates_with_files": sum(bool(v) for v in mem.values()), "members": max((len(v) for v in mem.values()), default=0),
                  "added": m in cfg.added}
    return out


def outputs(cfg: Config, inits) -> dict:
    lay = cfg.layout
    count = lambda d, m: sum(1 for i in inits for _ in Path(d).glob(f"{m}_{i}_*.npz")) if Path(d).exists() else 0
    out = {"era5_reference_records": sum((lay.era5_record(i)).exists() for i in inits), "models": {}}
    for m in cfg.registry.forecasts:
        out["models"][m] = {"stream": count(lay.run_a_files, m), "events": count(lay.events_a_files, m),
                            "beta": count(lay.events_b_files, m), "ensemble": sum((lay.ensemble_groups / f"{m}_{i}.npz").exists() for i in inits),
                            "tracks": sum(1 for i in inits for _ in Path(lay.genesis_tracks).glob(f"{m}_{i}_*.json")) if lay.genesis_tracks.exists() else 0,
                            "report": (lay.results / "reports" / m / "report.md").exists()}
    out["tables"] = {f: (lay.aggregate_a / f).exists() for f in ("model_tables.json", "hmas_tables.json", "activity_rank.json")}
    known = set(cfg.registry.forecasts) | {"era5"}
    found = {p.name.split("_")[0] for p in Path(lay.run_a_files).glob("*.npz")} if Path(lay.run_a_files).exists() else set()
    out["ignored_models"] = sorted(found - known)                 # records in the results folder that are not in the registry
    out["shared_error_records"] = sum((lay.consensus_inits / f"consensus_{i}.npz").exists() for i in inits)
    return out


def stage_minutes_per_file(cfg: Config, env: dict, inits) -> float:
    """Stage time per forecast file, scaled by its number of leads (the estimate is for 61 leads, 0..360 h every 6 h)."""
    from .validate import _era5_leads
    n = len(_era5_leads(cfg, inits[0])) if inits else 61
    return COSTS["stage_minutes_per_file_gpu" if env.get("gpu") else "stage_minutes_per_file_cpu"] * n / 61


BLOCKING = ("wxfidelity prepare", "pip install", "download", "wxfidelity convert", "wxfidelity init",
            "wxfidelity validate")


def bare(command: str) -> str:
    """A next-step command without its --config FILE part."""
    import re
    return re.sub(r"^wxfidelity --config \S+ ", "wxfidelity ", command)


def blocking(steps) -> list:
    """The steps that must happen before the stages can run (inputs, files, settings); the rest are runs."""
    return [s for s in steps if bare(s["command"]).startswith(BLOCKING)]


def _step(command, why, download_gb=0.0, disk_gb=0.0, minutes=None):
    if minutes is None and download_gb:
        minutes = max(1, round(download_gb * 1000 / MB_PER_S / 60))
    return {"command": command, "why": why, "download_gb": round(download_gb, 2), "disk_gb": round(disk_gb, 2),
            "minutes": minutes, "needs_confirmation": download_gb > CONFIRM_GB or (minutes or 0) > 120}


def next_steps(cfg: Config, env: dict, inp: dict, fc: dict, outp: dict, inits) -> list:
    s = []
    if not env["extras"]["stages"]:
        s.append(_step('pip install -e ".[stages,figures,prepare]"', "the per-forecast stages need torch, torch-harmonics and netCDF4", 3.0))
    if not env["extras"]["prepare"] and (any(inp["era5_missing"].values()) or inp["climatology_missing_maps"] or inp["t2m_reference_missing"]):
        s.append(_step('pip install -e ".[prepare]"', "building inputs from public data needs requests, numcodecs, zarr, scipy"))
    if len(cfg.sources) < 2:
        s.append(_step("wxfidelity init --model NAME --objective point|distributional|nwp --forecasts DIR --results DIR --data DIR",
                       "no wxfidelity.toml found: write the settings (or pass --config)"))
    per_file = stage_minutes_per_file(cfg, env, inits)
    absent = [m for m, f in fc.items() if "error" not in f and f["start_dates_with_files"] == 0 and outp["models"][m]["stream"] == 0]
    cohort = [m for m in absent if m not in cfg.added]
    if cohort:
        s.append(_step("download the cohort's reduced diagnostics into [paths] results (for the paper's cohort: its Zenodo "
                       "record; AGENTS.md, Recipe A step 2)",
                       f"{len(cohort)} cohort forecast(s) have neither forecast files nor diagnostics: {', '.join(cohort)}"))
    for m in absent:
        if m in cfg.added and cfg.registry.ensemble_mean(m):              # a mean of members: no forecast files of its own
            base, size = cfg.registry.ensemble_mean(m)
            s.append(_step(f"wxfidelity ensemble-mean --models {m}", f"{m} is the mean of {size} members of {base}: read the members and "
                           "score the mean as a forecast"))
            s.append(_step("wxfidelity tables", "every table with the mean included", minutes=10))
        elif m in cfg.added:
            if not env["extras"]["convert"]:
                s.append(_step('pip install -e ".[convert]"', "wxfidelity convert needs xarray and zarr (cfgrib and eccodes for GRIB)", 0.2))
            from .convert import gb_per_file
            from .validate import _era5_leads
            n_leads = len(_era5_leads(cfg, inits[0])) if inits else 61
            s.append(_step(f"wxfidelity convert SOURCE --model {m}", f"no forecast files for {m}: convert the model's output (zarr, netCDF or GRIB)",
                           disk_gb=len(inits) * gb_per_file(n_leads)))
            s.append(_step(f"wxfidelity validate {m}", "check the converted files before running the stages"))
    if any(inp["era5_missing"].values()):
        miss = sorted({i for v in inp["era5_missing"].values() for i in v})
        s.append(_step(f"wxfidelity prepare era5 --inits {' '.join(miss)}", f"ERA5 verification/cyclone/balance files missing for {len(miss)} start date(s)",
                       len(miss) * COSTS["era5_download_gb_per_init"], len(miss) * COSTS["era5_disk_gb_per_init"]))
    if not inp["static"]:
        s.append(_step("wxfidelity prepare static", "land-sea mask (era5_static.nc)",
                       COSTS["static_download_gb"], 0.06))
    if inp["climatology_missing_maps"]:
        n = inp["climatology_missing_chunks"]
        s.append(_step(f"wxfidelity prepare climatology --inits {' '.join(inits)}", "WeatherBench 2 climatology maps for the start dates' days of year",
                       n * COSTS["clim_chunk_gb"], n * COSTS["clim_chunk_gb"] / 3))
    if inp["t2m_moments_missing"]:
        days = [d for d, _ in inp["t2m_moments_missing"]]; hours = sorted({h for _, h in inp["t2m_moments_missing"]})
        s.append(_step(f"wxfidelity prepare reference moments --days {_ranges(days)} "
                       f"--hours {','.join(map(str, hours))}",
                       "per-day statistics of ERA5 2 m temperature 1990-2023 (input of the T2M reference)",
                       len(days) * COSTS["moments_download_gb_per_day"], len(days) * COSTS["moments_disk_gb_per_day"]))
    if inp["t2m_reference_missing"]:
        days = [d for d, _ in inp["t2m_reference_missing"]]; hours = sorted({h for _, h in inp["t2m_reference_missing"]})
        s.append(_step(f"wxfidelity prepare reference reference --days {_ranges(days)} "
                       f"--hours {','.join(map(str, hours))}",
                       "trend-aware T2M reference for the extremes (EES)", 0, len(days) * COSTS["reference_disk_gb_per_day"], 1))
    if not inp["ibtracs"]:
        s.append(_step("wxfidelity prepare ibtracs", "IBTrACS best tracks (cyclone genesis)", COSTS["ibtracs_download_gb"], 0.15))
    pending = [m for m, f in fc.items() if "error" not in f and f["start_dates_with_files"] and outp["models"][m]["stream"] < f["start_dates_with_files"]]
    added = [m for m in pending if m in cfg.added]
    if added:
        for m in added:
            n = fc[m]["start_dates_with_files"] * max(1, fc[m]["members"])
            s.append(_step(f"wxfidelity evaluate {m} --dry-run", f"preview the stages for {m} ({n} files)"))
            s.append(_step(f"wxfidelity evaluate {m}", f"stages, tables and report card for {m}", minutes=round(n * per_file * 1.3)))
    elif pending:
        n = sum(fc[m]["start_dates_with_files"] * max(1, fc[m]["members"]) for m in pending)
        s.append(_step("wxfidelity run", f"stages and tables for {len(pending)} forecast(s) ({n} files)", minutes=round(n * per_file * 1.3)))
    if not s and not outp["tables"]["hmas_tables.json"]:
        s.append(_step("wxfidelity tables", "every table from the per-file records", minutes=10))
    for m in cfg.added:
        if outp["models"].get(m, {}).get("stream") and not outp["models"][m]["report"] and outp["tables"]["hmas_tables.json"]:
            s.append(_step(f"wxfidelity report {m}", f"report card of {m}"))
    return s


def doctor(cfg: Config, inits=None) -> dict:
    inits = list(inits or cfg.registry.inits)
    env = environment()
    try:
        inp = inputs(cfg, inits)
    except ImportError as e:                           # netCDF4 missing: inputs cannot be inspected
        inp = {"error": f"{e}; install the [stages] extra"}
    fc = forecasts(cfg, inits); outp = outputs(cfg, inits)
    steps = next_steps(cfg, env, inp, fc, outp, inits) if "error" not in inp else [
        _step('pip install -e ".[stages,figures,prepare]"', "netCDF4 is needed to look into the inputs", 3.0)]
    if len(cfg.sources) > 1 and cfg.sources[1] != "overrides":     # name the settings file in every command
        for st in steps:
            if st["command"].startswith("wxfidelity ") and not st["command"].startswith("wxfidelity init"):
                st["command"] = f"wxfidelity --config {cfg.sources[1]} " + st["command"].removeprefix("wxfidelity ")
    return {"environment": env,
            "settings": {"files": list(cfg.sources[1:]), "results": str(cfg.paths.results), "reference": str(cfg.paths.reference),
                         "era5": str(cfg.paths.era5), "forecasts": cfg.forecasts.url, "device": cfg.numerics.device,
                         "paper_numerics": cfg.numerics.is_paper_default, "start_dates": len(inits),
                         "registry_forecasts": cfg.registry.forecasts, "added": list(cfg.added)},
            "inputs": inp, "forecasts": fc, "outputs": outp, "next_steps": steps,
            "ready": not blocking(steps),             # every input, file and setting exists: the stages can run
            "complete": not steps}                    # nothing left to do


def print_doctor(r: dict):
    e, s = r["environment"], r["settings"]
    ok = lambda b: "ok " if b else "-- "
    print(f"Python {e['python']}; extras: " + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in e["extras"].items())
          + f"; GPU: {e['gpu']['name'] + ' ' + str(e['gpu']['memory_gb']) + ' GB' if e['gpu'] else 'none (CPU is ~10x slower)'}")
    print(f"settings: {', '.join(s['files']) or 'none found (defaults only)'}; {len(s['registry_forecasts'])} forecasts, {s['start_dates']} start dates"
          + (f"; your models: {', '.join(s['added'])}" if s["added"] else ""))
    i = r["inputs"]
    if "error" not in i:
        n = s["start_dates"]
        print("inputs:")
        for k, v in i["era5_missing"].items():
            print(f"  {ok(not v)} ERA5 {k:13s} {n - len(v)} of {n} start dates")
        print(f"  {ok(not i['climatology_missing_maps'])} climatology       " + ("complete" if not i["climatology_missing_maps"] else
              f"{sum(i['climatology_missing_maps'].values())} maps missing"))
        print(f"  {ok(not i['t2m_reference_missing'])} T2M reference     " + ("complete" if not i["t2m_reference_missing"] else
              f"{len(i['t2m_reference_missing'])} day(s) missing"))
        print(f"  {ok(i['static'])} land-sea mask     {ok(i['ibtracs'])} IBTrACS")
    print("forecasts (files: start dates with forecast files; records: member files with stage records):")
    for m, f in r["forecasts"].items():
        o = r["outputs"]["models"][m]
        if "error" in f:
            print(f"  {m:12s} cannot list: {f['error']}"); continue
        print(f"  {m:12s} files {f['start_dates_with_files']:3d}  members {f['members']:2d}  records {o['stream']:3d}"
              + ("  report" if o["report"] else "") + ("  (yours)" if f["added"] else ""))
    if r["outputs"].get("ignored_models"):
        print(f"  ignored: records of {', '.join(r['outputs']['ignored_models'])} in the results folder (not in the registry)")
    if r["next_steps"]:
        print("next steps:")
        for k, st in enumerate(r["next_steps"], 1):
            cost = ", ".join(x for x in (f"download ~{st['download_gb']:g} GB" if st["download_gb"] else "",
                                          f"disk ~{st['disk_gb']:g} GB" if st["disk_gb"] else "",
                                          f"~{st['minutes']} min" if st["minutes"] else "") if x)
            print(f"  {k}. {st['command']}\n     {st['why']}" + (f" ({cost}{', at ~50 MB/s' if st['download_gb'] else ''})" if cost else "")
                  + ("  [ask the user first]" if st["needs_confirmation"] else ""))
    if not r["next_steps"]:
        print("complete: every input and output exists")
    elif r["ready"]:
        print("ready: every input exists; the steps above are runs")
    else:
        print("not ready: make the missing pieces above first")


def as_json(r: dict) -> str:
    return json.dumps(r, indent=1, default=str)
