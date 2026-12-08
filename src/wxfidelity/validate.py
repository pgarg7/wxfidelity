"""Check a model's forecast files against the format the stages read: ``wxfidelity validate MODEL [--json]``.

For every start date of the registry: which members exist; for each file's header: variables, shapes, the grid
(0.25 degrees, 721 or 720 rows, longitudes 0..359.75), lead hours (0..360 h every 6 h, the same as the ERA5 files),
the balance-snapshot and precipitation groups; for the values of one file (``--values all`` for every file): ranges
with the likely cause (geopotential instead of height, hPa instead of Pa, deg C, g/kg), missing values and constant
fields. Each finding has a severity (error, warning, info), a message and the fix. Errors mean the stages would
fail or give wrong scores; ``wxfidelity convert`` fixes most of them when it writes the files.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import Config
from .io.forecast_file import FORECAST_VARS, SNAPSHOT_LEADS, SNAPSHOT_VARS, STANDARD_LEADS

# plausible ranges of the median (lo, hi) and the extremes (min, max); units as in docs/DATA.md
RANGES = {
    "z500": ((4500, 6100), (4000, 6500)), "z850": ((900, 1700), (300, 2100)),
    "t2m": ((230, 310), (170, 345)), "t850": ((240, 300), (190, 330)), "t500": ((230, 275), (195, 300)),
    "t600": ((240, 285), (200, 310)), "t700": ((245, 290), (200, 315)),
    "u500": ((-30, 40), (-150, 150)), "v500": ((-20, 20), (-150, 150)), "u850": ((-20, 20), (-120, 120)),
    "v850": ((-20, 20), (-120, 120)), "u10m": ((-15, 15), (-90, 90)), "v10m": ((-15, 15), (-90, 90)),
    "q700": ((0, 0.012), (-1e-4, 0.04)), "q500": ((0, 0.006), (-1e-4, 0.03)), "q600": ((0, 0.009), (-1e-4, 0.035)),
    "q850": ((0, 0.018), (-1e-4, 0.045)), "msl": ((98000, 104000), (85000, 110000)), "tp06": ((0, 0.01), (-1e-4, 0.5)),
}
USED_BY = {"z500": "skill, spectra, balance, HMAS", "u500": "spectra (SFI, SII, l_eff), balance, HMAS",
           "v500": "spectra, balance, HMAS", "t850": "skill, thermal wind", "q700": "skill, thermal wind",
           "t2m": "extremes (EES), HMAS", "msl": "tropical cyclones", "u10m": "wind extremes, cyclones",
           "v10m": "wind extremes, cyclones"}


@dataclass
class Finding:
    severity: str          # error | warning | info
    where: str
    message: str
    fix: str = ""


def reach_note(last: float, full: float = 360) -> str:
    """What a forecast that ends at `last` hours cannot have (the medium-range scores of HMAS)."""
    if last >= full:
        return ""
    parts = []
    if last < 120:
        parts.append("no HMAS at any day (it needs the 24-120 h error-doubling fit, the day-5 extremes and the 120 h "
                     "thermal-wind balance)")
    gone = [d for d in (1, 3, 5, 7, 10, 15) if 24 * d > last]
    if gone:
        parts.append(f"no scores at day{'s' if len(gone) > 1 else ''} {', '.join(map(str, gone))}")
    parts.append(f"the stability score (ASI) of the whole cohort is computed over its leads up to {last:g} h, the window "
                 "every forecast reaches")
    return f"the forecasts end at {last:g} h, not {full:g} h: " + "; ".join(parts)


def _unit_hint(v: str, med: float) -> str:
    base = v.rstrip("0123456789") if v not in ("t2m", "u10m", "v10m", "tp06") else v
    if v in ("z500", "z850") and 3000 < med < 70000:
        return "looks like geopotential (m2 s-2): divide by 9.80665 to get geopotential height in m"
    if v in ("z500", "z850") and 30 < med < 700:
        return "looks like decametres: multiply by 10"
    if v == "msl" and 800 < med < 1150:
        return "looks like hPa: multiply by 100 to get Pa"
    if base == "t" or v == "t2m":
        if -90 < med < 60:
            return "looks like degrees Celsius: add 273.15"
    if base == "q" and 0.05 < med < 40:
        return "looks like g/kg: divide by 1000 to get kg/kg"
    if v == "tp06" and med > 0.05:
        return "looks like mm (kg m-2): divide by 1000 to get m"
    return "check the variable and its units against docs/DATA.md"


def _check_values(name: str, v: str, a: np.ndarray, out: list):
    finite = np.isfinite(a)
    frac_nan = 1 - finite.mean()
    if frac_nan > 0.0015:          # Aurora-style missing pole row is 1440/1038240 ~ 0.0014
        out.append(Finding("warning" if frac_nan < 0.05 else "error", name, f"{v}: {100 * frac_nan:.2f} % missing values",
                           "fill or mask the missing values; the stages treat NaN as missing only for a padded pole row"))
    if not finite.any():
        return
    x = a[finite]
    if np.nanstd(x) == 0:
        out.append(Finding("error", name, f"{v}: constant field ({float(x[0]):g})", "check that the right variable was written"))
        return
    if v not in RANGES:
        return
    (lo, hi), (mn, mx) = RANGES[v]
    med = float(np.median(x)); vmin, vmax = float(x.min()), float(x.max())
    if not lo <= med <= hi:
        out.append(Finding("error", name, f"{v}: median {med:.4g} outside the expected {lo:g}..{hi:g}", _unit_hint(v, med)))
    elif vmin < mn or vmax > mx:
        out.append(Finding("warning", name, f"{v}: values {vmin:.4g}..{vmax:.4g} beyond the plausible {mn:g}..{mx:g}",
                           "check for spikes or a few corrupt grid points"))


def check_file(source, name: str, expect_leads, values: bool = True) -> tuple[list, dict]:
    """Findings for one forecast file (path or bytes) and a summary of what it holds."""
    import netCDF4 as nc
    out: list[Finding] = []
    d = nc.Dataset("mem.nc", memory=bytes(source)) if isinstance(source, (bytes, bytearray, memoryview)) else nc.Dataset(str(source))
    info = {}
    with d:
        if "lead_hours" not in d.variables:
            out.append(Finding("error", name, "no lead_hours variable", "add lead_hours (int, hours from the start: 0, 6, ..., 360)"))
            return out, info
        leads = [int(h) for h in np.array(d["lead_hours"][:])]
        info["leads"] = {"first": leads[0], "last": leads[-1], "count": len(leads)}
        if list(expect_leads) != list(STANDARD_LEADS) and leads == list(expect_leads):
            out.append(Finding("info", name, f"leads every {leads[1] - leads[0]} h follow this setup's ERA5 files (the standard is every 6 h)",
                               "fine for this setup (e.g. the demo); real ERA5 files from wxfidelity prepare era5 are 6-hourly"))
        if leads != list(expect_leads):
            step = sorted({b - a for a, b in zip(leads, leads[1:])})
            if leads and leads == list(expect_leads)[:len(leads)]:
                out.append(Finding("warning", name, reach_note(leads[-1], list(expect_leads)[-1]),
                                   "fine: shorter forecasts are scored at the leads they reach; run to 360 h for every score"))
            elif step != [6]:
                msg, fix = f"lead step {step} h; wxfidelity needs every 6 h", "write leads 0, 6, ..., 360 (wxfidelity convert selects them)"
            else:
                msg, fix = f"leads {leads[:3]}..{leads[-1]} differ from the ERA5 files' {list(expect_leads)[:3]}..{list(expect_leads)[-1]}", \
                    "write exactly the leads 0, 6, ..., 360"
            if not (leads and leads == list(expect_leads)[:len(leads)]):
                out.append(Finding("error", name, msg, fix))
        lat = np.array(d["latitude"][:], float) if "latitude" in d.variables else None
        lon = np.array(d["longitude"][:], float) if "longitude" in d.variables else None
        if lat is None or lon is None:
            out.append(Finding("error", name, "no latitude/longitude variables", "name the coordinates latitude and longitude"))
            return out, info
        dlat = float(np.median(np.abs(np.diff(lat)))) if len(lat) > 1 else 0
        if not np.isclose(dlat, 0.25) or len(lon) != 1440:
            out.append(Finding("error", name, f"grid {len(lat)} x {len(lon)} (spacing {dlat:g} deg); wxfidelity needs 0.25 deg (721 x 1440)",
                               "regrid to the 0.25 deg ERA5 grid before converting "
                               "(wxfidelity convert does not regrid)"))
        else:
            if len(lat) not in (720, 721):
                out.append(Finding("error", name, f"{len(lat)} latitude rows", "use 721 rows 90..-90 (or 720 without the south pole)"))
            if lat[0] < lat[-1]:
                out.append(Finding("info", name, "latitudes run south to north", "accepted (the stages flip them); wxfidelity convert writes north to south"))
            if not np.isclose(lon[0], 0):
                out.append(Finding("error", name, f"longitudes start at {lon[0]:g}", "roll longitudes to 0..359.75 (wxfidelity convert does this)"))
        info["grid"] = [len(lat), len(lon)]
        missing = [v for v in FORECAST_VARS if v not in d.variables]
        for v in missing:
            out.append(Finding("error", name, f"missing {v} (used by: {USED_BY.get(v, 'the stages')})", f"add {v} ({_units(v)}), see docs/DATA.md"))
        shape = (len(leads), len(lat), len(lon))
        for v in FORECAST_VARS:
            if v in d.variables and tuple(d[v].shape) != shape:
                out.append(Finding("error", name, f"{v} has shape {tuple(d[v].shape)}, expected {shape}", "dimensions must be (lead, latitude, longitude)"))
        g = d.groups.get("physical_balance_snapshots")
        if g is None:
            out.append(Finding("warning", name, "no physical_balance_snapshots group: the thermal-wind balance, PCS and so HMAS will be undefined",
                               "add u850, v850, z850, t500, t600, t700, q500, q600, q850 at 72, 120, 360 h (wxfidelity convert builds the group from pressure levels)"))
        else:
            sl = [int(h) for h in np.array(g["lead_hours"][:])] if "lead_hours" in g.variables else []
            want = [h for h in SNAPSHOT_LEADS if h <= leads[-1]]        # a shorter forecast has the snapshots it reaches
            if sl != want:
                out.append(Finding("error", name, f"snapshot leads {sl}, expected {want}",
                                   f"write the snapshots at {', '.join(map(str, want))} h"))
            gm = [v for v in SNAPSHOT_VARS if v not in g.variables]
            if gm:
                out.append(Finding("warning", name, f"snapshot group lacks {', '.join(gm)}: thermal wind (PCS) incomplete", "add the missing levels"))
        p = d.groups.get("precipitation")
        if p is None or "tp06" not in p.variables:
            out.append(Finding("info", name, "no precipitation group: the rain scores are skipped", "optional: add tp06 (m per 6 h)"))
        info["prediction_object"] = d.getncattr("prediction_object") if "prediction_object" in d.ncattrs() else ""
        if values:
            idx = [i for i, h in enumerate(leads) if h in (0, 120, leads[-1])]
            for v in FORECAST_VARS:
                if v in d.variables and tuple(d[v].shape) == shape:
                    _check_values(name, v, np.array(d[v][idx], dtype=np.float64), out)
            if g is not None:
                for v in SNAPSHOT_VARS:
                    if v in g.variables:
                        _check_values(name, v, np.array(g[v][:], dtype=np.float64), out)
            if p is not None and "tp06" in p.variables:
                _check_values(name, "tp06", np.array(p["tp06"][idx[1:]], dtype=np.float64), out)
    return out, info


def _units(v: str) -> str:
    from .io.forecast_file import UNITS
    return UNITS.get(v, "")


def _era5_leads(cfg: Config, init: str):
    p = Path(cfg.era5.verification.format(init=init))
    if p.exists():
        import netCDF4 as nc
        with nc.Dataset(p) as d:
            return [int(h) for h in np.array(d["lead_hours"][:])]
    return list(STANDARD_LEADS)


def validate(cfg: Config, model: str, inits=None, values: str = "first", store=None) -> dict:
    """values: 'first' (the values of one file), 'all' or 'none'. Returns a dict with findings and ok."""
    from .io.storage import LocalForecastStore, open_store
    from .registry import Model, _checked
    findings: list[Finding] = []
    reg = cfg.registry
    try:
        _checked(Model(model, model, "point"))
    except ValueError as e:
        findings.append(Finding("error", "name", str(e), "rename the model (letters and digits)"))
    if model not in reg:
        findings.append(Finding("error", "registry", f"{model!r} is not in the registry",
                                f"wxfidelity init --model {model} --objective point|distributional|nwp ... (or add [[registry.add]] to wxfidelity.toml)"))
    inits = list(inits or reg.inits)
    if not inits:
        findings.append(Finding("error", "registry", "the registry has no start dates", "set [cohort] inits in your registry, or use the paper's"))
    store = store or open_store(cfg.forecasts)
    local = isinstance(store, LocalForecastStore)
    members, files = {}, []
    for init in inits:
        mem = store.members(model, init)
        members[init] = mem
        files += [(init, m) for m in mem]
    absent = [i for i in inits if not members[i]]
    if absent:
        eg = ", ".join(absent[:3]) + (", ..." if len(absent) > 3 else "")
        findings.append(Finding("error", "files", f"no files for {len(absent)} of {len(inits)} start dates ({eg}); looked for "
                                f"{cfg.forecasts.location(model, absent[0], 'm000')}",
                                "write those forecasts (wxfidelity convert), fix [forecasts] url/template, or limit the start dates (--inits)"))
    counts = sorted({len(m) for m in members.values() if m})
    if len(counts) > 1:
        findings.append(Finding("warning", "members", f"member counts differ between start dates: {counts}", "use the same members for every start date"))
    n_mem = counts[-1] if counts else 0
    if model in reg:
        obj = reg[model].objective
        if obj == "distributional" and n_mem < 2:
            findings.append(Finding("warning", "registry", "objective is distributional but there is one member: no ensemble scores",
                                    "provide >= 2 members per start date (m000, m001, ...)"))
        if obj != "distributional" and n_mem > 1:
            findings.append(Finding("info", "registry", f"{n_mem} members for a {obj} model: only m000 enters the tables",
                                    "set objective = \"distributional\" if the members are an ensemble"))
    summary = {}
    for k, (init, m) in enumerate(files):
        if not local and k > 0 and values != "all":
            break                                   # remote: one file (each read downloads it)
        name = Path(cfg.forecasts.location(model, init, m)).name
        try:
            fs, info = check_file(store.read(model, init, m), name, _era5_leads(cfg, init),
                                  values=(values == "all") or (values == "first" and k == 0))
        except Exception as e:                       # noqa: BLE001
            fs, info = [Finding("error", name, f"cannot read: {e}", "check that it is a netCDF4 file in the format of docs/DATA.md")], {}
        findings += fs
        if k == 0:
            summary = info
    errors = sum(f.severity == "error" for f in findings)
    return {"model": model, "ok": errors == 0, "errors": errors, "warnings": sum(f.severity == "warning" for f in findings),
            "start_dates": len(inits), "start_dates_with_files": sum(bool(m) for m in members.values()), "members": n_mem,
            "files_checked": len(files) if local or values == "all" else min(1, len(files)), "first_file": summary,
            "findings": [asdict(f) for f in _dedupe(findings)]}


def _dedupe(findings):
    """The same problem in many files is reported once, with the number of files."""
    seen: dict = {}
    for f in findings:
        k = (f.severity, f.message, f.fix)
        seen.setdefault(k, []).append(f.where)
    out = []
    for (sev, msg, fix), wh in seen.items():
        where = wh[0] if len(wh) == 1 else f"{wh[0]} and {len(wh) - 1} more"
        out.append(Finding(sev, where, msg, fix))
    order = {"error": 0, "warning": 1, "info": 2}
    return sorted(out, key=lambda f: order[f.severity])


def print_report(r: dict):
    print(f"{r['model']}: {r['start_dates_with_files']} of {r['start_dates']} start dates have files, {r['members']} member(s); "
          f"{r['files_checked']} file(s) checked")
    for f in r["findings"]:
        print(f"  {f['severity'].upper():7s} {f['where']}: {f['message']}" + (f"\n          fix: {f['fix']}" if f["fix"] else ""))
    print("OK: the files are in the format the stages read" if r["ok"] else f"{r['errors']} error(s): fix them before running the stages")


def as_json(r: dict) -> str:
    return json.dumps(r, indent=1)
