"""The ``wxfidelity`` command line.

    wxfidelity init [--model NAME --objective ... --forecasts URL --results DIR --data DIR]
                                              write wxfidelity.toml (non-interactive)
    wxfidelity doctor [--json]                what is installed, what exists, what is missing, and the next commands
    wxfidelity validate MODEL [--json]        check a model's forecast files against the format the stages read
    wxfidelity convert SOURCE... --model NAME xarray / zarr / netCDF / GRIB output to wxfidelity forecast files ([convert])
    wxfidelity [--config FILE] config show|check|init
    wxfidelity stream|events|beta|ensemble|consensus [--inits ...] [--models ...] [--device cuda:0]
                                              per-forecast stages (the [stages] extra; all 30 start dates by default)
    wxfidelity ensemble-mean [--workers N]    the mean of M members scored as a forecast (registry names <model>mean<M>)
    wxfidelity record                         out-of-record temperatures matched with equally anomalous ones within it
    wxfidelity maps                           T2M crops of the temperature cases
    wxfidelity genesis detect [--era5-only]   cyclone nodes and tracks
    wxfidelity aggregate [STEP ...]           tables from the per-file records (all steps by default)
    wxfidelity composite                      HMAS tables, then Q and the RMSE-rank / HMAS-rank correlation
    wxfidelity attribution                    objective vs architecture attribution
    wxfidelity theory                         tests of the theory without a fitted parameter, the HMAS reference values,
                                              and the ensemble means beside their members (if the registry has any)
    wxfidelity sfs [--day D --var V --pcs P]  SFS ceilings and Pareto front (no options: the paper's eight files)
    wxfidelity genesis score|summary|sensitivity  (score --era5-only: ERA5's own tracks -> genesis_a/era5_reference)
    wxfidelity tables                         every table of the paper from the per-file records, in dependency order
    wxfidelity run [--models ...]             every per-forecast stage, then every table
    wxfidelity evaluate MODEL [--no-stages]   one added forecast: its stages, every table with it, its report card
    wxfidelity report MODEL [--day 5]         one forecast's report card (report.md, report.json, figures)
    wxfidelity demo make DIR                  a synthetic demo cohort with known answers
                                              (then: wxfidelity --config DIR/wxfidelity.toml run)
    wxfidelity demo export DIR --model M --out OUT.zarr [--layout earth2studio|weatherbench2] [--max-lead H]
                                              a demo model as zarr
    wxfidelity figures [NAME ...] [--list]    the paper's figures from the tables (the [figures] extra)
    wxfidelity prepare era5 [--inits ...] [--kinds verification tc_surface balance]
                                              per-start-date ERA5 files (public ARCO-ERA5)
    wxfidelity prepare static | climatology [--inits ...]
                                              land-sea mask; WB2 climatology for the start dates' days of year
    wxfidelity prepare reference moments|reference [--days 1-366 --hours 0,6,12,18]
    wxfidelity prepare reference records --periods 1979-2015,1979-2023 [--days ...]
                                              local records over other periods of years
    wxfidelity prepare cmorph [--start 2024-01-01 --end 2026-05-31]
    wxfidelity prepare screen-temperature | screen-hazards [rain|wind|both] | select-dates | fonts | natural-earth
    wxfidelity parity --stored DIR            compare the results folder with stored results

Exit codes: 0 success, 1 problems found (validation errors, stage failures, parity differences), 2 usage or settings
error. --json (doctor, validate, convert, evaluate, report, parity) prints one JSON document on stdout; --dry-run
(evaluate, run, convert, prepare era5|climatology|reference) shows what would happen without doing it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .config import load_config

EXAMPLE_CONFIG = """# wxfidelity settings: only the keys you change are needed (wxfidelity/data/defaults.toml has all)
[paths]
results = "./wxfidelity_results"
reference = "./wxfidelity_data/ref"
era5 = "./wxfidelity_data/era5"

[forecasts]
url = "./wxfidelity_data/forecasts"    # or s3://<bucket>/<prefix> with the [remote] extra
"""


def _cmd_config(cfg, a):
    if a.action == "init":
        p = Path("wxfidelity.toml")
        if p.exists():
            sys.exit("wxfidelity.toml already exists; not overwritten")
        p.write_text(EXAMPLE_CONFIG); print(f"wrote {p.resolve()}")
        return
    if a.action == "show":
        print(f"settings from: {', '.join(cfg.sources)}")
        for sec in ("paths", "forecasts", "era5", "mirror", "numerics", "composite"):
            print(f"[{sec}]"); [print(f"  {k} = {v}") for k, v in vars(getattr(cfg, sec)).items()]
        print(f"registry: {len(cfg.registry.forecasts)} forecasts, {len(cfg.registry.inits)} start dates")
        return
    # check: which inputs and stage outputs exist (wxfidelity doctor has the full picture and the next steps)
    lay = cfg.layout
    rows = [("results folder", lay.results), ("reference folder", cfg.paths.reference), ("ERA5 folder", cfg.paths.era5),
            ("streaming records", lay.run_a_files), ("events records", lay.events_a_files), ("tail-calibration records", lay.events_b_files),
            ("ensemble records", lay.ensemble_groups), ("shared-error records", lay.consensus_inits), ("cyclone tracks", lay.genesis_tracks),
            ("IBTrACS", cfg.paths.reference / "ibtracs.csv"), ("tables", lay.aggregate_a)]
    for name, p in rows:
        n = len(list(p.glob("*"))) if p.is_dir() else (1 if p.exists() else 0)
        print(f"  {'ok ' if n else '-- '} {name:26s} {p}" + (f"  ({n} files)" if p.is_dir() and n else ""))
    if not cfg.numerics.is_paper_default:
        print("  note: numerics differ from the paper's (sht_dtype / thermal_wind_temperature); use a separate results folder")


def _inits(cfg, a):
    return a.inits or list(cfg.registry.inits)


def _cmd_stage(cfg, a):
    from .stages import beta, consensus, ensemble, events, stream
    kw = dict(overwrite=a.overwrite)
    if a.cmd == "ensemble-mean":
        from .stages import ensmean
        n = ensmean.run(cfg, _inits(cfg, a), a.models, a.device, workers=a.workers, **kw)
    elif a.cmd == "record":
        from .stages import record
        n = record.run(cfg, _inits(cfg, a), a.models, **kw)
    elif a.cmd == "stream":
        n = stream.run(cfg, _inits(cfg, a), a.models, a.members, a.device, **kw)
    elif a.cmd == "events":
        n = events.run(cfg, _inits(cfg, a), a.models, a.members, a.device, **kw)
    elif a.cmd == "beta":
        n = beta.run(cfg, _inits(cfg, a), a.models, **kw)
    elif a.cmd == "ensemble":
        n = ensemble.run(cfg, _inits(cfg, a), a.models, a.device, **kw)
    else:
        n = consensus.run(cfg, _inits(cfg, a), a.device, **kw)
    sys.exit(1 if n else 0)


def _cmd_maps(cfg, a):
    from .stages import maps
    maps.run(cfg)


def _cmd_aggregate(cfg, a):
    from .aggregate import STEPS
    steps = a.steps or list(STEPS)
    bad = [s for s in steps if s not in STEPS]
    if bad:
        sys.exit(f"unknown step(s) {bad}; known: {', '.join(STEPS)}")
    from .pipeline import expected_nans
    with expected_nans():
        for s in steps:
            STEPS[s](cfg)


def _cmd_composite(cfg, a):
    from .composite import activity_rank, hmas_tables
    from .pipeline import expected_nans
    with expected_nans():
        hmas_tables(cfg); activity_rank(cfg)


def _cmd_attribution(cfg, a):
    from .attribution import attribution
    from .pipeline import expected_nans
    with expected_nans():
        attribution(cfg)


def _cmd_theory(cfg, a):
    from .aggregate import ensmean_tables
    from .composite import hmas_reference
    from .pipeline import expected_nans
    from .theory_tests import theory_tests
    with expected_nans():
        theory_tests(cfg); hmas_reference(cfg); ensmean_tables(cfg)


def _cmd_sfs(cfg, a):
    from .sfs import ensemble_feasibility, sfs_all, sfs_pareto
    if a.ensemble:
        res = ensemble_feasibility(cfg, a.ensemble, a.var)
        for d, c in res["ceilings"].items():
            print(f"day {d:>2s}: SFS point {c['SFS_point']:.3f}  distributional {c['SFS_distributional']:.3f}  "
                  f"(SFI ceiling point {c['SFI_point']:.3f}, SII ceiling {c['SII']:.3f}, information {c['info_rel_day1']:.3f})")
        return
    if a.day is None:
        sfs_all(cfg, a.var)
    else:
        sfs_pareto(cfg, a.day, a.var, a.pcs)


def _cmd_genesis(cfg, a):
    from .cyclones import per_model_summary, run_sensitivity, score_setting, sensitivity_table
    if a.action == "detect":
        from .cyclones import detect
        sys.exit(1 if detect.run(cfg, _inits(cfg, a), a.models, a.members, a.device, a.era5_only, overwrite=a.overwrite) else 0)
    if a.action == "score":
        if a.era5_only:                                    # ERA5's own tracks against IBTrACS -> genesis_a/era5_reference
            score_setting(cfg, a.setting, glob="era5_*.json", out=cfg.layout.genesis / "era5_reference", dist=a.dist, win=a.win, wind=a.wind)
        else:
            score_setting(cfg, a.setting, dist=a.dist, win=a.win, wind=a.wind)
    elif a.action == "summary":
        per_model_summary(cfg, a.setting)
    else:
        run_sensitivity(cfg) if a.run else sensitivity_table(cfg)


def _cmd_tables(cfg, a):
    from .pipeline import tables
    tables(cfg)


def _cmd_run(cfg, a):
    if a.dry_run:
        from .evaluate import plan, print_plan
        p = plan(cfg, a.models); _out(a, p, print_plan); sys.exit(0 if p["ready"] else 1)
    from .pipeline import run
    sys.exit(1 if run(cfg, a.models, a.inits, a.device) else 0)


def _cmd_evaluate(cfg, a):
    from .evaluate import evaluate, plan, print_plan
    if a.dry_run:
        p = plan(cfg, [a.model]); _out(a, p, print_plan); sys.exit(0 if p["ready"] else 1)
    r = evaluate(cfg, a.model, run_stages=not a.no_stages, device=a.device, report=not a.no_report, day=a.day)
    if a.json:
        r.update(_report_summary(cfg, a.model, a.day) if r.get("report") else {})
        _emit(r)
    sys.exit(1 if r["failures"] else 0)


def _report_summary(cfg, model, day):
    from .report import collect
    c = collect(cfg, model, day)
    return {"hmas": c["hmas"], "components": {k: v.get("value") for k, v in c["components"].items()},
            "strongest": c.get("strongest"), "weakest": c.get("weakest"),
            "Q": c["spectral"].get("Q_band", {}).get("value"), "extremes": c.get("extremes"), "cyclones": c.get("cyclones"),
            "shared_error_available": c["shared_error"]["available"]}


def _cmd_report(cfg, a):
    from .report import write_report
    p = write_report(cfg, a.model, day=a.day, out=a.out, with_figures=not a.no_figures)
    if a.json:
        _emit({"model": a.model, "report": str(p), "report_json": str(p.with_name("report.json")), **_report_summary(cfg, a.model, a.day)})


_STDOUT = sys.stdout                                  # with --json, progress goes to stderr and only JSON to stdout


def _emit(obj):
    print(json.dumps(obj, indent=1, default=str), file=_STDOUT, flush=True)


def _out(a, result, printer):
    """--json: one JSON document on stdout; otherwise the readable form."""
    if getattr(a, "json", False):
        _emit(result)
    else:
        printer(result)


def _cmd_doctor(cfg, a):
    from .doctor import doctor, print_doctor
    r = doctor(cfg, a.inits); _out(a, r, print_doctor)
    sys.exit(0 if r["ready"] else 1)


def _cmd_validate(cfg, a):
    from .validate import print_report, validate
    r = validate(cfg, a.model, a.inits, values=a.values); _out(a, r, print_report)
    sys.exit(0 if r["ok"] else 1)


INIT_TEMPLATE = """# wxfidelity settings, written by `wxfidelity init`: only what differs from the defaults (edit freely)
[paths]
results = "{results}"
reference = "{data}/ref"            # climatology, land-sea mask, T2M reference, IBTrACS
era5 = "{data}/era5"                # per-start-date ERA5 files (wxfidelity prepare era5)

[forecasts]
url = "{forecasts}"                 # local folder or s3://... ([remote] extra)
template = "{template}"

[numerics]
device = "{device}"
"""


def _cmd_init(a):
    from .registry import Model, _checked
    d = Path(a.dir).resolve(); d.mkdir(parents=True, exist_ok=True)
    p = d / "wxfidelity.toml"
    if p.exists() and not a.force:
        print(f"wxfidelity init: {p} exists; not overwritten (use --force)", file=sys.stderr); sys.exit(2)
    data = Path(a.data or d / "wxfidelity_data").resolve()
    text = INIT_TEMPLATE.format(results=Path(a.results or d / "wxfidelity_results").resolve(), data=data,
                                forecasts=a.forecasts or data / "forecasts", template=a.template, device=a.device)
    if a.registry:
        text += f'\n[registry]\nfile = "{Path(a.registry).resolve()}"\n'
    if a.model:
        m = _checked(Model(a.model, a.label or a.model, a.objective, a.architecture, color=a.color, marker=a.marker))
        text += (f'\n[[registry.add]]               # your model, added to the cohort\nname = "{m.name}"\nlabel = "{m.label}"\n'
                 f'objective = "{m.objective}"\narchitecture = "{m.architecture}"\ncolor = "{m.color}"\nmarker = "{m.marker}"\n')
    p.write_text(text)
    cfg = load_config(p)                               # proves it loads
    print(f"wrote {p} ({len(cfg.registry.forecasts)} forecasts, {len(cfg.registry.inits)} start dates); next: wxfidelity --config {p} doctor")


def _cmd_convert(cfg, a):
    from .convert import ConvertError, convert, open_sources, print_result
    mapping = {}
    if a.map_file:
        import tomllib
        mapping.update(tomllib.loads(Path(a.map_file).read_text()).get("map", {}))
    for m in a.map or []:
        k, sep, v = m.partition("=")
        if not sep:
            print(f"wxfidelity convert: --map {m!r}: use TARGET=NAME[@LEVEL]", file=sys.stderr); sys.exit(2)
        mapping[k.strip()] = v.strip()
    try:
        src = open_sources(a.sources, a.format, a.init, cfg.forecasts.storage_options or None)
        r = convert(cfg, a.model, src, mapping, a.inits, a.members, a.tp, a.out, a.overwrite, a.dry_run, a.allow_short)
    except ConvertError as e:
        if a.json:
            _emit({"model": a.model, "ok": False, "error": str(e)})
        else:
            print(f"wxfidelity convert: {e}", file=sys.stderr)
        sys.exit(1)
    r["ok"] = True
    _out(a, r, lambda x: print_result(x, a.dry_run))


def _cmd_demo(cfg, a):
    from . import demo
    if a.action == "export":
        if not a.model or not a.out:
            print("wxfidelity demo export DIR --model MODEL --out OUT.zarr [--layout earth2studio|weatherbench2]", file=sys.stderr); sys.exit(2)
        demo.export_zarr(a.dir, a.model, a.out, a.layout, a.max_lead)
        return
    demo.make(a.dir, device=a.device)
    print(f"next: wxfidelity --config {Path(a.dir).resolve() / 'wxfidelity.toml'} run")


def _cmd_figures(cfg, a):
    from .figures import paper
    if a.list:
        print("\n".join(paper.ALL)); return
    paper.draw(cfg, a.names or None)


def _cmd_prepare(cfg, a):
    import datetime as dt
    from . import prepare
    what = a.what
    rest = list(a.args or [])
    if "--dry-run" in rest:                            # wherever it is typed, --dry-run never downloads
        rest.remove("--dry-run"); a.dry_run = True
    if what in ("era5", "static", "climatology", "ibtracs") and rest:
        # options typed after the action land in the pass-through list: parse them here (unknown options are errors)
        extra = argparse.ArgumentParser(prog=f"wxfidelity prepare {what}")
        extra.add_argument("--inits", nargs="+"); extra.add_argument("--jobs", type=int)
        extra.add_argument("--kinds", nargs="+", choices=["verification", "tc_surface", "balance"])
        extra.add_argument("--overwrite", action="store_true")
        e = extra.parse_args(rest)
        a.inits = e.inits or a.inits; a.kinds = e.kinds or a.kinds; a.jobs = e.jobs or a.jobs; a.overwrite = a.overwrite or e.overwrite
        rest = []
    a.args = rest
    if a.dry_run and what == "reference" and rest[:1] == ["records"]:
        from .prepare import reference as m
        m.configure(cfg); pp = argparse.ArgumentParser(prog="wxfidelity prepare reference records")
        pp.add_argument("--periods", required=True); pp.add_argument("--days"); pp.add_argument("--hours"); pp.add_argument("--jobs"); pp.add_argument("--threads")
        e = pp.parse_args(rest[1:]); periods = m.parse_periods(e.periods)
        days = m.valid_days(cfg.registry.inits) if e.days is None else None
        need = sorted({x for d in (days or range(1, 367)) for x in m.window(d)})
        years = max(p[1] for p in periods) - min(p[0] for p in periods) + 1
        gb = len(need) * years * 2.35e-3
        print(f"wxfidelity prepare reference records --periods {e.periods}\n  local records of {len(periods)} period(s) for {len(days or range(1, 367))} days of year: "
              f"reads {len(need)} calendar days x {years} years of ERA5 2 m temperature, download ~{gb:.0f} GB, disk ~{len(days or range(1, 367)) * len(periods) * 5.9e-3:.1f} GB, "
              f"~{max(1, round(gb / 1.8))} min\n(dry run: nothing downloaded)")
        return
    if a.dry_run and what in ("era5", "static", "climatology", "reference", "ibtracs"):
        from .doctor import bare, doctor
        steps = [st for st in doctor(cfg, a.inits)["next_steps"] if bare(st["command"]).startswith(f"wxfidelity prepare {what}")]
        for st in steps:
            print(f"{st['command']}\n  {st['why']}: download ~{st['download_gb']:g} GB, disk ~{st['disk_gb']:g} GB, ~{st['minutes']} min")
        print("nothing to do: the files exist" if not steps else "(dry run: nothing downloaded)")
        return
    if what == "ibtracs":
        from .prepare import assets
        return assets.ibtracs(cfg.paths.reference / "ibtracs.csv")
    if what in ("era5", "static", "climatology"):
        from .prepare import era5 as m
        return m.main(cfg, what, a.inits or (), a.kinds, a.jobs, a.overwrite)
    if what == "fonts":
        from .prepare import assets
        return assets.fonts(cfg.paths.fonts or "./wxfidelity_data/fonts")
    if what == "natural-earth":
        from .prepare import assets
        return assets.natural_earth(cfg.paths.natural_earth or "./wxfidelity_data/natural_earth")
    if what == "reference":
        from .prepare import reference as m
        m.configure(cfg); return m.main(a.args)
    if what == "cmorph":
        from .prepare import cmorph as m
        m.configure(cfg)
        return m.main(dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end))
    mod = {"screen-temperature": "screen_temperature", "screen-hazards": "screen_hazards", "select-dates": "select_dates"}[what]
    import importlib
    m = importlib.import_module(f"wxfidelity.prepare.{mod}")
    m.configure(cfg)
    return m.main(*a.args) if a.args else m.main()


def _cmd_parity(cfg, a):
    from .validation import compare_tree
    res = compare_tree(cfg.layout.results, a.stored, a.names or None, rtol=a.rtol)
    bad = [r for r in res if not r.ok]
    if a.json:
        _emit({"files": len(res), "identical": len(res) - len(bad), "differ": [r.line() for r in bad]})
    else:
        for r in res:
            print(r.line())
        print(f"\n{len(res) - len(bad)} of {len(res)} files match" + (f" (rtol {a.rtol:g})" if a.rtol else " exactly"))
    sys.exit(1 if bad else 0)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="wxfidelity",
                                description="Fidelity diagnostics for AI weather forecasts, beyond RMSE")
    p.add_argument("--version", action="version", version=f"wxfidelity {__version__}")
    p.add_argument("--config", help="settings file (default: $WXFIDELITY_CONFIG or ./wxfidelity.toml)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("init", help="write wxfidelity.toml from options (non-interactive)")
    s.add_argument("--dir", default=".", help="folder of wxfidelity.toml (default: here)")
    s.add_argument("--results", help="results folder (default: DIR/wxfidelity_results)")
    s.add_argument("--data", help="inputs folder holding ref/ (climatology, land-sea mask, T2M reference, IBTrACS) and era5/; "
                                  "wxfidelity prepare writes there (default: DIR/wxfidelity_data)")
    s.add_argument("--forecasts",
                   help="forecast folder or URL; wxfidelity convert writes there (default: DATA/forecasts)")
    s.add_argument("--template", default="{model}/{model}_{init}_{member}.nc")
    s.add_argument("--device", default="cuda", help="cuda, cuda:1 or cpu")
    s.add_argument("--registry", help="your own registry TOML (default: the paper's cohort and start dates)")
    s.add_argument("--model", help="your model's name (letters and digits)"); s.add_argument("--label")
    s.add_argument("--objective", default="point", choices=["point", "distributional", "nwp"])
    s.add_argument("--architecture", default="", help="graph | transformer | spherical | latent (for the attribution families)")
    s.add_argument("--color", default="#7b3fbf"); s.add_argument("--marker", default="D")
    s.add_argument("--force", action="store_true", help="overwrite an existing wxfidelity.toml")
    s.set_defaults(fn=None)
    s = sub.add_parser("convert",
                       help="convert xarray / zarr / netCDF / GRIB model output to wxfidelity forecast files")
    s.add_argument("sources", nargs="+", help="zarr stores, netCDF or GRIB files (globs allowed), or fsspec URLs")
    s.add_argument("--model", required=True, help="the model's name in the registry (letters and digits)")
    s.add_argument("--format", default="auto", choices=["auto", "zarr", "netcdf", "grib"])
    s.add_argument("--map", nargs="+", metavar="TARGET=NAME[@LEVEL]", help="source names of fields not recognised, e.g. z500=hgt@500")
    s.add_argument("--map-file", help="TOML file with a [map] table of TARGET = \"NAME[@LEVEL]\"")
    s.add_argument("--inits", nargs="+", help="start dates to convert (default: all in the sources)")
    s.add_argument("--init", help="the start date of a source whose time axis holds valid times")
    s.add_argument("--members", type=int, help="convert the first N members only")
    s.add_argument("--tp", choices=["interval", "accumulated"], help="precipitation 'tp': per 6 h or accumulated since the start")
    s.add_argument("--out", help="output folder (default: the [forecasts] location of wxfidelity.toml)")
    s.add_argument("--allow-short", action="store_true", help="write leads with gaps or another step anyway (for checking only; the stages refuse them)")
    s.add_argument("--overwrite", action="store_true"); s.add_argument("--dry-run", action="store_true"); s.add_argument("--json", action="store_true")
    s.set_defaults(fn=_cmd_convert)
    s = sub.add_parser("doctor", help="what is installed, what exists, what is missing, and the next commands")
    s.add_argument("--inits", nargs="+", help="start dates (default: the registry's)"); s.add_argument("--json", action="store_true")
    s.set_defaults(fn=_cmd_doctor)
    s = sub.add_parser("validate", help="check a model's forecast files against the format the stages read")
    s.add_argument("model"); s.add_argument("--inits", nargs="+"); s.add_argument("--json", action="store_true")
    s.add_argument("--values", default="first", choices=["first", "all", "none"], help="value checks on the first file, every file or none")
    s.set_defaults(fn=_cmd_validate)
    s = sub.add_parser("config", help="show, check or create settings"); s.add_argument("action", choices=["show", "check", "init"]); s.set_defaults(fn=_cmd_config)
    def stage_args(s, members=True, models=True):
        s.add_argument("--inits", nargs="+", help="start dates YYYYMMDDTHHMMSSZ (default: the registry's)")
        if models:
            s.add_argument("--models", nargs="+")
        if members:
            s.add_argument("--members", default="all", choices=["all", "m000"])
        s.add_argument("--device"); s.add_argument("--overwrite", action="store_true")
    for name, hlp, mem, mod in (("stream", "spectra, grid-point scores, energy and balance per forecast", True, True),
                                ("events", "temperature, wind and rain extremes and the first-pass cyclone tracker", True, True),
                                ("beta", "forecast-selected tail calibration (member m000)", False, True),
                                ("ensemble", "ensemble-mean skill, CRPS, spread and per-degree member agreement", False, True),
                                ("consensus", "shared-error Gram matrices and cross-spectra per start date", False, False)):
        s = sub.add_parser(name, help=hlp); stage_args(s, mem, mod); s.set_defaults(fn=_cmd_stage)
    s = sub.add_parser("record", help="out-of-record temperatures matched with equally anomalous points within the record (member m000)")
    stage_args(s, members=False); s.set_defaults(fn=_cmd_stage)
    s = sub.add_parser("ensemble-mean", help="score the mean of M members as a forecast (registry names <model>mean<M>)")
    stage_args(s, members=False); s.add_argument("--workers", type=int, default=8, help="processes that read the members")
    s.set_defaults(fn=_cmd_stage)
    s = sub.add_parser("maps", help="T2M crops of the temperature cases"); s.set_defaults(fn=_cmd_maps)
    s = sub.add_parser("aggregate", help="tables from the per-file records"); s.add_argument("steps", nargs="*"); s.set_defaults(fn=_cmd_aggregate)
    s = sub.add_parser("composite", help="HMAS tables, Q and the rank correlation"); s.set_defaults(fn=_cmd_composite)
    s = sub.add_parser("attribution", help="objective vs architecture attribution"); s.set_defaults(fn=_cmd_attribution)
    s = sub.add_parser("theory", help="parameter-free tests of the theory and the HMAS reference values"); s.set_defaults(fn=_cmd_theory)
    s = sub.add_parser("sfs", help="SFS ceilings and Pareto front")
    s.add_argument("--day", type=int); s.add_argument("--var", default="u500"); s.add_argument("--pcs", default="monotone", choices=["monotone", "close"])
    s.add_argument("--ensemble", metavar="MODEL", help="feasibility ceilings from this ensemble's own member agreement")
    s.set_defaults(fn=_cmd_sfs)
    s = sub.add_parser("genesis", help="cyclone genesis scores")
    s.add_argument("action", choices=["detect", "score", "summary", "sensitivity"]); s.add_argument("--setting", default="headline")
    stage_args(s); s.add_argument("--era5-only", action="store_true")
    s.add_argument("--dist", type=float); s.add_argument("--win", type=float); s.add_argument("--wind", type=float)
    s.add_argument("--run", action="store_true", help="with 'sensitivity': score all six settings first")
    s.set_defaults(fn=_cmd_genesis)
    s = sub.add_parser("tables", help="every table of the paper from the per-file records"); s.set_defaults(fn=_cmd_tables)
    s = sub.add_parser("run", help="every per-forecast stage, then every table"); stage_args(s, members=False)
    s.add_argument("--dry-run", action="store_true"); s.add_argument("--json", action="store_true"); s.set_defaults(fn=_cmd_run)
    s = sub.add_parser("evaluate", help="evaluate one added forecast against the cohort"); s.add_argument("model")
    s.add_argument("--no-stages", action="store_true", help="only the tables and the report (the stages have run)")
    s.add_argument("--no-report", action="store_true"); s.add_argument("--day", type=int, default=5); s.add_argument("--device")
    s.add_argument("--dry-run", action="store_true", help="show what would run and what is missing"); s.add_argument("--json", action="store_true")
    s.set_defaults(fn=_cmd_evaluate)
    s = sub.add_parser("report", help="one forecast's report card"); s.add_argument("model"); s.add_argument("--day", type=int, default=5)
    s.add_argument("--out", help="folder (default: <results>/reports/MODEL)"); s.add_argument("--no-figures", action="store_true")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=_cmd_report)
    s = sub.add_parser("demo", help="write the synthetic demo cohort, or export one demo model as zarr")
    s.add_argument("action", choices=["make", "export"]); s.add_argument("dir")
    s.add_argument("--device"); s.add_argument("--model", help="export: demo model (e.g. mymodel)"); s.add_argument("--out", help="export: zarr path")
    s.add_argument("--layout", default="earth2studio", choices=["earth2studio", "weatherbench2"])
    s.add_argument("--max-lead", type=int, help="export: cut the forecast at this lead (hours), e.g. 240 for 10 days")
    s.set_defaults(fn=_cmd_demo)
    s = sub.add_parser("prepare", help="inputs built from public sources (the [prepare] extra)")
    s.add_argument("what", choices=["era5", "static", "climatology", "ibtracs", "reference", "cmorph", "screen-temperature", "screen-hazards", "select-dates", "fonts", "natural-earth"])
    s.add_argument("--start", default="2024-01-01"); s.add_argument("--end", default="2026-05-31")
    s.add_argument("--inits", nargs="*", help="era5/climatology: start dates (default: the registry's)")
    s.add_argument("--kinds", nargs="*", choices=["verification", "tc_surface", "balance"], help="era5: which files (default: all three)")
    s.add_argument("--jobs", type=int, default=4, help="era5: parallel downloads"); s.add_argument("--overwrite", action="store_true")
    s.add_argument("--dry-run", action="store_true", help="era5/static/climatology/reference/ibtracs: sizes, no download")
    s.add_argument("args", nargs=argparse.REMAINDER, help="passed on (reference: moments|reference --days --hours --jobs --threads)")
    s.set_defaults(fn=_cmd_prepare)
    s = sub.add_parser("figures", help="the paper's figures from the tables")
    s.add_argument("names", nargs="*"); s.add_argument("--list", action="store_true"); s.set_defaults(fn=_cmd_figures)
    s = sub.add_parser("parity", help="compare the results folder with stored results")
    s.add_argument("--stored", required=True); s.add_argument("--rtol", type=float, default=0.0); s.add_argument("names", nargs="*")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=_cmd_parity)
    return p


def main(argv=None):
    global _STDOUT
    _STDOUT = sys.stdout
    a = build_parser().parse_args(argv)
    if a.cmd == "init":
        try:
            return _cmd_init(a)
        except ValueError as e:
            print(f"wxfidelity init: {e}", file=sys.stderr); sys.exit(2)
    try:
        cfg = load_config(a.config)
    except (OSError, ValueError, KeyError, TypeError) as e:     # unreadable or invalid settings: exit code 2
        print(f"wxfidelity: settings error: {e}", file=sys.stderr); sys.exit(2)
    import warnings
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable")   # torch, harmless (read-only weights)
    if getattr(a, "json", False):
        import contextlib
        with contextlib.redirect_stdout(sys.stderr):         # progress lines to stderr; _emit writes the JSON to stdout
            a.fn(cfg, a)
    else:
        a.fn(cfg, a)


if __name__ == "__main__":
    main()
