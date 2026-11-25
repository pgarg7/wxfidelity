"""The ``hmas`` command line.

    hmas [--config FILE] config show|check|init
    hmas stream|events|beta|ensemble|consensus [--inits ...] [--models ...] [--device cuda:0]
                                        per-forecast stages (the [stages] extra; all 30 start dates by default)
    hmas maps                           T2M crops of the temperature cases
    hmas genesis detect [--era5-only]   cyclone nodes and tracks
    hmas aggregate [STEP ...]           tables from the per-file records (all steps by default)
    hmas composite                      HMAS tables, then Q and the RMSE-rank / HMAS-rank correlation
    hmas attribution                    objective vs architecture attribution
    hmas sfs [--day D --var V --pcs P]  SFS ceilings and Pareto front (no options: the paper's eight files)
    hmas genesis score|summary|sensitivity  (score --era5-only: ERA5's own tracks -> genesis_a/era5_reference)
    hmas tables                         every table of the paper from the per-file records, in dependency order
    hmas run [--models ...]             every per-forecast stage, then every table
    hmas evaluate MODEL [--no-stages]   one added forecast: its stages, every table with it included, its report card
    hmas report MODEL [--day 5]         one forecast's report card (report.md, report.json, figures) from the tables
    hmas demo make DIR                  a synthetic demo cohort with known answers (then: hmas --config DIR/hmas.toml run)
    hmas figures [NAME ...] [--list]    the paper's figures from the tables (the [figures] extra)
    hmas prepare era5 [--inits ...] [--kinds verification tc_surface balance]   per-start-date ERA5 files (public ARCO-ERA5)
    hmas prepare static | climatology [--inits ...]   land-sea mask; WB2 climatology for the start dates' days of year
    hmas prepare reference moments|reference [--days 1-366 --hours 0,6,12,18]
    hmas prepare cmorph [--start 2024-01-01 --end 2026-05-31]
    hmas prepare screen-temperature | screen-hazards [rain|wind|both] | select-dates | fonts | natural-earth
    hmas parity --stored DIR            compare the results folder with stored results
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import load_config

EXAMPLE_CONFIG = """# hmas settings: only the keys you change are needed (see hmas/data/defaults.toml for all of them)
[paths]
results = "./hmas_results"
reference = "./hmas_data/ref"
era5 = "./hmas_data/era5"

[forecasts]
url = "./hmas_data/forecasts"          # or s3://<bucket>/<prefix> with the [remote] extra
"""


def _cmd_config(cfg, a):
    if a.action == "init":
        p = Path("hmas.toml")
        if p.exists():
            sys.exit("hmas.toml already exists; not overwritten")
        p.write_text(EXAMPLE_CONFIG); print(f"wrote {p.resolve()}")
        return
    if a.action == "show":
        print(f"settings from: {', '.join(cfg.sources)}")
        for sec in ("paths", "forecasts", "era5", "mirror", "numerics", "composite"):
            print(f"[{sec}]"); [print(f"  {k} = {v}") for k, v in vars(getattr(cfg, sec)).items()]
        print(f"registry: {len(cfg.registry.forecasts)} forecasts, {len(cfg.registry.inits)} start dates")
        return
    # check: which inputs and stage outputs exist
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
    if a.cmd == "stream":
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
    for s in steps:
        STEPS[s](cfg)


def _cmd_composite(cfg, a):
    from .composite import activity_rank, hmas_tables
    hmas_tables(cfg); activity_rank(cfg)


def _cmd_attribution(cfg, a):
    from .attribution import attribution
    attribution(cfg)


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
    from .pipeline import run
    sys.exit(1 if run(cfg, a.models, a.inits, a.device) else 0)


def _cmd_evaluate(cfg, a):
    from .evaluate import evaluate
    r = evaluate(cfg, a.model, run_stages=not a.no_stages, device=a.device, report=not a.no_report, day=a.day)
    sys.exit(1 if r["failures"] else 0)


def _cmd_report(cfg, a):
    from .report import write_report
    write_report(cfg, a.model, day=a.day, out=a.out, with_figures=not a.no_figures)


def _cmd_demo(cfg, a):
    from . import demo
    demo.make(a.dir, device=a.device)
    print(f"next: hmas --config {Path(a.dir).resolve() / 'hmas.toml'} run")


def _cmd_figures(cfg, a):
    from .figures import paper
    if a.list:
        print("\n".join(paper.ALL)); return
    paper.draw(cfg, a.names or None)


def _cmd_prepare(cfg, a):
    import datetime as dt
    from . import prepare
    what = a.what
    if what in ("era5", "static", "climatology"):
        from .prepare import era5 as m
        return m.main(cfg, what, a.inits or (), a.kinds, a.jobs, a.overwrite)
    if what == "fonts":
        from .prepare import assets
        return assets.fonts(cfg.paths.fonts or "./hmas_data/fonts")
    if what == "natural-earth":
        from .prepare import assets
        return assets.natural_earth(cfg.paths.natural_earth or "./hmas_data/natural_earth")
    if what == "reference":
        from .prepare import reference as m
        m.configure(cfg); return m.main(a.args)
    if what == "cmorph":
        from .prepare import cmorph as m
        m.configure(cfg)
        return m.main(dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end))
    mod = {"screen-temperature": "screen_temperature", "screen-hazards": "screen_hazards", "select-dates": "select_dates"}[what]
    import importlib
    m = importlib.import_module(f"hmas.prepare.{mod}")
    m.configure(cfg)
    return m.main(*a.args) if a.args else m.main()


def _cmd_parity(cfg, a):
    from .validation import compare_tree
    res = compare_tree(cfg.layout.results, a.stored, a.names or None, rtol=a.rtol)
    for r in res:
        print(r.line())
    bad = [r for r in res if not r.ok]
    print(f"\n{len(res) - len(bad)} of {len(res)} files match" + (f" (rtol {a.rtol:g})" if a.rtol else " exactly"))
    sys.exit(1 if bad else 0)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hmas", description="Holistic Model Assessment of AI weather forecasts")
    p.add_argument("--version", action="version", version=f"hmas {__version__}")
    p.add_argument("--config", help="settings file (default: $HMAS_CONFIG or ./hmas.toml)")
    sub = p.add_subparsers(dest="cmd", required=True)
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
    s = sub.add_parser("maps", help="T2M crops of the temperature cases"); s.set_defaults(fn=_cmd_maps)
    s = sub.add_parser("aggregate", help="tables from the per-file records"); s.add_argument("steps", nargs="*"); s.set_defaults(fn=_cmd_aggregate)
    s = sub.add_parser("composite", help="HMAS tables, Q and the rank correlation"); s.set_defaults(fn=_cmd_composite)
    s = sub.add_parser("attribution", help="objective vs architecture attribution"); s.set_defaults(fn=_cmd_attribution)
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
    s = sub.add_parser("run", help="every per-forecast stage, then every table"); stage_args(s, members=False); s.set_defaults(fn=_cmd_run)
    s = sub.add_parser("evaluate", help="evaluate one added forecast against the cohort"); s.add_argument("model")
    s.add_argument("--no-stages", action="store_true", help="only the tables and the report (the stages have run)")
    s.add_argument("--no-report", action="store_true"); s.add_argument("--day", type=int, default=5); s.add_argument("--device")
    s.set_defaults(fn=_cmd_evaluate)
    s = sub.add_parser("report", help="one forecast's report card"); s.add_argument("model"); s.add_argument("--day", type=int, default=5)
    s.add_argument("--out", help="folder (default: <results>/reports/MODEL)"); s.add_argument("--no-figures", action="store_true")
    s.set_defaults(fn=_cmd_report)
    s = sub.add_parser("demo", help="write the synthetic demo cohort"); s.add_argument("action", choices=["make"]); s.add_argument("dir")
    s.add_argument("--device"); s.set_defaults(fn=_cmd_demo)
    s = sub.add_parser("prepare", help="inputs built from public sources (the [prepare] extra)")
    s.add_argument("what", choices=["era5", "static", "climatology", "reference", "cmorph", "screen-temperature", "screen-hazards", "select-dates", "fonts", "natural-earth"])
    s.add_argument("--start", default="2024-01-01"); s.add_argument("--end", default="2026-05-31")
    s.add_argument("--inits", nargs="*", help="era5/climatology: start dates (default: the registry's)")
    s.add_argument("--kinds", nargs="*", choices=["verification", "tc_surface", "balance"], help="era5: which files (default: all three)")
    s.add_argument("--jobs", type=int, default=4, help="era5: parallel downloads"); s.add_argument("--overwrite", action="store_true")
    s.add_argument("args", nargs=argparse.REMAINDER, help="passed on (reference: moments|reference --days --hours --jobs --threads)")
    s.set_defaults(fn=_cmd_prepare)
    s = sub.add_parser("figures", help="the paper's figures from the tables")
    s.add_argument("names", nargs="*"); s.add_argument("--list", action="store_true"); s.set_defaults(fn=_cmd_figures)
    s = sub.add_parser("parity", help="compare the results folder with stored results")
    s.add_argument("--stored", required=True); s.add_argument("--rtol", type=float, default=0.0); s.add_argument("names", nargs="*")
    s.set_defaults(fn=_cmd_parity)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    cfg = load_config(a.config)
    a.fn(cfg, a)


if __name__ == "__main__":
    main()
