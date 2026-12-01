"""Genesis summaries: per-model scores of the headline setting, and the sensitivity table over the six settings.

Members are pooled per model; hit rates are fractions of (forecast, genesis event) pairs, so a 10-member model is
weighted per member. A conclusion is reported only if it holds under every setting (sensitivity_checks.json).
"""
from __future__ import annotations

import csv
import io
import json
from collections import defaultdict

import numpy as np

from ..config import Config
from ..io.results import write_text
from .match import LABELS, SETTINGS, load_ibtracs, score_setting

_pk = lambda r: float(r["obs_peak_kt"]) if r["obs_peak_kt"] not in ("", "nan") else np.nan


def _frac(a, b):
    return a / b if b else np.nan


def _read(folder):
    ev = list(csv.DictReader(open(folder / "events.csv"))); pf = list(csv.DictReader(open(folder / "per_file.csv")))
    by = defaultdict(list); fa = defaultdict(list)
    for r in ev: by[r["file"].split("_")[0]].append(r)
    for r in pf: fa[r["file"].split("_")[0]].append(int(r["n_false_alarms"]))
    return by, fa


def per_model_summary(cfg: Config, setting: str = "headline") -> list:
    """Per model: hit rate (all storms, >= 64 kt, 34-64 kt), false alarms per forecast, median position and timing
    errors of hits -> <setting folder>/per_model_summary.csv; also the target storms of the registry."""
    reg = cfg.registry
    D = cfg.layout.genesis / SETTINGS[setting][0]
    by, fa = _read(D)
    fam = {m: "point" for m in reg.point} | {m: "distrib." for m in reg.distributional} | {m: "NWP" for m in reg.nwp} | {"era5": "reference"}
    order = ["era5"] + reg.nwp + reg.ai
    out = []
    for m in order:
        rs = by[m]; h = [r for r in rs if r["hit"] == "True"]
        s64 = [r for r in rs if _pk(r) >= 64]; sts = [r for r in rs if 34 <= _pk(r) < 64]
        out.append(dict(model=m, family=fam[m], files=len(fa[m]), hit_all=_frac(len(h), len(rs)), hit_64=_frac(sum(r["hit"] == "True" for r in s64), len(s64)),
                        hit_ts=_frac(sum(r["hit"] == "True" for r in sts), len(sts)), fa=np.mean(fa[m]) if fa[m] else np.nan,
                        pos=np.median([float(r["pos_err_km"]) for r in h]) if h else np.nan,
                        tim=np.median([float(r["time_err_h"]) for r in h]) if h else np.nan, n64=len(s64), nall=len(rs)))
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    write_text(D / "per_model_summary.csv", buf.getvalue())
    for name, init in reg.target_storms:
        line = []
        for m in order:
            rs = [r for r in by[m] if r["name"] == name and r["file"].split("_")[1].startswith(init)]
            if rs: line.append(f"{m} {sum(r['hit'] == 'True' for r in rs)}/{len(rs)}")
        print(f"  {name:9s}: " + ", ".join(line))
    return out


def sensitivity_table(cfg: Config) -> dict:
    """Hit rate (all, >= 64 kt) and false alarms per forecast of every model under each setting, and the robustness
    checks of the qualitative statements -> genesis_a/sensitivity_table.csv, sensitivity_checks.json."""
    reg, G = cfg.registry, cfg.layout.genesis
    CFG = [(k, SETTINGS[k][0], LABELS[k]) for k in SETTINGS]
    MODELS = reg.nwp + reg.ai
    POINT, AI = reg.point, reg.ai
    FAM = {m: "point" for m in reg.point} | {m: "distrib" for m in reg.distributional} | {m: "nwp" for m in reg.nwp} | {"era5": "ref"}
    res = {}
    for key, d, _ in CFG:
        by, fa = _read(G / d)
        for m in ["era5"] + MODELS:
            rs = by[m]; s64 = [r for r in rs if _pk(r) >= 64]
            res[(key, m)] = (np.mean([r["hit"] == "True" for r in rs]), np.mean([r["hit"] == "True" for r in s64]), np.mean(fa[m]))
    rows = []
    for m in ["era5"] + MODELS:
        rows.append({"model": m, "family": FAM[m], **{f"hit_all_{k}": round(res[(k, m)][0], 3) for k, _, _ in CFG},
                     **{f"hit64_{k}": round(res[(k, m)][1], 3) for k, _, _ in CFG}, **{f"fa_{k}": round(res[(k, m)][2], 2) for k, _, _ in CFG}})
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    write_text(G / "sensitivity_table.csv", buf.getvalue())

    def holds(f): return all(f(k) for k, _, _ in CFG)
    fam_mean = lambda k, fam, i: np.mean([res[(k, m)][i] for m in MODELS if FAM[m] == fam])
    # the paper's qualitative statements; a statement about named forecasts is checked only if the cohort has them
    fams = set(FAM[m] for m in MODELS)
    statements = [
        ("ERA5 hit rate exceeds every forecast", set(), lambda: holds(lambda k: all(res[(k, "era5")][0] > res[(k, m)][0] for m in MODELS))),
        ("distributional mean false alarms > point mean", {"@distrib", "@point"}, lambda: holds(lambda k: fam_mean(k, "distrib", 2) > fam_mean(k, "point", 2))),
        ("FengWu lowest hit rate", {"fengwu"}, lambda: holds(lambda k: min(MODELS, key=lambda m: res[(k, m)][0]) == "fengwu")),
        ("FengWu and FuXi are the two lowest", {"fengwu", "fuxi"}, lambda: holds(lambda k: set(sorted(MODELS, key=lambda m: res[(k, m)][0])[:2]) == {"fengwu", "fuxi"})),
        ("distributional mean hit rate within 5 points of point mean", {"@distrib", "@point"}, lambda: holds(lambda k: abs(fam_mean(k, "distrib", 0) - fam_mean(k, "point", 0)) < 0.05)),
        ("distributional mean hit rate > point mean", {"@distrib", "@point"}, lambda: holds(lambda k: fam_mean(k, "distrib", 0) > fam_mean(k, "point", 0))),
        ("GFS hit rate >= median AI model", {"gfs"}, lambda: holds(lambda k: res[(k, "gfs")][0] >= np.median([res[(k, m)][0] for m in AI]))),
        ("Pangu or Aurora best point model (>=64 kt)", {"pangu", "aurora"}, lambda: holds(lambda k: max(POINT, key=lambda m: res[(k, m)][1]) in ("pangu", "aurora"))),
    ]
    have = set(MODELS) | {f"@{f}" for f in fams}
    checks = {c: f() for c, need, f in statements if need <= have}
    json_out = {c: bool(v) for c, v in checks.items()}
    write_text(G / "sensitivity_checks.json", json.dumps(json_out, indent=1))
    from ..registry import PAPER
    if set(PAPER.forecasts) <= set(MODELS):              # the paper's cohort: print its statements
        print("  statements of the paper on cyclone genesis, checked under every setting (no = does not hold):")
        for c, v in checks.items():
            print(f"  {'YES' if v else 'no '}  {c}")
    else:
        print(f"  the paper's genesis statements are evaluated for this cohort in {G / 'sensitivity_checks.json'} (not printed)")
    return json_out


def run_sensitivity(cfg: Config) -> dict:
    """The headline scoring and the five sensitivity settings, then the per-model summary and the sensitivity table."""
    storms = load_ibtracs(cfg.paths.reference / "ibtracs.csv")
    for s in SETTINGS:
        score_setting(cfg, s, storms=storms)
    per_model_summary(cfg, "headline")
    return sensitivity_table(cfg)
