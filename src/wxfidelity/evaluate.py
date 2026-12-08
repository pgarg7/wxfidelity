"""Evaluate one forecast against a cohort: ``wxfidelity evaluate MODEL``.

Add the model to the registry first (``[[registry.add]]`` in wxfidelity.toml: name, label, objective, architecture,
colour, marker) and put its forecast files where ``[forecasts]`` points, for the cohort's start dates. Then:

  1. the per-forecast stages for that model only: stream, events, beta, ensemble (a distributional model with >= 2
     members) and cyclone detection; the cohort's records already in the results folder are reused (for the paper's
     cohort: the deposited reduced diagnostics);
  2. shared error (consensus) only if every forecast's raw files are reachable, since the error Gram matrices need
     all forecasts' fields at once; otherwise the cohort's stored shared-error tables are kept and the report says so;
  3. every table with the model included (aggregate, HMAS and Q, SFS and the Pareto front, genesis scores); the
     attribution of variance is not recomputed, so the cohort's stays as it was;
  4. the report card (``wxfidelity report``).
"""
from __future__ import annotations

from .config import Config


def plan(cfg: Config, models=None) -> dict:
    """What `wxfidelity evaluate MODEL` / `wxfidelity run` would do, without doing it: the forecast files, the stage
    outputs still to compute (finished ones are skipped), the inputs still missing (with the commands that make them,
    from wxfidelity.doctor) and a time estimate. ``ready`` is False while an input is missing."""
    from .doctor import bare, blocking, doctor, stage_minutes_per_file
    from .io.storage import open_store
    reg, lay = cfg.registry, cfg.layout
    models = list(models or reg.forecasts)
    inits = list(reg.inits)
    store = open_store(cfg.forecasts)
    d = doctor(cfg, inits)
    out, n_todo = {}, 0
    for m in models:
        if m not in reg:
            raise KeyError(f"{m!r} is not in the registry; "
                           f"add it with wxfidelity init --model {m} ... or [[registry.add]]")
        files = [(i, k) for i in inits for k in store.members(m, i)]
        name = lambda i, k: f"{m}_{i}_{k}"
        todo = {"stream": sum(not lay.stream_record(m, i, k).exists() for i, k in files),
                "events": sum(not (lay.events_a_files / f"{name(i, k)}.npz").exists() for i, k in files),
                "beta": sum(not (lay.events_b_files / f"{name(i, k)}.npz").exists() for i, k in files if k == "m000"),
                "genesis detect": sum(not (lay.genesis_tracks / f"{name(i, k)}.json").exists() for i, k in files)}
        if reg[m].objective == "distributional":
            todo["ensemble"] = sum(not (lay.ensemble_groups / f"{m}_{i}.npz").exists() for i in inits if len(store.members(m, i)) >= 2)
        out[m] = {"files": len(files), "start_dates_with_files": len({i for i, _ in files}), "to_compute": todo}
        n_todo += todo["stream"]
    raw_all = all(store.members(m, inits[0]) for m in reg.forecasts) if inits else False
    missing = [s for s in blocking(d["next_steps"]) if not bare(s["command"]).startswith("wxfidelity validate")]
    per_file = stage_minutes_per_file(cfg, d["environment"], inits)
    return {"models": out, "start_dates": len(inits), "shared_error_recomputed": raw_all,
            "attribution_recomputed": False, "missing_inputs": missing,
            "download_gb": round(sum(s["download_gb"] for s in missing), 1),
            "minutes_stages": round(n_todo * per_file * 1.3), "device": "gpu" if d["environment"]["gpu"] else "cpu",
            "ready": not missing and all(v["files"] for v in out.values())}


def print_plan(p: dict):
    for m, v in p["models"].items():
        todo = ", ".join(f"{k} {n}" for k, n in v["to_compute"].items() if n) or "nothing (all done)"
        print(f"{m}: {v['files']} forecast files on {v['start_dates_with_files']} of {p['start_dates']} start dates; to compute: {todo}")
    print(f"shared error: {'recomputed (every forecast has raw files)' if p['shared_error_recomputed'] else 'kept from the results folder'}; "
          "attribution: kept")
    if p["missing_inputs"]:
        print(f"missing first (download ~{p['download_gb']:g} GB in total):")
        for s in p["missing_inputs"]:
            print(f"  {s['command']}\n     {s['why']}" + ("  [ask the user first]" if s["needs_confirmation"] else ""))
    print(f"stages: about {p['minutes_stages']} min on the {p['device']}; then the tables (~10 min) and the report card")
    print("ready to run" if p["ready"] else "not ready: make the missing pieces first")


def evaluate(cfg: Config, model: str, run_stages: bool = True, device: str | None = None, report: bool = True, day: int = 5) -> dict:
    from .io.storage import open_store
    from .pipeline import tables
    reg = cfg.registry
    if model not in reg:
        raise KeyError(f"{model!r} is not in the registry; add it with [[registry.add]] in wxfidelity.toml")
    inits = list(reg.inits)
    failures, shared_error = 0, False
    if run_stages:
        from .cyclones import detect
        from .stages import beta, consensus, ensemble, events, stream
        store = open_store(cfg.forecasts)
        if not store.members(model, inits[0]):
            raise FileNotFoundError(f"no forecast files of {model!r} for {inits[0]} at {cfg.forecasts.location(model, inits[0], 'm000')}")
        failures += stream.run(cfg, inits, [model], device=device)
        failures += events.run(cfg, inits, [model], device=device)
        failures += beta.run(cfg, inits, [model])
        if reg[model].objective == "distributional" and len(store.members(model, inits[0])) >= 2:
            failures += ensemble.run(cfg, inits, [model], device=device)
        if all(store.members(m, inits[0]) for m in reg.forecasts):
            failures += consensus.run(cfg, inits, device=device, overwrite=True)
            shared_error = True
        else:
            print("shared error: not recomputed (the other forecasts' raw files are not in the forecast store)")
        failures += detect.run(cfg, inits, [model], device=device)
    tables(cfg, skip=("attribution",))
    out = {"model": model, "failures": failures, "shared_error_recomputed": shared_error}
    if report:
        from .report import write_report
        out["report"] = str(write_report(cfg, model, day=day))
    return out
