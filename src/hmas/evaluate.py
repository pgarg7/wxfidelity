"""Evaluate one forecast against a cohort: ``hmas evaluate MODEL``.

Add the model to the registry first (``[[registry.add]]`` in hmas.toml: name, label, objective, architecture,
colour, marker) and put its forecast files where ``[forecasts]`` points, for the cohort's start dates. Then:

  1. the per-forecast stages for that model only: stream, events, beta, ensemble (a distributional model with >= 2
     members) and cyclone detection; the cohort's records already in the results folder are reused (for the paper's
     cohort: the deposited reduced diagnostics);
  2. shared error (consensus) only if every forecast's raw files are reachable, since the error Gram matrices need
     all forecasts' fields at once; otherwise the cohort's stored shared-error tables are kept and the report says so;
  3. every table with the model included (aggregate, HMAS and Q, SFS and the Pareto front, genesis scores); the
     attribution of variance is not recomputed, so the cohort's stays as it was;
  4. the report card (``hmas report``).
"""
from __future__ import annotations

from .config import Config


def evaluate(cfg: Config, model: str, run_stages: bool = True, device: str | None = None, report: bool = True, day: int = 5) -> dict:
    from .io.storage import open_store
    from .pipeline import tables
    reg = cfg.registry
    if model not in reg:
        raise KeyError(f"{model!r} is not in the registry; add it with [[registry.add]] in hmas.toml")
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
