"""Run the analysis in dependency order: the per-forecast stages, then every table."""
from __future__ import annotations

from .config import Config

TABLE_STEPS = ("aggregate", "composite", "attribution", "sfs", "genesis")


def tables(cfg: Config, skip=()) -> None:
    """Every table from the per-file records: aggregate (all steps), HMAS and Q, attribution, SFS (the paper's eight
    files), and the genesis scores with their sensitivity settings (if there are cyclone tracks)."""
    from .aggregate import STEPS
    from .attribution import attribution
    from .composite import activity_rank, hmas_tables
    from .cyclones import run_sensitivity
    from .sfs import sfs_all
    import warnings
    import numpy as np
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        # empty slices and 0/0 give NaN for scores a cohort cannot have (e.g. one ensemble, no rain): expected, not errors
        warnings.simplefilter("ignore", RuntimeWarning)
        _tables(cfg, skip, STEPS, attribution, activity_rank, hmas_tables, run_sensitivity, sfs_all)


def _tables(cfg, skip, STEPS, attribution, activity_rank, hmas_tables, run_sensitivity, sfs_all):
    if "aggregate" not in skip:
        for name, step in STEPS.items():
            if name not in skip:
                step(cfg)
    if "composite" not in skip:
        hmas_tables(cfg); activity_rank(cfg)
    if "attribution" not in skip:
        attribution(cfg)
    if "sfs" not in skip:
        sfs_all(cfg)
    if "genesis" not in skip and cfg.layout.genesis_tracks.is_dir() and cfg.paths.reference.joinpath("ibtracs.csv").exists():
        run_sensitivity(cfg)


def run(cfg: Config, models=None, inits=None, device: str | None = None, consensus: bool = True, skip_tables=()) -> int:
    """Every per-forecast stage for the given forecasts (default: all), then every table; returns the number of failures."""
    from .cyclones import detect
    from .stages import beta, ensemble, events, maps, stream
    from .stages import consensus as cons
    inits = list(inits or cfg.registry.inits)
    reg = cfg.registry
    n = stream.run(cfg, inits, models, device=device)
    n += events.run(cfg, inits, models, device=device)
    n += beta.run(cfg, inits, models)
    n += ensemble.run(cfg, inits, [m for m in (models or reg.distributional) if m in reg.distributional], device=device)
    if consensus:
        n += cons.run(cfg, inits, device=device)
    if reg.temperature_cases:
        maps.run(cfg)
    n += detect.run(cfg, inits, models, device=device)
    tables(cfg, skip=skip_tables)
    return n
