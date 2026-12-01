"""Run the analysis in dependency order: the per-forecast stages, then every table."""
from __future__ import annotations

import contextlib

from .config import Config

TABLE_STEPS = ("aggregate", "composite", "attribution", "sfs", "theory", "genesis")


@contextlib.contextmanager
def expected_nans():
    """Empty slices and 0/0 give NaN for scores a cohort cannot have (one ensemble, no rain, a pair class without
    pairs): expected, not errors, so the numerical warnings they raise are not shown."""
    import warnings
    import numpy as np
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def tables(cfg: Config, skip=()) -> None:
    """Every table from the per-file records: aggregate (all steps), HMAS and Q, attribution, SFS (the paper's eight
    files), the tests of the theory without a fitted parameter with the HMAS reference values (if the cohort has an
    ensemble), and the genesis scores with their sensitivity settings (if there are cyclone tracks)."""
    from .aggregate import STEPS
    from .attribution import attribution
    from .composite import activity_rank, hmas_tables
    from .cyclones import run_sensitivity
    from .sfs import sfs_all
    with expected_nans():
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
    if "theory" not in skip:
        from .aggregate import ensmean_tables
        from .composite import hmas_reference
        from .theory_tests import theory_tests
        theory_tests(cfg); hmas_reference(cfg); ensmean_tables(cfg)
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
