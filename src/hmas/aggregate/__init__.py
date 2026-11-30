"""Aggregation of the per-file stage records into the JSON tables of the paper (numpy only)."""
from .beta import beta_tables
from .consensus import consensus_tables
from .ensemble import ensemble_tables
from .ensmean import ensmean_tables
from .events import event_tables
from .extra import case_tables, ke_spectra, skill_daily
from .model import model_tables
from .per_date import per_date_tables
from .record import record_tables
from .shared_error import shared_error
from .spectra_curves import era5_spectra, skill_curves

# Order in which the tables are built (later ones read earlier ones only through files on disk).
STEPS = {
    "model": model_tables, "era5-spectra": era5_spectra, "skill-curves": skill_curves, "events": event_tables,
    "beta": beta_tables, "ensemble": ensemble_tables, "consensus": consensus_tables, "skill-daily": skill_daily,
    "cases": case_tables, "ke-spectra": ke_spectra, "per-date": per_date_tables, "shared-error": shared_error,
    "record": record_tables,
}

__all__ = ["STEPS", "beta_tables", "case_tables", "consensus_tables", "ensemble_tables", "ensmean_tables", "era5_spectra",
           "event_tables", "ke_spectra", "model_tables", "per_date_tables", "record_tables", "shared_error", "skill_curves",
           "skill_daily"]
