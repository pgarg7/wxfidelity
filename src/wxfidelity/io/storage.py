"""Where forecast files come from: a local folder (default) or any fsspec URL (s3://, gs://, https://, with the
[remote] extra). File names follow ``forecasts.template`` ({model}, {init}, {member}); members are discovered by
listing, never guessed.

``ArrayForecastStore`` holds forecasts already in memory (``ForecastFields``), for users who produce fields directly.
"""
from __future__ import annotations

import abc
import glob as _glob
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import Forecasts


@dataclass
class ForecastFields:
    """One forecast in memory, as read from its netCDF file.

    fields: {var: (lead, lat, lon)} on the file's own latitudes; snapshots: {var: {lead_h: (lat, lon)}} at the balance
    snapshot leads (u850, v850, z850, t500, t600, t700, q500, q600, q850); lat/lon as in the file."""
    lead_hours: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    fields: dict
    snapshots: dict = field(default_factory=dict)
    prediction_object: str = ""
    seed: int = -1
    precipitation: dict = field(default_factory=dict)


class ForecastStore(abc.ABC):
    """Lists the members of a forecast and returns each member's file (a local path or the file's bytes)."""

    @abc.abstractmethod
    def members(self, model: str, init: str) -> list[str]: ...

    @abc.abstractmethod
    def read(self, model: str, init: str, member: str):
        """Path, bytes or ForecastFields."""

    def jobs(self, init: str, models: list[str]) -> list[tuple[str, str]]:
        return sorted((m, mem) for m in models for mem in self.members(m, init))


def _member_regex(template: str, model: str, init: str) -> re.Pattern:
    parts = template.split("{member}")
    esc = [re.escape(p.format(model=model, init=init)) for p in parts]
    return re.compile("(m\\d+)".join(esc) + "$")


class LocalForecastStore(ForecastStore):
    def __init__(self, cfg: Forecasts):
        self.cfg = cfg

    def _pattern(self, model, init):
        return f"{self.cfg.url_for(model).rstrip('/')}/{self.cfg.template_for(model)}"

    def members(self, model, init):
        pat = self._pattern(model, init)
        rx = _member_regex(pat, model, init)
        found = _glob.glob(pat.format(model=model, init=init, member="m*"))
        return sorted(m.group(1) for f in found if (m := rx.search(f)))

    def read(self, model, init, member):
        return Path(self.cfg.location(model, init, member))


class FsspecForecastStore(ForecastStore):
    """Remote files through fsspec; each file is read into memory once (as the original streaming did)."""

    def __init__(self, cfg: Forecasts):
        import fsspec
        self.cfg = cfg
        self.fs, _ = fsspec.core.url_to_fs(cfg.url, **cfg.storage_options)

    def members(self, model, init):
        pat = f"{self.cfg.url_for(model).rstrip('/')}/{self.cfg.template_for(model)}"
        rx = _member_regex(pat.split("://", 1)[-1], model, init)
        found = self.fs.glob(pat.format(model=model, init=init, member="m*"))
        return sorted(m.group(1) for f in found if (m := rx.search(f)))

    def read(self, model, init, member):
        return self.fs.cat_file(self.cfg.location(model, init, member))


class ArrayForecastStore(ForecastStore):
    """Forecasts held in memory: ``data[model][init][member] = ForecastFields``."""

    def __init__(self, data: dict):
        self.data = data

    def members(self, model, init):
        return sorted(self.data.get(model, {}).get(init, {}))

    def read(self, model, init, member):
        return self.data[model][init][member]


def open_store(cfg: Forecasts) -> ForecastStore:
    return FsspecForecastStore(cfg) if "://" in cfg.url and not cfg.url.startswith("file://") else LocalForecastStore(cfg)
