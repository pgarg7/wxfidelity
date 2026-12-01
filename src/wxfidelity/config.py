"""Settings: where the data are, where results go, and the numerical options.

Settings come from the packaged defaults (``data/defaults.toml``) with one user file merged over them. The user file
is the first that exists of: the ``path`` argument (``wxfidelity --config``), ``$WXFIDELITY_CONFIG``,
``./wxfidelity.toml``. It only needs the keys it changes; an unknown key is an error (to catch typos). Values may refer
to other path settings as ``${paths.<key>}``; ``~`` and environment variables (``$HOME``) are expanded. Relative paths
are relative to the working folder.

Example ``wxfidelity.toml``::

    [paths]
    results = "/data/wxfidelity/results"
    reference = "/data/wxfidelity/ref"
    era5 = "/data/wxfidelity/era5"

    [forecasts]
    url = "s3://my-bucket/forecasts"
    storage_options = {profile = "my-profile"}
"""
from __future__ import annotations

import copy
import os
import re
import tomllib
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from .io.layout import Layout
from .registry import Registry, load_registry

CONFIG_ENV = "WXFIDELITY_CONFIG"
CONFIG_FILE = "wxfidelity.toml"
_REF = re.compile(r"\$\{(paths)\.(\w+)\}")


@dataclass(frozen=True)
class Paths:
    results: Path
    reference: Path
    era5: Path
    fonts: Path | None = None
    natural_earth: Path | None = None


@dataclass(frozen=True)
class Forecasts:
    url: str
    template: str
    storage_options: dict = field(default_factory=dict)
    max_concurrency: int = 16
    overrides: dict = field(default_factory=dict)

    def url_for(self, model: str) -> str:
        return self.overrides.get(model, {}).get("url", self.url)

    def template_for(self, model: str) -> str:
        return self.overrides.get(model, {}).get("template", self.template)

    def location(self, model: str, init: str, member: str) -> str:
        return f"{self.url_for(model).rstrip('/')}/{self.template_for(model).format(model=model, init=init, member=member)}"


@dataclass(frozen=True)
class ERA5Files:
    verification: str
    tc_surface: str
    balance: str
    climatology: str


@dataclass(frozen=True)
class Mirror:
    url: str = ""
    storage_options: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Numerics:
    device: str = "cuda"
    sht_dtype: str = "float32"
    thermal_wind_temperature: str = "T"
    bootstrap_resamples: int = 2000
    bootstrap_block: int = 3
    bootstrap_seed: int = 20261023
    attribution_permutations: int = 20000
    attribution_seed: int = 20261028

    def __post_init__(self):
        if self.sht_dtype not in ("float32", "float64"):
            raise ValueError("numerics.sht_dtype must be 'float32' or 'float64'")
        if self.thermal_wind_temperature not in ("T", "Tv"):
            raise ValueError("numerics.thermal_wind_temperature must be 'T' or 'Tv'")

    @property
    def is_paper_default(self) -> bool:
        """True when the per-file outputs are those of the paper (results of other settings must not be mixed in)."""
        return self.sht_dtype == "float32" and self.thermal_wind_temperature == "T"


@dataclass(frozen=True)
class Composite:
    ees_day: int = 5
    thermal_wind_at_hmas_day: bool = True
    thermal_wind_snapshot_h: int = 120


@dataclass(frozen=True)
class Config:
    paths: Paths
    forecasts: Forecasts
    era5: ERA5Files
    mirror: Mirror
    numerics: Numerics
    composite: Composite
    registry: Registry
    sources: tuple[str, ...] = ()
    added: tuple[str, ...] = ()                    # forecasts added with [[registry.add]] (the user's own models)

    @property
    def layout(self) -> Layout:
        return Layout(self.paths.results)


# ---------------------------------------------------------------------------------------------- loading
def _defaults() -> dict:
    return tomllib.loads(resources.files("wxfidelity.data").joinpath("defaults.toml").read_text())


def _merge(base: dict, over: dict, where: str = "") -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k not in base:
            raise ValueError(f"unknown setting {where}{k!r} (known: {', '.join(sorted(base))})")
        if isinstance(base[k], dict) and isinstance(v, dict) and k not in ("storage_options", "overrides"):
            out[k] = _merge(base[k], v, f"{where}{k}.")
        else:
            out[k] = v
    return out


def _expand(d: dict) -> dict:
    paths = d["paths"]

    def sub(s: str) -> str:
        for _ in range(5):                                   # allow a few levels of ${paths.x} references
            s2 = _REF.sub(lambda m: str(paths[m.group(2)]), s)
            if s2 == s:
                break
            s = s2
        return os.path.expanduser(os.path.expandvars(s))

    def walk(x):
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, str):
            return sub(x)
        return x

    d = copy.deepcopy(d)
    d["paths"] = walk(d["paths"])
    paths = d["paths"]                                       # later sections refer to the expanded paths
    return {k: (v if k == "paths" else walk(v)) for k, v in d.items()}


def find_config_file(path: str | Path | None = None) -> Path | None:
    if path is not None:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"configuration file not found: {p}")
        return p
    if os.environ.get(CONFIG_ENV):
        return find_config_file(os.environ[CONFIG_ENV])
    p = Path.cwd() / CONFIG_FILE
    return p if p.is_file() else None


def load_config(path: str | Path | None = None, overrides: dict | None = None, *, search: bool = True) -> Config:
    """Packaged defaults, merged with the user file (see module docstring) and then ``overrides`` (a nested dict).
    With ``search=False`` only an explicit ``path`` is read ($WXFIDELITY_CONFIG and ./wxfidelity.toml are ignored)."""
    d, sources = _defaults(), ["defaults"]
    f = find_config_file(path) if (search or path is not None) else None
    if f is not None:
        d = _merge(d, tomllib.loads(f.read_text())); sources.append(str(f))
    if overrides:
        d = _merge(d, overrides); sources.append("overrides")
    d = _expand(d)
    p = d["paths"]
    opt = lambda s: Path(s) if s else None
    registry = load_registry(d["registry"]["file"] or None)
    if d["registry"].get("add"):
        registry = registry.with_models(d["registry"]["add"])
    return Config(
        paths=Paths(results=Path(p["results"]), reference=Path(p["reference"]), era5=Path(p["era5"]),
                    fonts=opt(p["fonts"]), natural_earth=opt(p["natural_earth"])),
        forecasts=Forecasts(**d["forecasts"]),
        era5=ERA5Files(**d["era5"]),
        mirror=Mirror(**d["mirror"]),
        numerics=Numerics(**d["numerics"]),
        composite=Composite(**d["composite"]),
        registry=registry,
        sources=tuple(sources),
        added=tuple(m["name"] for m in d["registry"].get("add") or []),
    )


def config_from_dict(d: dict[str, Any]) -> Config:
    """A configuration from a nested dict merged over the defaults (no file lookup); handy in scripts and tests."""
    return load_config(overrides=d or None, search=False)
