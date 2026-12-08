"""The cohort registry: forecasts, start dates, matched pairs and cases (packaged ``data/paper.toml``).

Everything that the original analysis scripts repeated as module-level lists (model lists, objective and architecture
families, labels, colours, the 30 start dates, the six temperature cases) is read from one place. The order of the
models in the registry is the row order of every table and the legend order of every figure.
"""
from __future__ import annotations

import dataclasses
import re
import tomllib
from dataclasses import dataclass, field
from functools import cached_property
from importlib import resources
from pathlib import Path
from typing import Any

OBJECTIVES = ("point", "distributional", "nwp")
_MEAN_NAME = re.compile(r"^(?P<base>[A-Za-z0-9]+?)mean(?P<size>[0-9]+)$")


@dataclass(frozen=True)
class Model:
    name: str
    label: str
    objective: str                  # "point" | "distributional" | "nwp"
    architecture: str = ""          # attribution family: graph | transformer | spherical | latent ("" for NWP)
    description: str = ""
    color: str = "#444444"
    marker: str = "o"
    filled: bool = True
    training_period: tuple[int, int] | None = None     # first and last year of the training data (the out-of-record test)

    @property
    def family(self) -> str:
        """Objective family as written in the result tables ("point", "distributional", "nwp")."""
        return self.objective


@dataclass(frozen=True)
class Registry:
    models: tuple[Model, ...]
    days: tuple[int, ...] = (1, 3, 5, 7, 10, 15)
    hmas_days: tuple[int, ...] = (3, 5, 15)
    inits: tuple[str, ...] = ()
    pairs: tuple[tuple[str, str], ...] = ()
    temperature_cases: tuple[tuple[str, str, str], ...] = ()
    target_storms: tuple[tuple[str, str], ...] = ()
    extra: dict = field(default_factory=dict, compare=False)

    # ----------------------------------------------------------------- lists used throughout the analysis
    @cached_property
    def by_name(self) -> dict[str, Model]:
        return {m.name: m for m in self.models}

    @property
    def point(self) -> list[str]:
        return [m.name for m in self.models if m.objective == "point"]

    @property
    def distributional(self) -> list[str]:
        return [m.name for m in self.models if m.objective == "distributional"]

    @property
    def nwp(self) -> list[str]:
        return [m.name for m in self.models if m.objective == "nwp"]

    @property
    def ai(self) -> list[str]:
        """The AI forecasts: point-estimate then distributional, in registry order."""
        return self.point + self.distributional

    @property
    def forecasts(self) -> list[str]:
        """All forecasts in table order: point-estimate, distributional, NWP."""
        return self.ai + self.nwp

    @property
    def family(self) -> dict[str, str]:
        return {m.name: m.objective for m in self.models}

    @property
    def architecture(self) -> dict[str, str]:
        return {m.name: m.architecture for m in self.models if m.architecture}

    @property
    def labels(self) -> dict[str, str]:
        return {m.name: m.label for m in self.models} | {"era5": "ERA5"}

    def ensemble_mean(self, name: str) -> tuple[str, int] | None:
        """(model, M) if ``name`` is '<distributional model of this registry>mean<M>' with M >= 2: the forecast that is the
        mean of the members m000 .. m(M-1) of that model (``wxfidelity ensemble-mean``). None for any other name."""
        m = _MEAN_NAME.match(name)
        if not m:
            return None
        base, size = m["base"], int(m["size"])
        return (base, size) if base in self.distributional and size >= 2 else None

    @cached_property
    def training_period(self) -> dict[str, tuple[int, int]]:
        """{model: (first year, last year)} of the training data, for the models that give one."""
        return {m.name: m.training_period for m in self.models if m.training_period}

    @property
    def ensemble_means(self) -> dict[str, tuple[str, int]]:
        """{name: (model, M)} for the forecasts of the registry that are ensemble means."""
        return {n: p for n in self.forecasts if (p := self.ensemble_mean(n))}

    def with_models(self, models) -> "Registry":
        """A copy with forecasts added (dicts with the Model fields or Model objects), in the given order."""
        import dataclasses
        new = []
        for m in models:
            m = _checked(m if isinstance(m, Model) else Model(**m))
            if m.name in self or any(x.name == m.name for x in new):
                raise ValueError(f"model {m.name!r} is already in the registry")
            new.append(m)
        return dataclasses.replace(self, models=self.models + tuple(new))

    def __getitem__(self, name: str) -> Model:
        return self.by_name[name]

    def __contains__(self, name: str) -> bool:
        return name in self.by_name


def _checked(m: Model) -> Model:
    if m.objective not in OBJECTIVES:
        raise ValueError(f"model {m.name!r}: objective must be one of {OBJECTIVES}")
    if not m.name or "_" in m.name or "/" in m.name or m.name == "era5":
        raise ValueError(f"model name {m.name!r}: use letters and digits only (no '_' or '/'; file names are "
                         "{model}_{init}_{member}), and not 'era5'")
    if m.training_period is not None:
        tp = tuple(int(y) for y in m.training_period)
        if len(tp) != 2 or tp[0] > tp[1]:
            raise ValueError(f"model {m.name!r}: training_period must be [first year, last year]")
        m = dataclasses.replace(m, training_period=tp)
    return m


def _from_mapping(d: dict[str, Any]) -> Registry:
    models = [_checked(Model(**m)) for m in d.get("models", [])]
    names = [m.name for m in models]
    if len(set(names)) != len(names):
        raise ValueError("duplicate model names in the registry")
    cohort, cases = d.get("cohort", {}), d.get("cases", {})
    known = {"models", "cohort", "pairs", "cases"}
    return Registry(
        models=tuple(models),
        days=tuple(cohort.get("days", (1, 3, 5, 7, 10, 15))),
        hmas_days=tuple(cohort.get("hmas_days", (3, 5, 15))),
        inits=tuple(cohort.get("inits", ())),
        pairs=tuple(tuple(p) for p in d.get("pairs", {}).get("matched", ())),
        temperature_cases=tuple(tuple(c) for c in cases.get("temperature", ())),
        target_storms=tuple(tuple(c) for c in cases.get("target_storms", ())),
        extra={k: v for k, v in d.items() if k not in known},
    )


def load_registry(path: str | Path | None = None) -> Registry:
    """Read a registry TOML file; with no path, the packaged registry of the paper's cohort."""
    if path is None:
        text = resources.files("wxfidelity.data").joinpath("paper.toml").read_text()
    else:
        text = Path(path).read_text()
    return _from_mapping(tomllib.loads(text))


PAPER = load_registry()
