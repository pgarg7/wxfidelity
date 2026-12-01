"""Shared behaviour of the stages: skip finished outputs, write atomically, log failures and carry on, optional mirror."""
from __future__ import annotations

import datetime as dt
import traceback
from pathlib import Path

from ..config import Config


class Runner:
    def __init__(self, cfg: Config, stage: str):
        self.cfg, self.stage = cfg, stage
        self.log = cfg.layout.logs / stage
        self.failures = 0
        self._mirror = None

    def done(self, path: Path, overwrite: bool = False) -> bool:
        return Path(path).exists() and not overwrite

    def failed(self, name: str, exc: BaseException):
        self.failures += 1
        self.log.mkdir(parents=True, exist_ok=True)
        with open(self.log / "errors.log", "a") as fh:
            fh.write(f"{dt.datetime.now(dt.timezone.utc).isoformat()} {name} {exc!r}\n{traceback.format_exc()}\n")
        print(f"[{self.stage}] {name}: ERROR {exc!r}", flush=True)

    def mirror(self, path: Path):
        """Copy an output to the optional mirror location (settings [mirror] url), keeping its path under results."""
        if not self.cfg.mirror.url:
            return
        if self._mirror is None:
            import fsspec
            self._mirror = fsspec.core.url_to_fs(self.cfg.mirror.url, **self.cfg.mirror.storage_options)[0]
        rel = Path(path).resolve().relative_to(self.cfg.layout.results.resolve())
        self._mirror.put_file(str(path), f"{self.cfg.mirror.url.rstrip('/')}/{rel.as_posix()}")

    def summary(self) -> int:
        if self.failures:
            print(f"[{self.stage}] {self.failures} failure(s); see {self.log / 'errors.log'}")
        return self.failures
