"""Reading and writing stage outputs (npz records and JSON tables), written atomically.

Records are compressed npz files whose array keys use "/" in memory and "__" on disk (npz keys cannot contain "/"),
plus a ``meta`` entry holding a JSON string, exactly as the original analysis wrote them, so stored results can be
read directly. Writes go to a temporary file in a ``.tmp`` folder next to the target and are then renamed, so an
interrupted run never leaves a partial file under a final name (and never one that a glob for ``*.npz`` would match).
"""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

import numpy as np


def _tmp_path(path: Path) -> Path:
    tmpdir = path.parent / ".tmp"
    tmpdir.mkdir(parents=True, exist_ok=True)
    return tmpdir / f"{path.name}.{uuid.uuid4().hex[:8]}"


def load_npz(path: str | Path) -> dict[str, Any]:
    """Arrays of an npz record with "/" keys; ``meta`` (if present) is kept as stored (a 0-d string array)."""
    with np.load(path) as z:
        return {k.replace("__", "/"): z[k] for k in z.files}


def load_meta(record: dict[str, Any]) -> dict:
    m = record.get("meta")
    return json.loads(str(m)) if m is not None else {}


def save_npz(path: str | Path, arrays: dict[str, np.ndarray], meta: dict | None = None, *, meta_default=None) -> Path:
    """Write ``arrays`` (keys with "/") and ``meta`` (JSON-serialisable) to ``path`` atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    payload = {k.replace("/", "__"): v for k, v in arrays.items()}
    if meta is not None:
        payload["meta"] = json.dumps(meta, default=meta_default)
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **payload)
    os.replace(tmp, path)
    return path


def write_text(path: str | Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    tmp.write_text(text)
    os.replace(tmp, path)
    return path


def write_json(path: str | Path, obj: Any, **dumps_kwargs) -> Path:
    """``json.dumps(obj, **dumps_kwargs)`` written atomically (pass the same arguments as the original script so the
    bytes match: e.g. ``indent=1`` or ``default=float``)."""
    return write_text(path, json.dumps(obj, **dumps_kwargs))


def read_json(path: str | Path) -> Any:
    with open(path) as fh:
        return json.load(fh)
