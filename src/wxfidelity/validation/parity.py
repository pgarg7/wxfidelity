"""Compare results written by this package with stored results (JSON tables, CSV tables).

A result matches when it has the same structure (keys, list lengths, value types) and every number agrees within
``rtol`` (NaN equals NaN, inf equals inf of the same sign). ``rtol=0`` demands bit-identical numbers; the report also
says whether the files are byte-identical.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Result:
    name: str
    identical_bytes: bool
    ok: bool
    n_numbers: int = 0
    max_rel: float = 0.0
    problems: list = field(default_factory=list)

    def line(self) -> str:
        state = "IDENTICAL" if self.identical_bytes else ("MATCH" if self.ok else "DIFFERS")
        extra = "" if self.identical_bytes else f" ({self.n_numbers} numbers, largest relative difference {self.max_rel:.1e})"
        return f"{state:9s} {self.name}{extra}" + ("".join(f"\n            {p}" for p in self.problems[:5]))


def _num_eq(a: float, b: float, rtol: float) -> tuple[bool, float]:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b), 0.0
    if math.isinf(a) or math.isinf(b):
        return a == b, 0.0
    if a == b:
        return True, 0.0
    rel = abs(a - b) / max(abs(a), abs(b))
    return rel <= rtol, rel


def _walk(a, b, path, res: Result, rtol: float):
    if isinstance(b, dict):
        if not isinstance(a, dict) or list(a) != list(b):
            ka, kb = set(a) if isinstance(a, dict) else set(), set(b)
            res.problems.append(f"{path}: keys differ (missing {sorted(kb - ka)[:4]}, extra {sorted(ka - kb)[:4]})"); res.ok = False
            for k in kb & ka:
                _walk(a[k], b[k], f"{path}/{k}", res, rtol)
            return
        for k in b:
            _walk(a[k], b[k], f"{path}/{k}", res, rtol)
    elif isinstance(b, list):
        if not isinstance(a, list) or len(a) != len(b):
            res.problems.append(f"{path}: list length {len(a) if isinstance(a, list) else type(a).__name__} vs {len(b)}"); res.ok = False
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _walk(x, y, f"{path}[{i}]", res, rtol)
    elif isinstance(b, (int, float)) and not isinstance(b, bool) and isinstance(a, (int, float)) and not isinstance(a, bool):
        res.n_numbers += 1
        eq, rel = _num_eq(float(a), float(b), rtol)
        res.max_rel = max(res.max_rel, rel)
        if not eq:
            res.ok = False
            if len(res.problems) < 20:
                res.problems.append(f"{path}: {a!r} vs stored {b!r}")
    elif a != b:
        res.ok = False
        if len(res.problems) < 20:
            res.problems.append(f"{path}: {a!r} vs stored {b!r}")


def _load_json(p: Path):
    return json.loads(p.read_text().replace("NaN", "NaN"), parse_constant=lambda c: float(c.replace("Infinity", "inf")))


def compare_json(new: str | Path, stored: str | Path, rtol: float = 0.0) -> Result:
    new, stored = Path(new), Path(stored)
    res = Result(new.name, new.read_bytes() == stored.read_bytes(), True)
    if not res.identical_bytes:
        _walk(_load_json(new), _load_json(stored), "", res, rtol)
    return res


def compare_csv(new: str | Path, stored: str | Path, rtol: float = 0.0) -> Result:
    new, stored = Path(new), Path(stored)
    res = Result(new.name, new.read_bytes() == stored.read_bytes(), True)
    if not res.identical_bytes:
        conv = lambda s: float(s) if _is_number(s) else s
        rows = lambda p: [[conv(c) for c in r] for r in csv.reader(open(p, newline=""))]
        _walk(rows(new), rows(stored), "", res, rtol)
    return res


def _is_number(s: str) -> bool:
    try:
        float(s); return True
    except ValueError:
        return False


def compare_tree(new_dir: str | Path, stored_dir: str | Path, names=None, rtol: float = 0.0) -> list[Result]:
    """Compare every *.json and *.csv of stored_dir (or the given relative names) with the same file under new_dir."""
    new_dir, stored_dir = Path(new_dir), Path(stored_dir)
    names = names or sorted(str(p.relative_to(stored_dir)) for p in stored_dir.rglob("*") if p.suffix in (".json", ".csv"))
    out = []
    for n in names:
        a, b = new_dir / n, stored_dir / n
        if not a.exists():
            out.append(Result(n, False, False, problems=["not written by this package"])); continue
        r = (compare_json if b.suffix == ".json" else compare_csv)(a, b, rtol)
        r.name = n
        out.append(r)
    return out
