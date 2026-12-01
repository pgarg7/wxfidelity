"""Download NOAA CMORPH v1.0 ADJ daily 0.25-degree rainfall, 2024-01-01 .. 2026-05-31.

Each daily file covers 00:00-23:59:59 UTC (`time_bounds`); units are mm/day.
Coverage is 60S-60N. Files are about 0.4 MB. Missing days are recorded, never
filled.

Copied verbatim from the revision's screening/fetch_cmorph.py; only paths (set by configure), imports and the entry point differ.
"""
from __future__ import annotations

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import requests

DEST = None                         # set by configure(): <reference>/cmorph
BASE = ("https://www.ncei.noaa.gov/data/cmorph-high-resolution-global-precipitation-estimates/"
        "access/daily/0.25deg/{y:04d}/{m:02d}/CMORPH_V1.0_ADJ_0.25deg-DLY_00Z_{y:04d}{m:02d}{d:02d}.nc")


def fetch(day: date):
    dst = DEST / f"cmorph_{day:%Y%m%d}.nc"
    if dst.exists() and dst.stat().st_size > 100_000:
        return {"day": str(day), "status": "reused", "bytes": dst.stat().st_size}
    url = BASE.format(y=day.year, m=day.month, d=day.day)
    r = requests.get(url, timeout=(20, 120))
    if r.status_code == 404:
        return {"day": str(day), "status": "missing", "url": url}
    r.raise_for_status()
    tmp = dst.with_suffix(".partial")
    tmp.write_bytes(r.content)
    tmp.replace(dst)
    return {"day": str(day), "status": "ok", "bytes": len(r.content),
            "sha256": hashlib.sha256(r.content).hexdigest(), "url": url}


def main(start=date(2024, 1, 1), end=date(2026, 5, 31)):
    DEST.mkdir(parents=True, exist_ok=True)
    days = [start + timedelta(n) for n in range((end - start).days + 1)]
    with ThreadPoolExecutor(8) as pool:
        recs = list(pool.map(fetch, days))
    (DEST / "cmorph_manifest.json").write_text(json.dumps(recs, indent=0))
    missing = [r["day"] for r in recs if r["status"] == "missing"]
    print(f"{len(recs)} days; missing {len(missing)}: {missing[:10]}")
    return recs


if __name__ == "__main__":
    main()


def configure(cfg):
    global DEST
    DEST = Path(cfg.paths.reference) / "cmorph"
