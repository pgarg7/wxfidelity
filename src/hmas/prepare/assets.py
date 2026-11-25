"""Download the figure assets: Liberation Sans (SIL Open Font License) and Natural Earth layers (public domain).

Versions are pinned so every user draws with the same files: Liberation fonts 2.1.5 and Natural Earth 5.1.2.
"""
from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path

LIBERATION_URL = "https://github.com/liberationfonts/liberation-fonts/files/7261482/liberation-fonts-ttf-2.1.5.tar.gz"
NATURAL_EARTH_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/{name}.geojson"
NATURAL_EARTH_LAYERS = ("ne_50m_coastline", "ne_50m_admin_0_boundary_lines_land", "ne_10m_admin_1_states_provinces_lines", "ne_50m_lakes")


def _get(url: str) -> bytes:
    import requests
    r = requests.get(url, timeout=(20, 300))
    r.raise_for_status()
    return r.content


def fonts(dest: str | Path) -> list[Path]:
    """Liberation Sans regular, bold, italic and bold italic (TTF) into dest."""
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
    out = []
    with tarfile.open(fileobj=io.BytesIO(_get(LIBERATION_URL)), mode="r:gz") as tf:
        for m in tf.getmembers():
            name = Path(m.name).name
            if m.isfile() and name.startswith("LiberationSans-") and name.endswith(".ttf"):
                p = dest / name; p.write_bytes(tf.extractfile(m).read()); out.append(p)
    print(f"{len(out)} Liberation Sans files -> {dest}")
    return out


def natural_earth(dest: str | Path) -> list[Path]:
    """The four GeoJSON layers drawn on the event maps (Supp. Fig. S16) into dest."""
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
    out = []
    for name in NATURAL_EARTH_LAYERS:
        b = _get(NATURAL_EARTH_URL.format(name=name))
        p = dest / f"{name}.geojson"; p.write_bytes(b); out.append(p)
        print(f"{name}: {len(b) / 1e6:.1f} MB, sha256 {hashlib.sha256(b).hexdigest()[:12]}")
    return out


IBTRACS_URL = ("https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
               "v04r01/access/csv/ibtracs.since1980.list.v04r01.csv")


def ibtracs(dest: str | Path) -> Path:
    """The IBTrACS v04r01 since-1980 CSV (NOAA NCEI, ~145 MB) as <reference>/ibtracs.csv (cyclones, date selection)."""
    import os
    dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True)
    data = _get(IBTRACS_URL)
    if not data.startswith(b"SID,"):
        raise ValueError(f"{IBTRACS_URL} did not return the IBTrACS CSV")
    tmp = dest.with_name(dest.name + ".partial"); tmp.write_bytes(data); os.replace(tmp, dest)
    print(f"IBTrACS ({len(data) / 1e6:.0f} MB, sha256 {hashlib.sha256(data).hexdigest()[:16]}...) -> {dest}")
    return dest
