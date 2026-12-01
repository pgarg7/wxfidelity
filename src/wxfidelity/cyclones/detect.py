"""Cyclone genesis detection and tracking (genesis protocol Steps 1-2; TempestExtremes-like) -> genesis_a/tracks/.

Step 1, per 6-hourly MSLP field: candidate minima of 5 x 5-cell boxes within |lat| <= 50, processed deepest first; a
node is kept if it is the minimum within 6 degrees great-circle distance (and no deeper kept node lies within 6
degrees) and has a closed contour (MSLP rises by >= 200 Pa on the 5.0-5.5 degree ring). Each node records the
maximum 10 m wind within 2 degrees and the land fraction within 1 degree. The warm-core test is not applied.
Step 2, stitching: greedy nearest-neighbour linking within 8 degrees per 6 h, gaps up to 24 h; a track is kept if it
lasts >= 54 h and has >= 10 nodes with wind >= 10 m/s, >= 10 nodes with |lat| <= 50 and >= 10 nodes over sea (land
fraction < 0.5); tracks still running at the end of the window (>= 216 h) need only the counts they can reach.
Needs the [stages] extra (the box minima use torch).
"""
from __future__ import annotations

import json
import time

import netCDF4 as nc
import numpy as np
import torch
import torch.nn.functional as F

from ..config import Config
from ..constants import LAT, LON, NLON
from ..io.results import write_text
from ..io.storage import open_store
from ..sphere.grid import to_721
from .geometry import gcd_deg

MERGE_DEG = 6.0         # local-minimum radius (DetectNodes --mergedist)
CC_DEG = 5.5            # closed-contour radius
CC_DPA = 200.0          # closed-contour pressure rise (Pa)
WIND_DEG = 2.0          # radius for the node wind maximum
LAND_DEG = 1.0          # radius for the node land fraction
LAT_BAND = 50.0
RANGE_DEG = 8.0         # StitchNodes --range (per 6 h)
MAXGAP_H = 24
MINTIME_H = 54
WIND_MIN = 10.0
NODES_MIN = 10
MAX_LEAD = 240


def _local_min_candidates(msl_t: torch.Tensor) -> np.ndarray:
    """Grid points that are the minimum of a 5 x 5-cell box (fast pre-filter; the exact 6-degree test follows)."""
    x = msl_t[None, None]
    k = 5                                     # 5 x 5 cells = 1.25 degrees
    xp = F.pad(x, (k // 2, k // 2, 0, 0), mode="circular")
    xp = F.pad(xp, (0, 0, k // 2, k // 2), mode="replicate")
    mn = -F.max_pool2d(-xp, kernel_size=k, stride=1)
    is_min = (x <= mn)[0, 0].cpu().numpy()
    band = (np.abs(LAT) <= LAT_BAND)[:, None]
    return np.argwhere(is_min & band)


_STENCIL = {}


def _stencil(i: int):
    """Great-circle distance (deg) from grid row i, column 0, to every cell in rows within MERGE_DEG + 0.5 degrees and
    columns within the matching longitude half-width (depends on the row only; cached)."""
    if i not in _STENCIL:
        la = LAT[i]
        rows = np.where(np.abs(LAT - la) <= MERGE_DEG + 0.5)[0]
        coslat = max(np.cos(np.deg2rad(min(abs(LAT[rows]).max(), 89.75))), 1e-3)
        half = int(min(np.ceil((MERGE_DEG + 0.5) / (0.25 * coslat)), NLON // 2))
        dj = np.arange(-half, half + 1)
        d = gcd_deg(la, 0.0, LAT[rows][:, None], (dj * 0.25)[None, :])
        _STENCIL[i] = (rows, dj, d)
    return _STENCIL[i]


def detect_nodes(msl: np.ndarray, u: np.ndarray, v: np.ndarray, dev: str, lsm: np.ndarray) -> list[dict]:
    """Step 1 for one 6-hourly field (MSLP in Pa, 10 m wind, land-sea mask on the 721 x 1440 grid)."""
    nodes = []
    cand = _local_min_candidates(torch.as_tensor(msl, device=dev))
    if len(cand) == 0:
        return nodes
    vals = msl[cand[:, 0], cand[:, 1]]
    order = np.argsort(vals)
    kept_lat, kept_lon = [], []
    spd = np.hypot(u, v)
    for idx in order:
        i, j = cand[idx]
        la, lo, p = LAT[i], LON[j], msl[i, j]
        if kept_lat and (gcd_deg(la, lo, np.array(kept_lat), np.array(kept_lon)) < MERGE_DEG).any():
            continue                                    # a deeper minimum within 6 degrees already exists
        rows, dj, d = _stencil(i)
        cols = (j + dj) % NLON
        sub = msl[np.ix_(rows, cols)]
        if sub[d <= MERGE_DEG].min() < p:              # not the minimum within 6 degrees GCD
            continue
        ring = (d >= CC_DEG - 0.5) & (d <= CC_DEG)
        if not ring.any() or sub[ring].min() - p < CC_DPA:
            continue
        kept_lat.append(la); kept_lon.append(lo)
        wmask = d <= WIND_DEG; lmask = d <= LAND_DEG
        nodes.append({"lat": float(la), "lon": float(lo), "msl_hPa": float(p) / 100.0,
                      "wind": float(spd[np.ix_(rows, cols)][wmask].max()), "land": float(lsm[np.ix_(rows, cols)][lmask].mean())})
    return nodes


def stitch(nodes_by_lead: dict[int, list[dict]]) -> list[dict]:
    """Step 2: nearest-neighbour linking with range 8 deg / 6 h and gaps up to 24 h; then the track thresholds."""
    leads = sorted(nodes_by_lead)
    tracks: list[dict] = []
    active: list[dict] = []
    for h in leads:
        avail = list(range(len(nodes_by_lead[h])))
        pairs = []
        for ti, tr in enumerate(active):
            last = tr["nodes"][-1]
            dh = h - last["lead"]
            if dh > MAXGAP_H:
                continue
            for ni in avail:
                n = nodes_by_lead[h][ni]
                dist = gcd_deg(last["lat"], last["lon"], n["lat"], n["lon"])
                if dist <= RANGE_DEG * dh / 6.0:
                    pairs.append((dist, ti, ni))
        used_t, used_n = set(), set()
        for dist, ti, ni in sorted(pairs):
            if ti in used_t or ni in used_n:
                continue
            active[ti]["nodes"].append(dict(nodes_by_lead[h][ni], lead=h)); used_t.add(ti); used_n.add(ni)
        for ni in avail:
            if ni not in used_n:
                t = {"nodes": [dict(nodes_by_lead[h][ni], lead=h)]}
                active.append(t); tracks.append(t)
        active = [t for t in active if h - t["nodes"][-1]["lead"] < MAXGAP_H or t["nodes"][-1]["lead"] == h]
    out = []
    for t in tracks:
        n = t["nodes"]
        dur = n[-1]["lead"] - n[0]["lead"]
        truncated = n[-1]["lead"] >= MAX_LEAD - MAXGAP_H
        need = NODES_MIN
        if truncated:                       # allowed if the counts available are met (protocol Step 2)
            need = min(NODES_MIN, len(n))
        ok_wind = sum(x["wind"] >= WIND_MIN for x in n) >= need
        ok_lat = sum(abs(x["lat"]) <= LAT_BAND for x in n) >= need
        ok_sea = sum(x["land"] < 0.5 for x in n) >= need
        ok_time = dur >= MINTIME_H or (truncated and len(n) >= 3 and ok_wind)
        if ok_time and ok_wind and ok_lat and ok_sea:
            out.append({"start_lead": n[0]["lead"], "end_lead": n[-1]["lead"], "truncated": truncated,
                        "min_msl_hPa": min(x["msl_hPa"] for x in n), "max_wind": max(x["wind"] for x in n), "nodes": n})
    return out


def read_fields(source):
    """msl, u10m, v10m up to 240 h (float64, 721-row grid) from a forecast file (path or bytes), or a dict as is."""
    if isinstance(source, dict):
        return source
    ds = nc.Dataset("mem.nc", memory=bytes(source)) if isinstance(source, (bytes, bytearray, memoryview)) else nc.Dataset(str(source))
    with ds as d:
        leads = np.array(d["lead_hours"][:], dtype=int)
        n = int(np.sum(leads <= MAX_LEAD))
        lat = np.array(d["latitude"][:], float)
        f = {v: to_721(np.array(d[v][:n], dtype=np.float64), lat) for v in ("msl", "u10m", "v10m")}
    f["leads"] = leads[:n]
    return f


def analyse(source, dev, lsm):
    f = read_fields(source)
    leads = f["leads"]
    nodes = {}
    for i, h in enumerate(leads):
        msl = f["msl"][i].copy()
        if np.isnan(msl[-1]).any():
            msl[-1] = np.nanmean(msl[-2])
        nodes[int(h)] = detect_nodes(msl, np.nan_to_num(f["u10m"][i]), np.nan_to_num(f["v10m"][i]), dev, lsm)
    return {"n_nodes": {h: len(v) for h, v in nodes.items()}, "tracks": stitch(nodes)}


def era5_fields(cfg: Config, init):
    with nc.Dataset(cfg.era5.tc_surface.format(init=init)) as d:
        leads = np.array(d["lead_hours"][:], dtype=int); n = int(np.sum(leads <= MAX_LEAD))
        f = {v: np.array(d[v][:n], dtype=np.float64) for v in ("msl", "u10m", "v10m")}
    f["leads"] = leads[:n]
    return f


def load_lsm(cfg: Config) -> np.ndarray:
    with nc.Dataset(cfg.paths.reference / "era5_static.nc") as d:
        return np.array(d["lsm"][:], dtype=np.float32)


def run(cfg: Config, inits, models=None, members: str = "all", device: str | None = None, era5_only=False,
        store=None, overwrite=False) -> int:
    from ..stages._runner import Runner
    models = models or cfg.registry.forecasts
    dev = device or cfg.numerics.device
    lsm = load_lsm(cfg)
    runner = Runner(cfg, "genesis")
    out_dir = cfg.layout.genesis_tracks
    store = None if era5_only else (store or open_store(cfg.forecasts))
    for init in inits:
        name = f"era5_{init}_m000"
        if not runner.done(out_dir / f"{name}.json", overwrite):
            t0 = time.time(); runner.mirror(write_text(out_dir / f"{name}.json", json.dumps(analyse(era5_fields(cfg, init), dev, lsm))))
            print(f"[{init}] genesis {name}: {time.time() - t0:.0f}s", flush=True)
        if era5_only:
            continue
        for model, member in store.jobs(init, models):
            if members == "m000" and member != "m000":
                continue
            name = f"{model}_{init}_{member}"
            if runner.done(out_dir / f"{name}.json", overwrite):
                continue
            t0 = time.time()
            try:
                src = store.read(model, init, member); t1 = time.time()
                res = analyse(src, dev, lsm); del src
                res.update(model=model, init=init, member=member)
                runner.mirror(write_text(out_dir / f"{name}.json", json.dumps(res)))
                print(f"[{init}] genesis {name}: read {t1 - t0:.0f}s detect {time.time() - t1:.0f}s, {len(res['tracks'])} tracks", flush=True)
            except Exception as e:                                     # noqa: BLE001 - logged, the run carries on
                runner.failed(name, e)
    return runner.summary()
