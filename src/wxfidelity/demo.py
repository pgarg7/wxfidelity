"""A synthetic demo cohort with known answers: ``wxfidelity demo make DIR``.

Every input the stages read, on the real 0.25 degree grid, for three start dates and daily leads 0..360 h, built so the
theory of the paper predicts the outcome. Each anomaly field is truth = climatology + mu + eps, drawn by
spherical-harmonic synthesis: mu (the predictable part) has the spectrum P(l, tau) S(l) and eps the rest
(1 - P) S(l), with a known predictable fraction P(l, tau) = exp(-(l / L(tau))^2) that narrows with lead.

    forecast     objective        field                  per degree (Theorem 1, Corollary 1)
    condmean    point            mu                     R = FI = P          (the conditional mean)
    mymodel     point (added)    mu + 0.5 eps'          R = P + (1-P)/4     (partly damped; the "new model")
    sampler      distributional   mu + eps', 2 members   R = 1, FI = P, P_hat = P   (an ideal sampler)
    gfs          nwp              mu + 0.8 eps'          R = P + 0.64 (1-P)

Winds are geostrophic from geopotential plus an ageostrophic part drawn the same way, so the conditional mean is
over-balanced. Seven tropical cyclones on one calendar (each start date has storms present at the start and two that form
within its first 216 h) appear in MSLP with matching best-track rows; each forecast keeps a different share of their depth. Not in the demo: rain (needs 6-hourly
precipitation) and the event maps (need 6-hourly peak-day leads).

``make(dir)`` writes forecasts/, era5/, ref/, registry.toml, wxfidelity.toml (cohort) and wxfidelity_mymodel.toml
(cohort plus mymodel through [[registry.add]]); ``run_cohort(cfg)`` runs every stage and table. Needs the [stages]
extra; about 1-2 GB on disk.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np

from .constants import G, LAT, LMAX, LON, NLAT, NLON, OMEGA, RADIUS

INITS = ("20250105T000000Z", "20250112T000000Z", "20250119T000000Z")
LEADS = np.arange(0, 361, 24)
SNAP = (72, 120, 360)
VARS = ("z500", "t2m", "u500", "v500", "t850", "q700", "msl", "u10m", "v10m")
SNAP_VARS = ("u850", "v850", "z850", "t500", "t600", "t700", "q500", "q600", "q850")
# forecast -> (members, fraction of the unpredictable part eps it carries, share of cyclone depth kept, position jitter)
FORECASTS = {"condmean": (1, 0.0, "P", 0.0), "mymodel": (1, 0.5, 0.8, 0.3), "sampler": (2, 1.0, 1.0, 0.6), "gfs": (1, 0.8, 0.9, 0.3)}
SIG = {"msl": 0, "z500": 1, "z850": 1, "u500": 1, "v500": 1, "u850": 1, "v850": 1, "u10m": 1, "v10m": 1,
       "t2m": 1, "t850": 1, "t500": 1, "t600": 1, "t700": 1, "q700": 5, "q500": 5, "q600": 5, "q850": 5}   # kept decimals
LA = np.deg2rad(LAT)[:, None]
LO = np.deg2rad(LON)[None, :]


def predictable_fraction(lead_h) -> np.ndarray:
    """The demo's P(l, tau) for l = 0..359: exp(-(l / L)^2), L = 200 exp(-tau / 4 days) + 12."""
    L = 200.0 * np.exp(-(lead_h / 24.0) / 4.0) + 12.0
    return np.exp(-(np.arange(LMAX) / L) ** 2)


class _Synth:
    """Random fields with a given per-degree energy spectrum (torch-harmonics inverse transform)."""

    def __init__(self, device="cpu", seed=0):
        import torch
        import torch_harmonics as th
        self.torch, self.device = torch, device
        self.isht = th.InverseRealSHT(NLAT, NLON, lmax=LMAX, mmax=LMAX, grid="equiangular", norm="ortho").to(device).double()
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.mask = torch.tril(torch.ones(LMAX, LMAX, dtype=torch.bool, device=device))

    def fields(self, energy: np.ndarray, n: int) -> np.ndarray:
        """n fields whose expected energy per degree is energy[l] (area-mean square summed over m)."""
        t = self.torch
        l = t.arange(LMAX, device=self.device, dtype=t.float64)
        # E(l) = sum_m |c_lm|^2 w_m / 4 pi with w_0 = 1, w_m>0 = 2: equal power per m -> |c|^2 = 4 pi E / (2 l + 1)
        amp = t.sqrt(t.as_tensor(energy, device=self.device, dtype=t.float64) * 4 * np.pi / (2 * l + 1))[:, None]
        re = t.randn(n, LMAX, LMAX, device=self.device, dtype=t.float64, generator=self.gen)
        im = t.randn(n, LMAX, LMAX, device=self.device, dtype=t.float64, generator=self.gen)
        c = t.complex(re, im) * amp / np.sqrt(2)
        c[..., 0] = c[..., 0].real * np.sqrt(2) + 0j           # m = 0 is real
        c = c * self.mask
        return self.isht(c).cpu().numpy()


def _spectrum(std, slope):
    l = np.arange(LMAX, dtype=float)
    s = (l + 1.0) ** -slope; s[0] = 0.0
    return s * std ** 2 / s.sum()


# anomaly variables drawn by synthesis: (standard deviation, spectral slope); the others are derived from these
DRAWN = {"z500": (80.0, 3.0), "ua": (2.5, 1.5), "va": (2.5, 1.5), "t850": (3.0, 2.5), "msl": (500.0, 4.5),
         "t2s": (2.0, 1.2)}                       # t2s: the surface part of the 2 m temperature anomaly (smaller scales)
T2M_SIGMA = float(np.hypot(1.3 * DRAWN["t850"][0], DRAWN["t2s"][0]))   # the demo's 2 m temperature anomaly spread


def _ddx(a):
    return (np.roll(a, -1, axis=-1) - np.roll(a, 1, axis=-1)) / (2 * np.deg2rad(0.25) * RADIUS * np.maximum(np.cos(LA), 1e-6))


def _ddy(a):
    return np.gradient(a, np.deg2rad(LAT), axis=-2) / RADIUS


def _geostrophic(phi):
    """Geostrophic wind of a geopotential (or pressure / density) field, with f held at its 10-degree value near the equator."""
    f = 2 * OMEGA * np.sin(LA)
    f = np.where(np.abs(f) < 2 * OMEGA * np.sin(np.deg2rad(10)), np.sign(LA + 1e-12) * 2 * OMEGA * np.sin(np.deg2rad(10)), f)
    return -_ddy(phi) / f, _ddx(phi) / f


def _clim():
    s2 = np.sin(LA) ** 2 * np.ones((1, NLON)); c = np.cos(LA) * np.ones((1, NLON))
    z500 = 5560 - 420 * s2 + 25 * np.cos(2 * LO) * c ** 2
    z850 = 1460 - 90 * s2
    u, v = _geostrophic(G * z500)
    u8, v8 = _geostrophic(G * z850)
    t850 = 285 - 32 * s2
    return {"z500": z500, "u500": u, "v500": v, "t850": t850, "t2m": 291 - 38 * s2 + 1.5 * np.cos(LO) * c, "q700": 0.0065 * c ** 4,
            "msl": 101300 - 600 * np.cos(4 * LA) * np.ones((1, NLON)), "z850": z850, "u850": u8, "v850": v8,
            "t500": t850 - 26, "t600": t850 - 17, "t700": t850 - 10, "q500": 0.0022 * c ** 4, "q600": 0.0040 * c ** 4, "q850": 0.0105 * c ** 4}


def _land():
    land = (np.cos(2 * LO) * np.cos(LA) > 0.25) & (np.abs(LA) < np.deg2rad(72))
    return land.astype(np.float32)


# cyclones on one calendar (hours after the first start date), so every start date sees the same storms:
# (name, basin, genesis h, last h, genesis lat, lon, dlat/day, dlon/day, depth Pa, peak kt). Start dates are at 0, 168 and
# 336 h; each has one or two storms present at the start and two that form 6..216 h later. All stay over the demo's ocean.
STORMS = (("ALPHA", "NI", -12, 228, 14.0, 92.0, 0.8, -1.6, 3200.0, 95), ("BETA", "EP", 48, 288, 11.0, 268.0, 0.9, -2.2, 2600.0, 75),
          ("GAMMA", "WP", 96, 216, 16.0, 120.0, 0.5, -1.2, 1400.0, 45), ("DELTA", "SI", 228, 456, -12.0, 70.0, -0.6, -1.0, 2800.0, 85),
          ("EPSILON", "NA", 270, 420, 15.0, 300.0, 0.7, -1.8, 2000.0, 65), ("ZETA", "WP", 384, 600, 13.0, 135.0, 0.6, -1.5, 3000.0, 90),
          ("ETA", "SP", 444, 560, -14.0, 250.0, -0.5, -1.4, 1600.0, 50))
STORM_RADIUS = 5.0
DEMO_T0 = dt.datetime(2025, 1, 5)


def _hours(init: str) -> int:
    return int((dt.datetime.strptime(init, "%Y%m%dT%H%M%SZ") - DEMO_T0).total_seconds() // 3600)


def _storm_position(s, t):
    _, _, h0, _, la0, lo0, dla, dlo, _, _ = s
    d = (t - h0) / 24.0
    return la0 + dla * d, (lo0 + dlo * d) % 360


def _storm_field(lat, lon, depth):
    d2 = (LAT[:, None] - lat) ** 2 + (((LON[None, :] - lon + 180) % 360 - 180) * np.cos(np.deg2rad(lat))) ** 2
    return -depth * np.exp(-d2 / (2 * STORM_RADIUS ** 2))


def _object_fields(clim, mu, eps, frac, h, storm_keep, jitter, rng, t0=0):
    """All variables of one forecast (or the truth) at lead h of the start date t0 (hours after DEMO_T0)."""
    a = {k: mu[k] + frac * eps[k] for k in mu}
    P = predictable_fraction(h)
    msl = clim["msl"] + a["msl"]
    for s in STORMS:
        _name, _basin, h0, h1, *_track, depth, _peak = s
        if h0 <= t0 + h <= h1:
            la, lo = _storm_position(s, t0 + h)
            keep = float(P[60]) if storm_keep == "P" else storm_keep
            dj = jitter * (0.5 + h / 48.0)
            msl = msl + _storm_field(la + rng.normal(0, dj), lo + rng.normal(0, dj), depth * keep)
    z500 = clim["z500"] + a["z500"]
    ug, vg = _geostrophic(G * a["z500"])
    u500, v500 = clim["u500"] + ug + a["ua"], clim["v500"] + vg + a["va"]
    us, vs = _geostrophic((msl - clim["msl"]) / 1.2)
    t850a = a["t850"]
    out = {"z500": z500, "u500": u500, "v500": v500, "t850": clim["t850"] + t850a, "t2m": clim["t2m"] + 1.3 * t850a + a["t2s"],
           "q700": np.maximum(clim["q700"] * (1 + 0.06 * t850a), 0), "msl": msl,
           "u10m": 0.45 * us + 0.6 * a["ua"], "v10m": 0.45 * vs + 0.6 * a["va"]}
    z850a = 0.35 * a["z500"]
    u8, v8 = _geostrophic(G * z850a)
    snap = {"z850": clim["z850"] + z850a, "u850": clim["u850"] + u8 + 0.8 * a["ua"], "v850": clim["v850"] + v8 + 0.8 * a["va"],
            "t500": clim["t500"] + 0.8 * t850a, "t600": clim["t600"] + 0.85 * t850a, "t700": clim["t700"] + 0.9 * t850a}
    for q, base in (("q500", "q500"), ("q600", "q600"), ("q850", "q850")):
        snap[q] = np.maximum(clim[base] * (1 + 0.06 * t850a), 0)
    return out, snap


def _NcWriter(path, varnames, leads, snap_vars=(), attrs=None):
    """A demo file (forecast or ERA5 layout), with the demo's kept decimals."""
    from .io.forecast_file import ForecastWriter
    return ForecastWriter(path, varnames, leads, snap_vars, attrs, digits={v: SIG.get(v, 3) for v in (*varnames, *snap_vars)},
                          snap_leads=SNAP)


REGISTRY = """# The demo cohort (synthetic; see wxfidelity.demo). mymodel is added in wxfidelity_mymodel.toml.
[cohort]
days = [1, 3, 5, 7, 10, 15]
hmas_days = [3, 5, 15]
inits = [{inits}]

[[models]]
name = "condmean"
label = "Conditional mean"
objective = "point"
architecture = "graph"
color = "#2a78d6"
marker = "o"
filled = true

[[models]]
name = "sampler"
label = "Ideal sampler"
objective = "distributional"
architecture = "transformer"
color = "#eb6834"
marker = "s"
filled = false

[[models]]
name = "gfs"
label = "NWP baseline"
objective = "nwp"
color = "#0b0b0b"
marker = "h"
filled = true
"""

CONFIG = """# Settings of the demo (wxfidelity demo make). Results go to {root}/results.
[paths]
results = "{root}/results"
reference = "{root}/ref"
era5 = "{root}/era5"

[forecasts]
url = "{root}/forecasts"

[numerics]
device = "{device}"
bootstrap_block = 1            # three start dates: blocks of one date
bootstrap_resamples = 400
attribution_permutations = 2000

[registry]
file = "{root}/registry.toml"
"""

ADD_MY_MODEL = """
[[registry.add]]
name = "mymodel"
label = "My model"
objective = "point"
architecture = "transformer"
color = "#7b3fbf"
marker = "D"
filled = true
"""


def make(root, device: str | None = None, seed: int = 20251125, verbose: bool = True) -> Path:
    """Write the demo cohort under ``root``; returns the path of its wxfidelity.toml."""
    import torch
    root = Path(root).resolve()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    syn = _Synth(device, seed)
    rng = np.random.default_rng(seed)
    clim = _clim()
    spec = {k: _spectrum(*v) for k, v in DRAWN.items()}
    n_eps = 1 + sum(m for m, _, _, _ in FORECASTS.values())       # truth + one independent eps per forecast member
    for k, init in enumerate(INITS):
        objs = ["era5"] + [f"{m}/{i:03d}" for m, (n, *_r) in FORECASTS.items() for i in range(n)]
        w = {}
        for o in objs[1:]:
            m, i = o.split("/")
            w[o] = _NcWriter(root / "forecasts" / m / f"{m}_{init}_m{i}.nc", VARS, LEADS, SNAP_VARS,
                             {"prediction_object": "synthetic", "inference_provenance_json": json.dumps({"seed": seed + k})})
        ev = _NcWriter(root / "era5" / "verification" / f"era5_verif_{init}.nc", ("z500", "t2m", "u500", "v500", "t850", "q700"), LEADS)
        et = _NcWriter(root / "era5" / "tc_surface" / f"era5_tc_{init}.nc", ("msl", "u10m", "v10m"), LEADS)
        eb = _NcWriter(root / "era5" / "balance" / f"era5_balance_{init}.nc", SNAP_VARS, SNAP)
        for h in LEADS:
            P = predictable_fraction(h)
            mu = {v: syn.fields(P * spec[v], 1)[0] for v in DRAWN}
            eps = {v: syn.fields((1 - P) * spec[v], n_eps) for v in DRAWN}
            for j, o in enumerate(objs):
                if o == "era5":
                    frac, keep, jit = 1.0, 1.0, 0.0
                else:
                    _, frac, keep, jit = FORECASTS[o.split("/")[0]]
                f, sn = _object_fields(clim, mu, {v: eps[v][j] for v in DRAWN}, frac, int(h), keep, jit, rng, _hours(init))
                if o == "era5":
                    ev.write(h, f); et.write(h, f)
                    if int(h) in SNAP:
                        eb.write(h, sn)
                else:
                    w[o].write(h, f, sn if int(h) in SNAP else None)
        for x in [*w.values(), ev, et, eb]:
            x.close()
        if verbose:
            print(f"demo: start date {init} written", flush=True)
    _write_reference(root, clim, seed)
    (root / "registry.toml").write_text(REGISTRY.format(inits=", ".join(f'"{i}"' for i in INITS)))
    cfg_text = CONFIG.format(root=root, device=device)
    (root / "wxfidelity.toml").write_text(cfg_text)
    (root / "wxfidelity_mymodel.toml").write_text(cfg_text + ADD_MY_MODEL)
    if verbose:
        print(f"demo cohort written to {root} "
              f"(settings: {root / 'wxfidelity.toml'}, {root / 'wxfidelity_mymodel.toml'})")
    return root / "wxfidelity.toml"


def _write_reference(root: Path, clim: dict, seed: int = 20251125):
    import netCDF4 as nc
    ref = root / "ref"
    (ref / "clim").mkdir(parents=True, exist_ok=True)
    valid = sorted({dt.datetime.strptime(i, "%Y%m%dT%H%M%SZ") + dt.timedelta(hours=int(h)) for i in INITS for h in LEADS})
    doys = sorted({v.timetuple().tm_yday for v in valid})
    for v in ("z500", "t2m", "u500", "v500", "t850", "q700"):
        with nc.Dataset(ref / "clim" / f"{v}.nc", "w") as d:
            d.createDimension("hour", 4); d.createDimension("dayofyear", 366); d.createDimension("latitude", NLAT); d.createDimension("longitude", NLON)
            d.createVariable("hour", "i4", ("hour",))[:] = [0, 6, 12, 18]
            x = d.createVariable(v, "f4", ("hour", "dayofyear", "latitude", "longitude"), chunksizes=(1, 1, NLAT, NLON),
                                 zlib=True, complevel=4, least_significant_digit=SIG.get(v, 3))
            for doy in doys:
                x[0, doy - 1] = clim[v].astype(np.float32)
    # trend-aware T2M reference: mu = climatology, sigma = the demo's anomaly spread. The local records lie between 2
    # and 3.5 sigma from the mean, in blocks of 15 degrees, so that some places have temperatures beyond the record
    # and others equally anomalous ones within it (the matched test of ``wxfidelity record``). A generator of its own
    # keeps every other file of the demo unchanged.
    sig = np.full((NLAT, NLON), T2M_SIGMA, np.float32)
    margin = np.kron(np.random.default_rng(seed + 977).uniform(2.0, 3.5, (2, 13, 24)), np.ones((60, 60)))[:, :NLAT, :NLON].astype(np.float32)
    (ref / "t2m_reference").mkdir(parents=True, exist_ok=True)
    for doy in doys:
        a = clim["t2m"].astype(np.float32)
        np.savez_compressed(ref / "t2m_reference" / f"d{doy:03d}_h00.npz", a=a, b=np.zeros_like(a), sigma=sig,
                            tmin=a - margin[0] * sig, tmax=a + margin[1] * sig, centre_year=np.int32(2007))
    with nc.Dataset(ref / "era5_static.nc", "w") as d:
        d.createDimension("latitude", NLAT); d.createDimension("longitude", NLON)
        d.createVariable("latitude", "f8", ("latitude",))[:] = LAT
        d.createVariable("lsm", "f4", ("latitude", "longitude"), zlib=True)[:] = _land()
    _write_ibtracs(ref / "ibtracs.csv")


def _write_ibtracs(path: Path):
    """The demo storms in IBTrACS CSV form (two header rows; one fixed SID per storm, from its genesis time and place)."""
    cols = ["SID", "SEASON", "NUMBER", "BASIN", "SUBBASIN", "NAME", "ISO_TIME", "NATURE", "LAT", "LON", "WMO_WIND", "WMO_PRES",
            "TRACK_TYPE", "USA_WIND", "USA_PRES"]
    rows = [",".join(cols), ",".join([" "] * len(cols))]
    for j, s in enumerate(STORMS):
        name, basin, h0, h1, la0, lo0, *_r, depth, peak = s
        g = DEMO_T0 + dt.timedelta(hours=h0)
        sid = f"{g.year}{g.timetuple().tm_yday:03d}{'N' if la0 >= 0 else 'S'}{abs(int(la0)):02d}{int(lo0):03d}"
        for h in range(h0, h1 + 1, 6):
            la, lo = _storm_position(s, h)
            grow = min(1.0, 0.4 + 0.6 * (h - h0) / 72.0)
            w, pr = f"{peak * grow:.0f}", f"{1010 - depth / 100 * grow:.0f}"
            rows.append(",".join([sid, str(g.year), str(j + 1), basin, "MM", name, (DEMO_T0 + dt.timedelta(hours=h)).strftime("%Y-%m-%d %H:%M:%S"),
                                  "TS", f"{la:.2f}", f"{lo:.2f}", w, pr, "main", w, pr]))
    path.write_text("\n".join(rows) + "\n")


def run_cohort(cfg, models=None, device: str | None = None) -> int:
    """Every stage for the given forecasts (default: the registry's), then every table. Returns the number of failures."""
    from .pipeline import run
    return run(cfg, models, device=device)


def export_zarr(root, model: str, out, layout: str = "earth2studio", max_lead: int | None = None) -> Path:
    """Write one demo forecast as a zarr store in a common model-output layout, to practise ``wxfidelity convert`` on.
    ``max_lead`` (hours) cuts the forecast short, e.g. 240 for a 10-day model (examples/05_shorter_forecasts.py).

    layout "earth2studio": channel variables (z500, t850, ...), dims (ensemble,) time, lead_time, lat, lon;
    "weatherbench2": long names on pressure levels, latitudes south to north, longitudes -180..180, geopotential in
    m2 s-2, msl in hPa and 2 m temperature in deg C (all undone by wxfidelity convert). Needs the [convert] extra."""
    import glob as _g
    import netCDF4 as nc
    import xarray as xr
    root, out = Path(root), Path(out)
    files = sorted(_g.glob(str(root / "forecasts" / model / f"{model}_*_m*.nc")))
    if not files:
        raise FileNotFoundError(f"no demo forecasts of {model!r} under {root / 'forecasts'}")
    inits = sorted({Path(f).name.split("_")[1] for f in files}); mems = sorted({Path(f).name.split("_")[2][:4] for f in files})
    with nc.Dataset(files[0]) as d:
        leads = np.array(d["lead_hours"][:]); sl = list(np.array(d["physical_balance_snapshots"]["lead_hours"][:]))
    data = {v: np.full((len(mems), len(inits), len(leads), NLAT, NLON), np.nan, np.float32) for v in VARS + SNAP_VARS}
    for a, m in enumerate(mems):
        for b, i in enumerate(inits):
            with nc.Dataset(root / "forecasts" / model / f"{model}_{i}_{m}.nc") as d:
                for v in VARS:
                    data[v][a, b] = d[v][:]
                for v in SNAP_VARS:
                    for k, h in enumerate(sl):
                        data[v][a, b, list(leads).index(h)] = d["physical_balance_snapshots"][v][k]
    if max_lead is not None:                           # a shorter forecast: its first leads only
        keep = leads <= max_lead
        leads = leads[keep]; data = {v: a[:, :, keep] for v, a in data.items()}
    t = np.array([np.datetime64(dt.datetime.strptime(i, "%Y%m%dT%H%M%SZ"), "ns") for i in inits])
    lt = (leads.astype("int64") * 3600 * 10**9).astype("timedelta64[ns]")
    if layout == "earth2studio":
        ds = xr.Dataset({v: (("ensemble", "time", "lead_time", "lat", "lon"), a) for v, a in data.items()},
                        coords={"ensemble": np.arange(len(mems)), "time": t, "lead_time": lt, "lat": LAT, "lon": LON})
        if len(mems) == 1:
            ds = ds.isel(ensemble=0, drop=True)
    elif layout == "weatherbench2":
        lev = [500, 600, 700, 850]
        flip_roll = lambda a: np.roll(a[..., ::-1, :], NLON // 2, axis=-1)
        def on_levels(q, scale=1.0):
            x = np.full((len(t), len(lt), len(lev), NLAT, NLON), np.nan, np.float32)
            for k, L in enumerate(lev):
                if f"{q}{L}" in data:
                    x[:, :, k] = data[f"{q}{L}"][0] * scale
            return flip_roll(x)
        dims3, dims2 = ("time", "prediction_timedelta", "level", "latitude", "longitude"), ("time", "prediction_timedelta", "latitude", "longitude")
        ds = xr.Dataset({"geopotential": (dims3, on_levels("z", G), {"units": "m**2 s**-2"}),
                         "temperature": (dims3, on_levels("t"), {"units": "K"}),
                         "u_component_of_wind": (dims3, on_levels("u"), {"units": "m s**-1"}),
                         "v_component_of_wind": (dims3, on_levels("v"), {"units": "m s**-1"}),
                         "specific_humidity": (dims3, on_levels("q"), {"units": "kg kg**-1"}),
                         "2m_temperature": (dims2, flip_roll(data["t2m"][0] - 273.15), {"units": "degC"}),
                         "10m_u_component_of_wind": (dims2, flip_roll(data["u10m"][0]), {"units": "m s**-1"}),
                         "10m_v_component_of_wind": (dims2, flip_roll(data["v10m"][0]), {"units": "m s**-1"}),
                         "mean_sea_level_pressure": (dims2, flip_roll(data["msl"][0] / 100), {"units": "hPa"})},
                        coords={"time": t, "prediction_timedelta": lt, "level": lev, "latitude": LAT[::-1],
                                "longitude": np.roll((LON + 180) % 360 - 180, NLON // 2)})
    else:
        raise ValueError("layout: earth2studio or weatherbench2")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds.to_zarr(out, mode="w")
    print(f"{model} ({len(inits)} start dates, {len(mems)} member(s), leads 0..{int(leads[-1])} h) -> {out} ({layout} layout)")
    return out
