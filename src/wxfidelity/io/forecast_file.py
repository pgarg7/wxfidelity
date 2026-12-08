"""Write forecast files in the format the stages read (docs/DATA.md), one lead at a time.

Used by ``wxfidelity convert`` (forecasts from xarray, zarr or GRIB) and by the demo. The file is written to
``<path>.partial`` and renamed when closed, so an interrupted write never looks like a finished forecast.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from ..constants import LAT, LON

FORECAST_VARS = ("z500", "t2m", "u500", "v500", "t850", "q700", "msl", "u10m", "v10m")
SNAPSHOT_VARS = ("u850", "v850", "z850", "t500", "t600", "t700", "q500", "q600", "q850")
SNAPSHOT_LEADS = (72, 120, 360)
STANDARD_LEADS = tuple(range(0, 361, 6))
UNITS = {"z500": "m", "z850": "m", "t2m": "K", "t850": "K", "t500": "K", "t600": "K", "t700": "K",
         "u500": "m s-1", "v500": "m s-1", "u850": "m s-1", "v850": "m s-1", "u10m": "m s-1", "v10m": "m s-1",
         "q700": "kg kg-1", "q500": "kg kg-1", "q600": "kg kg-1", "q850": "kg kg-1", "msl": "Pa", "tp06": "m"}


class ForecastWriter:
    """One forecast member (or an ERA5 file of the same layout).

    varnames: main fields (lead, lat, lon); snap_vars: the balance snapshot fields at ``snap_leads``; precipitation:
    add the ``precipitation`` group (tp06 per 6 h with its availability and period bounds); digits: optional
    {var: decimals} kept (netCDF least_significant_digit, smaller files); lat: 721 rows north to south (or as given)."""

    def __init__(self, path, varnames=FORECAST_VARS, leads=STANDARD_LEADS, snap_vars=(), attrs=None, digits=None,
                 lat=LAT, lon=LON, snap_leads=SNAPSHOT_LEADS, precipitation=False, complevel=4):
        import netCDF4 as nc
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self.partial = self.path.with_name(self.path.name + ".partial")
        nlat, nlon = len(lat), len(lon)
        self.d = d = nc.Dataset(self.partial, "w")
        d.createDimension("lead", len(leads)); d.createDimension("latitude", nlat); d.createDimension("longitude", nlon)
        d.createVariable("lead_hours", "i4", ("lead",))[:] = np.asarray(leads, np.int32)
        d.createVariable("latitude", "f8", ("latitude",))[:] = lat
        d.createVariable("longitude", "f8", ("longitude",))[:] = lon
        digits = digits or {}

        def mk(grp, v):
            kw = {"least_significant_digit": digits[v]} if v in digits else {}
            x = grp.createVariable(v, "f4", ("lead", "latitude", "longitude"), zlib=True, complevel=complevel,
                                   chunksizes=(1, nlat, nlon), **kw)
            if v in UNITS:
                x.units = UNITS[v]
            return x
        self.v = {v: mk(d, v) for v in varnames}
        self.leads = [int(h) for h in leads]
        self.snap_leads = [int(h) for h in snap_leads]
        self.s = {}
        if snap_vars:
            g = d.createGroup("physical_balance_snapshots"); g.createDimension("lead", len(self.snap_leads))
            g.createVariable("lead_hours", "i4", ("lead",))[:] = np.asarray(self.snap_leads, np.int32)
            self.s = {v: mk(g, v) for v in snap_vars}
        self.p = None
        if precipitation:
            g = d.createGroup("precipitation"); g.createDimension("lead", len(self.leads)); g.createDimension("bound", 2)
            g.createVariable("lead_hours", "i4", ("lead",))[:] = np.asarray(self.leads, np.int32)
            self.p = {"tp06": mk(g, "tp06"), "available": g.createVariable("available", "i1", ("lead",)),
                      "bounds": g.createVariable("forecast_period_bounds", "i4", ("lead", "bound"))}
            self.p["available"][:] = 0
            self.p["bounds"][:] = np.stack([np.asarray(self.leads) - 6, np.asarray(self.leads)], -1)
        for k, val in (attrs or {}).items():
            d.setncattr(k, val if isinstance(val, (str, int, float)) else json.dumps(val))

    def write(self, h, fields, snap=None, tp06=None):
        """Fields of lead h: {var: (lat, lon)}; snap at the snapshot leads; tp06 (m in the 6 h ending at h) or None."""
        i = self.leads.index(int(h))
        for v, var in self.v.items():
            var[i] = np.asarray(fields[v], np.float32)
        if snap is not None and self.s:
            j = self.snap_leads.index(int(h))
            for v, var in self.s.items():
                var[j] = np.asarray(snap[v], np.float32)
        if tp06 is not None and self.p is not None:
            self.p["tp06"][i] = np.asarray(tp06, np.float32); self.p["available"][i] = 1

    def write_variable(self, v, data):
        """One main field at every lead: (lead, lat, lon)."""
        self.v[v][:] = np.asarray(data, np.float32)

    def write_snapshot(self, v, data):
        """One snapshot field at the snapshot leads: (len(snap_leads), lat, lon)."""
        self.s[v][:] = np.asarray(data, np.float32)

    def write_precipitation(self, tp06, available):
        """tp06 (lead, lat, lon) in m per 6 h; available (lead,) booleans."""
        self.p["tp06"][:] = np.asarray(tp06, np.float32); self.p["available"][:] = np.asarray(available, np.int8)

    def close(self):
        self.d.close()
        os.replace(self.partial, self.path)

    def abort(self):
        self.d.close()
        self.partial.unlink(missing_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        self.abort() if kind else self.close()
