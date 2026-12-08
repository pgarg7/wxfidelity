"""Grid and physical constants of the analysis (0.25 degree equiangular grid, 90N -> 90S, 0 -> 359.75E)."""
from __future__ import annotations

import numpy as np

NLAT, NLON = 721, 1440
LMAX = 360            # spherical-harmonic truncation: the transform is exact to ~2e-14 on this grid only for lmax <= 360
LBAND = (1, 200)      # band of SH degrees for SFI and SII (manuscript: degrees 1..200)
G = 9.80665
RD = 287.05
EPSILON = 287.05 / 461.50
OMEGA = 7.292115e-5
RADIUS = 6371000.0

LAT = np.linspace(90.0, -90.0, NLAT)
# out-of-record temperatures (wxfidelity.stages.record, wxfidelity.aggregate.record): lower edges of the bins of the
# standardised ERA5 anomaly z_a (the last bin is open) and the statistics kept per bin
RECORD_ZBINS = np.arange(0.0, 8.01, 0.25)
RECORD_STATS = ("weight", "sum_za", "sum_dz", "sum_err_K", "count")
LON = np.arange(NLON) * 0.25

# Latitude bands of the grid-point scores (both bounds inclusive, so the +/-20 degree rows belong to two bands).
BANDS = {"nhx": (20, 90), "tropics": (-20, 20), "shx": (-90, -20), "global": (-90, 90)}

# Variables written by the streaming stage.
VARS = ["z500", "t2m", "u500", "v500", "t850", "q700", "msl", "u10m", "v10m"]
CLIM_VARS = ["z500", "t2m", "u500", "v500", "t850", "q700"]
SPEC_VARS = ["u500", "v500", "z500", "t850"]
BG_VARS = ["z500", "t850", "t2m", "u500"]
