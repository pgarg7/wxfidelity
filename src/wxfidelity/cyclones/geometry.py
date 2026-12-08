"""Great-circle geometry on the sphere (degrees)."""
from __future__ import annotations

import numpy as np

KM_PER_DEG = 111.195


def gcd_deg(la1, lo1, la2, lo2):
    """Great-circle distance in degrees of arc."""
    p1, p2 = np.deg2rad(la1), np.deg2rad(la2)
    c = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(np.deg2rad(lo2 - lo1))
    return np.rad2deg(np.arccos(np.clip(c, -1, 1)))
