"""Forecasts shorter than the ERA5 files (e.g. 10-day runs against 15-day verification).

A shorter forecast must hold the first leads of the ERA5 files (0, 6, ..., its last lead). The stages compute on
those leads and pad every per-lead array of the record with NaN to the full ERA5 lead axis, so all records keep the
same shape and the tables show gaps where a forecast does not reach. Full-length forecasts are untouched.
"""
from __future__ import annotations

import numpy as np


def check_prefix(forecast_leads, era5_leads) -> int:
    """Number of leads of a forecast whose leads are the first leads of the ERA5 files; raises otherwise."""
    f, e = [int(h) for h in forecast_leads], [int(h) for h in era5_leads]
    if not f or f != e[:len(f)]:
        raise ValueError(f"forecast leads {f[:3]}..{f[-1] if f else ''} are not the first leads of the ERA5 files "
                         f"({e[:3]}..{e[-1]}); they must start at 0 and use the same steps")
    return len(f)


def pad(res: dict, n: int, N: int, skip=("lead_hours", "balance_snap/")) -> dict:
    """Pad every per-lead array (first dimension n) of a stage record to N leads with NaN, in place."""
    if n >= N:
        return res
    for k, v in list(res.items()):
        if k.startswith(skip) or not isinstance(v, np.ndarray) or v.ndim < 1 or v.shape[0] != n or v.dtype.kind not in "fciu":
            continue
        dtype = v.dtype if v.dtype.kind in "fc" else np.float64
        out = np.full((N,) + v.shape[1:], np.nan, dtype=dtype)
        out[:n] = v
        res[k] = out
    return res
