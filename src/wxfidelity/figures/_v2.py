"""Copied verbatim from the revision's figure code (figures_v2.py): only the definitions the paper's figures use;
paths are module variables set by wxfidelity.figures.paper.configure."""
from __future__ import annotations

from __future__ import annotations
import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from . import _figstyle as S

CONSENSUS_DIR = MAPS_DIR = RUN_DIR = None              # set by paper.configure




A = None                                     # set by paper.configure: results/aggregate_a


G = None                                     # set by paper.configure: results/genesis_a


def tables():
    d = json.load(open(A / "model_tables.json")); return d["meta"], d["tables"]


INTENT = {  # colour of each intent = lineage colour of its reference recipe (red/aqua/blue validate all-pairs, CVD 6.9 + labels)
    "spectral": dict(axes=["SFI", "l_eff"], color=S.SLOT["red"], label="spectral activity", use="fine scales · convection",
                     recipe="fcn3", head="SPECTRAL TARGET",
                     levers=[r"$\mathcal{L}$ = CRPS (spatial + spectral)", r"$\mathcal{D}$ = ERA5", r"$\mathcal{T}$ = long rollout", r"$\mathcal{A}$ = SFNO"]),
    "information": dict(axes=["SII", "tau_d", "EES"], color=S.SLOT["blue"], label="information & extremes", use="ensemble hazard products",
                        recipe="aifsens", head="INFORMATION & EXTREMES TARGET",
                        levers=[r"$\mathcal{L}$ = afCRPS", r"$\mathcal{D}$ = ERA5 + oper.", r"$\mathcal{T}$ = long rollout", r"$\mathcal{A}$ = GraphTransformer"]),
    "balance": dict(axes=["PCS", "ASI"], color=S.SLOT["aqua"], label="balance & stability", use="synoptic forecasting",
                    recipe="pangu", head="SYNOPTIC-BALANCE TARGET",
                    levers=[r"$\mathcal{L}$ = MAE", r"$\mathcal{D}$ = ERA5", r"$\mathcal{T}$ = single-step", r"$\mathcal{A}$ = 3D Earth-Specific Transformer"]),
}


RADAR_AXES = ["SFI", "l_eff", "SII", "tau_d", "EES", "PCS", "ASI"]


AX_LAB = {"SFI": "SFI", "l_eff": r"$\ell_{\rm eff}$", "SII": "SII", "tau_d": r"$\tau_d$", "EES": "EES", "PCS": "PCS", "ASI": "ASI"}


def _pair_matrix(var, reg, day):
    """14 x 14 mean uncentred error correlation from the per-init Gram matrices (summed over dates = expectation form)."""
    files = sorted(Path(CONSENSUS_DIR).glob("consensus_*.npz"))
    Gsum = None
    for f in files:
        with np.load(f) as z:
            names = json.loads(str(z["meta"]))["objects"]; G = z[f"gram__{var}__{reg}"][day - 1]
        ix = [names.index(f"{m}/m000") for m in S.ORDER]
        g = G[np.ix_(ix, ix)]
        Gsum = g if Gsum is None else Gsum + g
    d = np.sqrt(np.diag(Gsum)); return Gsum / np.outer(d, d), len(files)


VAR_NAME = {"z500": "Z500", "t850": "T850", "t2m": "T2M", "u500": "U500", "v500": "V500", "q700": "Q700", "msl": "MSLP", "u10m": "U10", "v10m": "V10"}


VAR_UNIT = {"z500": "m", "t850": "K", "t2m": "K", "u500": "m s⁻¹", "v500": "m s⁻¹", "q700": "g kg⁻¹", "msl": "hPa", "u10m": "m s⁻¹", "v10m": "m s⁻¹"}


EVENT_NAME = {"pacific_northwest": "Pacific Northwest cold, Jan 2024", "northern_europe": "Northern Europe warm, Apr 2024",
              "australia_southeast": "SE Australia warm, Aug 2024", "texas_south_central_us": "Texas / S-central US cold, Feb 2025",
              "southern_south_america": "Southern S. America cold, Jun 2025", "canada_prairies": "Canadian Prairies warm, May 2026"}
