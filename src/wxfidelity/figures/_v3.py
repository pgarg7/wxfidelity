"""Copied verbatim from the revision's figure code (figures_v3.py): only the definitions the paper's figures use;
paths are module variables set by wxfidelity.figures.paper.configure."""
from __future__ import annotations

from __future__ import annotations
import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from . import _figstyle as S
from . import _v2 as V

CONSENSUS_DIR = MAPS_DIR = RUN_DIR = None              # set by paper.configure


CLASSES = [("Point-estimate objectives", S.POINT), ("Distributional objectives", S.DISTRIB)]


COMP = ["SFI", "SII", "l_eff", "tau_d", "EES", "PCS", "ASI"]


CLAB = {"SFI": "SFI", "SII": "SII", "l_eff": r"$\ell_{\rm eff}$", "tau_d": r"$\tau_d$", "EES": "EES", "PCS": "PCS", "ASI": "ASI"}


CNAME = {"SFI": "activity", "SII": "information", "l_eff": "resolution", "tau_d": "error doubling", "EES": "tail information",
         "PCS": "balance", "ASI": "energy stability"}


W7 = {"SFI": .15, "SII": .15, "l_eff": .10, "tau_d": .10, "EES": .15, "PCS": .15, "ASI": .20}


CCOL = {"SFI": "#e34948", "l_eff": "#f3a5a4", "SII": "#184f95", "tau_d": "#5598e7", "EES": "#b7d3f6", "PCS": "#148a60", "ASI": "#8fd9bd"}


def swarm(xs, dx, dy=0.2, kmax=3):
    """Vertical lane offsets so markers closer than dx in x do not overlap (greedy, lanes 0, +-dy, +-2dy, ...)."""
    xs = np.asarray(xs, float); offs = np.zeros(len(xs)); placed = []
    cands = [0.0] + [s * q * dy for q in range(1, kmax + 1) for s in (1, -1)]
    for i in np.argsort(xs):
        for o in cands:
            if all(abs(xs[i] - px) >= dx or abs(o - po) > 1e-9 for px, po in placed):
                offs[i] = o; break
        else:
            offs[i] = cands[-1]
        placed.append((xs[i], offs[i]))
    return offs


def _horizon(curve, thr=0.6, days=None):
    days = np.arange(1, len(curve) + 1) if days is None else np.asarray(days)
    c = np.asarray(curve, float)
    if c[0] < thr:
        return float(days[0])
    below = np.where(c < thr)[0]
    if not len(below):
        return np.inf
    i = below[0]; x0, x1, y0, y1 = days[i - 1], days[i], c[i - 1], c[i]
    return float(x0 + (y0 - thr) * (x1 - x0) / (y0 - y1))
