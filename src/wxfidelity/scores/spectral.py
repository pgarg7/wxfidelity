"""Spectral activity and information scores per spherical-harmonic degree (manuscript Methods, Theorem 1).

Inputs are per-degree spectra on degrees l = 0..359 (last axis): forecast energy E_f, truth energy E_a and the
cross-energy C, usually date means of climatological anomalies (ratios are formed after averaging over dates).
"""
from __future__ import annotations

import numpy as np

from ..constants import LBAND


def band_sum(x: np.ndarray, lo: int = LBAND[0], hi: int = LBAND[1]) -> np.ndarray:
    return x[..., lo:hi + 1].sum(-1)


def sfi(Ef: np.ndarray, Ea: np.ndarray) -> np.ndarray:
    """Spectral Fidelity Index: max(0, 1 - 0.5 <|log10 R|>) over degrees 1..200."""
    r = Ef[..., LBAND[0]:LBAND[1] + 1] / Ea[..., LBAND[0]:LBAND[1] + 1]
    return np.maximum(0.0, 1.0 - 0.5 * np.mean(np.abs(np.log10(r)), axis=-1))


def first_crossing_res(ratio: np.ndarray, threshold: float = 0.5, lmax_eval: int = 300) -> np.ndarray:
    """Largest degree l <= lmax_eval such that ratio >= threshold for every degree 1..l, divided by lmax_eval.

    The last degree before the ratio first falls below the threshold, so spectral excess at high degree cannot
    re-enter the band (effective resolution from R, informative resolution from FI)."""
    r = ratio[..., 1:lmax_eval + 1]
    below = r < threshold
    idx = np.where(below.any(-1), below.argmax(-1), lmax_eval)
    return idx / lmax_eval


def info_scores(Ef: np.ndarray, Ea: np.ndarray, C: np.ndarray) -> dict:
    """Per-degree activity/information quantities and band summaries.

    R = Ef/Ea, rho = C/sqrt(Ef Ea), FI = C/Ea (forecast information), beta = C/Ef; IE^2 = (1-FI)^2 Ea and
    NE^2 = Ef - C^2/Ea (orthogonal: IE^2 + NE^2 = |f-a|^2). SII = max(0, 1 - |1 - FI_band|) with
    FI_band = sum C / sum Ea over degrees 1..200. l_info and l_eff: first-crossing resolution of FI and R."""
    R = Ef / Ea
    FI = C / Ea
    out = {
        "R": R, "rho": C / np.sqrt(Ef * Ea), "FI": FI, "beta": C / Ef,
        "IE2": (1 - FI) ** 2 * Ea, "NE2": Ef - C ** 2 / Ea,
    }
    fib = band_sum(C) / band_sum(Ea)
    out["FI_band"] = fib
    out["SII"] = np.maximum(0.0, 1.0 - np.abs(1.0 - fib))
    out["SFI"] = sfi(Ef, Ea)
    out["l_eff"] = first_crossing_res(R)
    out["l_info"] = first_crossing_res(FI)
    return out


def fit_position_sigma(R: np.ndarray, lmin: int = 5, lmax: int = 200) -> float:
    """Least-squares fit of R(l) = exp(-l^2 sigma^2) on degrees where 0.05 < R < 0.98 (displaced-mode model).
    Returns sigma in radians (multiply by RADIUS for metres); NaN if fewer than 5 usable degrees."""
    l = np.arange(R.shape[-1], dtype=np.float64)
    sel = (l >= lmin) & (l <= lmax) & (R > 0.05) & (R < 0.98)
    if sel.sum() < 5:
        return float("nan")
    y = -np.log(R[sel])
    x = l[sel] ** 2
    return float(np.sqrt(max(np.sum(x * y) / np.sum(x * x), 0.0)))


def activity_position(R, FI):
    """Activity position Q = (R - FI) / (1 - FI): 0 for the conditional mean, 1 for an ideal sampler.
    Undefined where FI = 1 (returned as inf or NaN) and noisy where FI is close to 1."""
    R, FI = np.asarray(R, float), np.asarray(FI, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (R - FI) / (1.0 - FI)
