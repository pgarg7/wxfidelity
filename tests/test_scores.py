"""Known-answer tests of the score definitions (numpy; ported from the analysis's test_core.py)."""
import itertools

import numpy as np
import pytest

from wxfidelity.constants import G, LAT, LON, OMEGA
from wxfidelity.scores import (activity_position, balance_residuals, bonavita_geer, crps_fair, first_crossing_res,
                         info_scores)
from wxfidelity.scores.balance import _ddx, _ddy
from wxfidelity.sphere import W_ROW, area_mean, band_rows, to_721


def test_cell_area_weights():
    assert abs(W_ROW.sum() - 1) < 1e-14
    assert abs(area_mean(np.ones((721, 1440))) - 1) < 1e-12
    s2 = np.broadcast_to(np.sin(np.deg2rad(LAT))[:, None] ** 2, (721, 1440))
    assert abs(area_mean(s2) - 1 / 3) < 1e-5


def test_to_721_flips_and_pads():
    x = np.arange(721 * 4, dtype=float).reshape(721, 4)
    assert np.array_equal(to_721(x[::-1], LAT[::-1]), x)
    y = to_721(np.ones((720, 4)), np.linspace(90, -89.75, 720))
    assert y.shape == (721, 4) and np.isnan(y[-1]).all()
    with pytest.raises(ValueError):
        to_721(np.ones((700, 4)), np.linspace(90, -90, 700))


def test_band_rows():
    assert band_rows("global").sum() == 721
    assert band_rows("nhx")[LAT == 20].item() == 1 and band_rows("tropics")[LAT == 20].item() == 1


def test_bonavita_geer_identities():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(721, 1440)); clim = np.zeros_like(a); f = 0.7 * a + 0.3 * rng.normal(size=a.shape)
    bg = bonavita_geer(f, a, clim)
    assert abs(bg["STDE"] ** 2 - bg["IE"] ** 2 - bg["NE"] ** 2) < 1e-10
    bgp = bonavita_geer(a, a, clim)
    assert abs(bgp["FI"] - 1) < 1e-12 and bgp["IE"] < 1e-12 and bgp["NE"] < 1e-6
    assert abs(bg["FI"] - bg["ACC"] * bg["SDAF"] / bg["SDAV"]) < 1e-12


def _geostrophic_wind():
    latr, lonr = np.deg2rad(LAT)[:, None], np.deg2rad(LON)[None, :]
    z = 5500 + 100 * np.cos(3 * lonr) * np.cos(latr) ** 2 * np.sin(2 * latr)
    phi = z * G
    fc = 2 * OMEGA * np.sin(latr)
    ug = np.nan_to_num(-_ddy(phi, np.deg2rad(LAT)) / np.where(np.abs(fc) > 1e-9, fc, np.nan))
    vg = np.nan_to_num(_ddx(phi, np.cos(latr), np.deg2rad(0.25)) / np.where(np.abs(fc) > 1e-9, fc, np.nan))
    return z, ug, vg


def test_balance_geostrophic_and_random_wind():
    rng = np.random.default_rng(3)
    z, ug, vg = _geostrophic_wind()
    assert balance_residuals(z, ug, vg)["geostrophy"] < 1e-6
    rr = balance_residuals(z, rng.normal(size=z.shape) * 10, rng.normal(size=z.shape) * 10)
    assert 0.8 < rr["geostrophy"] < 1.2


def test_thermal_wind_temperature_option():
    rng = np.random.default_rng(1)
    z, ug, vg = _geostrophic_wind()
    shape = z.shape
    extra = {f"t{p}": 260 + 10 * np.cos(np.deg2rad(LAT))[:, None] * np.ones(shape) + rng.normal(size=shape) for p in (500, 600, 700, 850)}
    extra |= {f"q{p}": 0.004 * np.abs(rng.normal(size=shape)) for p in (500, 600, 700, 850)}
    extra |= {"u850": ug * 0.8, "v850": vg * 0.8, "z850": z - 4200}
    t, tv = balance_residuals(z, ug, vg, extra), balance_residuals(z, ug, vg, extra, thermal_wind_temperature="Tv")
    assert t["geostrophy"] == tv["geostrophy"] and t["hydrostatic"] == tv["hydrostatic"]
    assert t["thermal_wind"] != tv["thermal_wind"]
    with pytest.raises(ValueError):
        balance_residuals(z, ug, vg, extra, thermal_wind_temperature="virtual")


def test_fair_crps():
    assert abs(crps_fair(np.array([[0.0], [2.0]]), np.array([1.0]))[0]) < 1e-12
    rng = np.random.default_rng(3)
    mem = rng.normal(size=(10, 20000)); obs = rng.normal(size=20000)
    pairs = np.mean([np.abs(mem[i] - mem[j]) for i, j in itertools.combinations(range(10), 2)], axis=0)
    assert np.allclose(crps_fair(mem, obs), np.mean(np.abs(mem - obs), 0) - 0.5 * pairs, atol=1e-12)


def test_first_crossing_ignores_reentry():
    ratio = np.ones(361); ratio[100:150] = 0.3; ratio[150:] = 1.2
    assert abs(first_crossing_res(ratio) - 99 / 300) < 1e-12


def test_info_scores_identities():
    l = np.arange(360.0)
    Ea = (l + 1) ** -1.5; P = np.exp(-(l / 80) ** 2)
    s = info_scores(P * Ea, Ea, P * Ea)                   # conditional mean: Ef = C = P Ea
    assert np.allclose(s["R"], P) and np.allclose(s["FI"], P) and np.allclose(s["beta"], 1)
    assert np.allclose(s["IE2"] + s["NE2"], Ea - 2 * P * Ea + P * Ea)   # |f - a|^2 = Ef - 2C + Ea
    s2 = info_scores(Ea, Ea, P * Ea)                       # ideal sampler: Ef = Ea, C = P Ea
    assert np.allclose(s2["R"], 1) and float(s2["SFI"]) == 1.0 and float(s2["SII"]) == pytest.approx(float(s["SII"]))


def test_activity_position():
    assert activity_position(0.3, 0.3) == 0.0                # conditional mean: R = FI
    assert activity_position(1.0, 0.3) == pytest.approx(1)   # ideal sampler: R = 1
