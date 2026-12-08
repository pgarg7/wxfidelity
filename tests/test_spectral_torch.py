"""Spherical-harmonic spectra and the GPU score twins (needs the [stages] extra; uses a GPU if there is one)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
th = pytest.importorskip("torch_harmonics")

from wxfidelity.constants import LMAX, G, LAT, LON, OMEGA                     # noqa: E402
from wxfidelity.scores import bonavita_geer, info_scores, fit_position_sigma  # noqa: E402
from wxfidelity.scores import acc, balance_residuals, rmse                    # noqa: E402
from wxfidelity.sphere import area_mean                                   # noqa: E402
from wxfidelity.sphere.sht import Spectral                                # noqa: E402

pytestmark = pytest.mark.torch
DEV = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def sp():
    return Spectral(device=DEV)


def test_parseval_and_degree_placement(sp):
    rng = np.random.default_rng(3)
    isht = th.InverseRealSHT(721, 1440, lmax=LMAX, mmax=LMAX, grid="equiangular", norm="ortho").to(DEV).double()
    c = torch.zeros(LMAX, LMAX, dtype=torch.complex128, device=DEV)
    for l, m in [(3, 1), (40, 7), (150, 0), (300, 250)]:
        c[l, m] = complex(rng.normal(), rng.normal()) if m else rng.normal()
    x = isht(c).cpu().numpy()
    E = sp.energy(sp.coeffs(x))
    assert abs(E.sum() / area_mean(x ** 2) - 1) < 1e-3
    assert set(np.where(E > 1e-6 * E.max())[0]) == {3, 40, 150, 300}
    E64 = Spectral(device=DEV, dtype="float64").energy(Spectral(device=DEV, dtype="float64").coeffs(x))
    assert abs(E64.sum() / area_mean(x ** 2) - 1) < 1e-3 and np.allclose(E64, E, rtol=1e-4, atol=1e-9 * E.max())


def test_theorem1_identities_on_synthetic_spectra(sp):
    """Conditional mean: R = FI = P, beta = 1; ideal sampler: R = 1, FI = P, same SII, larger l_eff."""
    gen = torch.Generator(device=DEV).manual_seed(3)
    nl, n = LMAX, 32
    P = np.clip(np.exp(-(np.arange(nl) / 80.0) ** 2), 1e-6, 1)
    mask = torch.tril(torch.ones(nl, nl, device=DEV, dtype=torch.bool))
    amp = torch.tensor((np.arange(nl) + 1.0) ** -1.5, device=DEV)[:, None]
    sP, s1P = torch.tensor(np.sqrt(P), device=DEV)[:, None], torch.tensor(np.sqrt(1 - P), device=DEV)[:, None]
    rnd = lambda: torch.complex(torch.randn(n, nl, nl, device=DEV, dtype=torch.float64, generator=gen),
                                torch.randn(n, nl, nl, device=DEV, dtype=torch.float64, generator=gen))
    cmu, ceps, ceps2 = rnd() * amp * sP * mask, rnd() * amp * s1P * mask, rnd() * amp * s1P * mask
    ca = cmu + ceps
    Ea, Ef, C = sp.energy(ca).mean(0), sp.energy(cmu).mean(0), sp.cross(cmu, ca).mean(0)
    s = info_scores(Ef, Ea, C)
    band, strong = slice(5, 150), slice(5, 110)
    assert np.allclose(s["R"][band], P[band], rtol=0.1, atol=0.015)
    assert np.allclose(s["FI"][band], P[band], rtol=0.1, atol=0.015)
    assert np.allclose(s["beta"][strong], 1, atol=0.1)
    assert np.allclose(s["IE2"] + s["NE2"], sp.energy(cmu - ca).mean(0), rtol=1e-6)
    cs = cmu + ceps2
    s2 = info_scores(sp.energy(cs).mean(0), Ea, sp.cross(cs, ca).mean(0))
    assert np.allclose(s2["R"][band], 1, atol=0.12)
    assert float(s2["SFI"]) > float(s["SFI"]) and abs(float(s2["SII"]) - float(s["SII"])) < 0.04
    assert float(s2["l_eff"]) > float(s["l_eff"]) and abs(float(s2["l_info"]) - float(s["l_info"])) <= 0.02
    assert abs(fit_position_sigma(s["R"]) * 80.0 - 1) < 0.1


def test_torch_twins_match_numpy():
    from wxfidelity.backends import torch_ops as T
    rng = np.random.default_rng(5)
    shape = (2, 721, 1440)
    a = rng.normal(size=shape); f = 0.6 * a + 0.5 * rng.normal(size=shape); clim = 0.1 * rng.normal(size=shape)
    t = lambda x: torch.tensor(x, dtype=torch.float64, device=DEV)
    rows = (np.abs(LAT) >= 20).astype(float)
    for got, ref in [(T.rmse(t(f), t(a)), rmse(f, a)), (T.acc(t(f), t(a), t(clim), rows), acc(f, a, clim, rows))]:
        assert np.allclose(got.cpu().numpy(), ref, rtol=1e-10, atol=0)
    bt, bn = T.bonavita_geer(t(f), t(a), t(clim)), bonavita_geer(f, a, clim)
    assert all(np.allclose(bt[k].cpu().numpy(), bn[k], rtol=1e-10) for k in bn)
    latr, lonr = np.deg2rad(LAT)[:, None], np.deg2rad(LON)[None, :]
    z = 5500 + 100 * np.cos(3 * lonr) * np.cos(latr) ** 2 * np.sin(2 * latr) + rng.normal(size=(721, 1440))
    u, v = 10 * rng.normal(size=z.shape), 10 * rng.normal(size=z.shape)
    extra = {f"t{p}": 260 + rng.normal(size=z.shape) for p in (500, 600, 700, 850)}
    extra |= {f"q{p}": 0.004 * np.abs(rng.normal(size=z.shape)) for p in (500, 600, 700, 850)}
    extra |= {"u850": 0.8 * u, "v850": 0.8 * v, "z850": z - 4200}
    for tw in ("T", "Tv"):
        rn = balance_residuals(z, u, v, extra, thermal_wind_temperature=tw)
        rt = T.balance_residuals(t(z), t(u), t(v), {k: t(x) for k, x in extra.items()}, thermal_wind_temperature=tw)
        assert all(np.allclose(rt[k].cpu().numpy(), rn[k], rtol=1e-10) for k in rn)
