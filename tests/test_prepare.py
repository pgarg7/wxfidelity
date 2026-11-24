"""Data preparation, offline: the reference fit on synthetic moments, the calendar conventions, date-selection inputs."""
import numpy as np
import pytest

pytest.importorskip("numcodecs"); pytest.importorskip("requests"); pytest.importorskip("zarr")

from hmas.config import config_from_dict                     # noqa: E402
from hmas.prepare import reference as br                     # noqa: E402


def test_calendar_conventions():
    assert br.window(1) == [360, 361, 362, 363, 364, 365, 366, 1, 2, 3, 4, 5, 6, 7, 8]
    assert br.calendar_time(2023, 366, 0) is None and br.calendar_time(2024, 366, 6).day == 31


def test_reference_recovers_a_linear_trend(tmp_path, monkeypatch):
    br.configure(config_from_dict({"paths": {"reference": str(tmp_path)}}))
    monkeypatch.setattr(br, "NLAT", 3); monkeypatch.setattr(br, "NLON", 4)
    rng = np.random.default_rng(0)
    years = np.array(br.YEARS); x = (years - br.CENTRE_YEAR).astype(float)
    trend = 0.03
    br.MOMENTS.mkdir(parents=True)
    for d in br.window(100):
        T = 280 + 0.01 * (d - 100) + trend * x[:, None, None] + rng.normal(0, 0.5, (len(x), 3, 4))
        dT = T - T.mean(0); dx = (x - x.mean())[:, None, None]
        np.savez(br.MOMENTS / f"d{d:03d}_h00.npz", n=np.int32(len(x)), xbar=np.float64(x.mean()), sxx=np.float64(((x - x.mean()) ** 2).sum()),
                 mean=T.mean(0).astype(np.float32), cxy=(dx * dT).sum(0).astype(np.float32), m2=(dT * dT).sum(0).astype(np.float32),
                 tmin=T.min(0).astype(np.float32), tmax=T.max(0).astype(np.float32), years=years.astype(np.int32))
    br.reference(100, 0)
    with np.load(br.REFERENCE / "d100_h00.npz") as r:
        assert np.allclose(r["b"], trend, atol=0.01) and np.allclose(r["sigma"], 0.5, atol=0.05)
        assert np.allclose(r["a"], 280, atol=0.1) and int(r["centre_year"]) == 2007


def test_date_selection_inputs(tmp_path):
    from hmas.prepare import select_dates as sd
    cfg = config_from_dict({"paths": {"results": str(tmp_path / "r"), "reference": str(tmp_path / "ref")}})
    sd.configure(cfg)
    assert len(sd.PRIOR_STUDY_DATES) == 32 and sd.IBTRACS == tmp_path / "ref" / "ibtracs.csv"
    assert sd.OUT_DIR == tmp_path / "r" / "screening"


def test_assets_are_pinned():
    from hmas.prepare import assets
    assert "2.1.5" in assets.LIBERATION_URL and "/v5.1.2/" in assets.NATURAL_EARTH_URL
    assert len(assets.NATURAL_EARTH_LAYERS) == 4
