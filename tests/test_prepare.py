"""Data preparation, offline: the reference fit on synthetic moments, the calendar conventions, date-selection inputs."""
import numpy as np
import pytest

pytest.importorskip("numcodecs"); pytest.importorskip("requests"); pytest.importorskip("zarr")

from wxfidelity.config import config_from_dict               # noqa: E402
from wxfidelity.prepare import reference as br               # noqa: E402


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
    from wxfidelity.prepare import select_dates as sd
    cfg = config_from_dict({"paths": {"results": str(tmp_path / "r"), "reference": str(tmp_path / "ref")}})
    sd.configure(cfg)
    assert len(sd.PRIOR_STUDY_DATES) == 32 and sd.IBTRACS == tmp_path / "ref" / "ibtracs.csv"
    assert sd.OUT_DIR == tmp_path / "r" / "screening"


def test_assets_are_pinned():
    from wxfidelity.prepare import assets
    assert "2.1.5" in assets.LIBERATION_URL and "/v5.1.2/" in assets.NATURAL_EARTH_URL
    assert len(assets.NATURAL_EARTH_LAYERS) == 4


def test_records_of_other_periods(tmp_path, monkeypatch):
    """The local records over other periods of years: the extremes of each period's years over the 15-day window, each
    calendar day read once, and files with other periods rebuilt."""
    br.configure(config_from_dict({"paths": {"reference": str(tmp_path)}}))
    monkeypatch.setattr(br, "NLAT", 2); monkeypatch.setattr(br, "NLON", 3)
    assert br.parse_periods("1979-2015, 1990-2023,1979-2015") == [(1979, 2015), (1990, 2023)]
    with pytest.raises(ValueError):
        br.parse_periods("2020-2010")
    assert br.valid_days(["20240110T000000Z"]) == list(range(11, 21))
    assert br.valid_days(["20241225T000000Z"]) == [1, 2, 3, 4] + list(range(361, 367))                  # across the turn of a leap year

    read = []

    def field(variable, when):                              # a field that warms by 0.1 K per year and has a seasonal cycle
        read.append(when)
        return np.full((2, 3), 280.0 + 0.1 * (when.year - 2000) + 0.01 * when.timetuple().tm_yday, np.float32)
    monkeypatch.setattr(br, "read_field", field)
    periods = [(1990, 1999), (1990, 2004)]
    log = br.records([100, 101], 0, periods, jobs=1, threads=2)
    assert len(log) == 2 and len(read) == 16 * 15            # days 93-108 once each, 15 years each
    with np.load(br.RECORDS / "d100_h00.npz") as r:
        assert r["periods"].tolist() == [[1990, 1999], [1990, 2004]] and r["tmax"].shape == (2, 2, 3)
        assert np.allclose(r["tmax"][0], 280.0 - 0.1 + 1.07) and np.allclose(r["tmax"][1], 280.0 + 0.4 + 1.07)      # warmest year, last day of the window
        assert np.allclose(r["tmin"], 280.0 - 1.0 + 0.93)                                                           # the first year, first day
    n = len(read); assert all(x.get("reused") for x in br.records([100], 0, periods, jobs=1)) and len(read) == n     # kept
    assert not br.records([100], 0, [(1990, 1999)], jobs=1)[0].get("reused")                                        # other periods: rebuilt
