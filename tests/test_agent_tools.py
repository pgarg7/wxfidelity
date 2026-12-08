"""The agent-facing commands: init, validate, doctor, convert, the forecast writer and the exit codes."""
import json

import numpy as np
import pytest

from wxfidelity.config import load_config
from wxfidelity.constants import LAT, LON

nc = pytest.importorskip("netCDF4")
LEADS = [0, 6, 12]


def _fields(scale=1.0):
    la = np.deg2rad(LAT)[:, None]; lo = np.deg2rad(LON)[None, :]
    wave = np.cos(la) * np.cos(3 * lo)
    base = {"z500": 5500 + 150 * wave, "t2m": 285 + 10 * wave, "u500": 10 + 5 * wave, "v500": 2 * wave, "t850": 270 + 8 * wave,
            "q700": 0.003 + 0.001 * wave, "msl": 101300 + 800 * wave, "u10m": 3 * wave, "v10m": 2 * wave}
    snap = {"u850": 5 * wave, "v850": 2 * wave, "z850": 1450 + 50 * wave, "t500": 255 + 5 * wave, "t600": 262 + 5 * wave,
            "t700": 270 + 5 * wave, "q500": 0.001 + 0.0005 * wave, "q600": 0.002 + 0.0005 * wave, "q850": 0.006 + 0.001 * wave}
    return base, snap


def _write(path, leads=LEADS, snapshots=True):
    from wxfidelity.io.forecast_file import FORECAST_VARS, SNAPSHOT_VARS, ForecastWriter
    base, snap = _fields()
    snap_leads = [h for h in (72, 120, 360) if h in leads]
    snapshots = snapshots and bool(snap_leads)
    with ForecastWriter(path, FORECAST_VARS, leads, SNAPSHOT_VARS if snapshots else (), snap_leads=snap_leads or (72,)) as w:
        for h in leads:
            w.write(h, base, snap if h in snap_leads else None)
    return path


def test_forecast_writer_is_atomic(tmp_path):
    from wxfidelity.io.forecast_file import ForecastWriter
    p = tmp_path / "f.nc"
    with pytest.raises(RuntimeError):
        with ForecastWriter(p, ("z500",), [0]) as w:
            raise RuntimeError("interrupted")
    assert not p.exists() and not (tmp_path / "f.nc.partial").exists()
    _write(p)
    with nc.Dataset(p) as d:
        assert list(d["lead_hours"][:]) == LEADS and d["z500"].units == "m"


# ------------------------------------------------------------------------------------------------ validate
@pytest.mark.parametrize("fault, expect", [
    (lambda d: d["z500"].__setitem__(slice(None), d["z500"][:] * 9.80665), "divide by 9.80665"),
    (lambda d: d["msl"].__setitem__(slice(None), d["msl"][:] / 100), "hPa"),
    (lambda d: d["t850"].__setitem__(slice(None), d["t850"][:] - 273.15), "Celsius"),
    (lambda d: d["q700"].__setitem__(slice(None), d["q700"][:] * 1000), "g/kg"),
    (lambda d: d["u500"].__setitem__(slice(None), 0.0), "constant"),
    (lambda d: d["longitude"].__setitem__(slice(None), np.arange(1440) * 0.25 - 180), "roll longitudes"),
    (lambda d: d["lead_hours"].__setitem__(slice(None), [0, 6, 18]), "every 6 h"),
    (lambda d: d["lead_hours"].__setitem__(slice(None), [0, 3, 6]), "every 6 h"),
])
def test_validate_catches_each_fault(tmp_path, fault, expect):
    from wxfidelity.validate import check_file
    p = _write(tmp_path / "f.nc")
    fs, _ = check_file(p, "f.nc", LEADS)
    assert not [f for f in fs if f.severity == "error"]             # the clean file passes
    with nc.Dataset(p, "a") as d:
        fault(d)
    fs, _ = check_file(p, "f.nc", LEADS)
    assert any(f.severity == "error" and (expect in f.fix or expect in f.message) for f in fs), [(f.message, f.fix) for f in fs]


def test_validate_short_forecast_and_missing_group(tmp_path):
    from wxfidelity.validate import check_file
    fs, _ = check_file(_write(tmp_path / "a.nc", leads=[0, 6, 12], snapshots=False), "a.nc", list(range(0, 361, 6)))
    msgs = " ".join(f.message for f in fs)
    assert "end at 12 h" in msgs and "no HMAS" in msgs and "physical_balance_snapshots" in msgs
    assert not [f for f in fs if f.severity == "error"]          # shorter forecasts are accepted (with a warning)


def test_validate_store_and_registry(tmp_path):
    from wxfidelity.validate import validate
    cfg = load_config(None, overrides={"forecasts": {"url": str(tmp_path)},
                                       "registry": {"add": [{"name": "mine", "label": "Mine", "objective": "distributional"}]}}, search=False)
    init = cfg.registry.inits[0]
    _write(tmp_path / "mine" / f"mine_{init}_m000.nc")
    r = validate(cfg, "mine", inits=[init, cfg.registry.inits[1]], values="none")
    assert not r["ok"] and r["start_dates_with_files"] == 1
    assert any("no files for 1 of 2 start dates" in f["message"] for f in r["findings"])
    assert any("one member" in f["message"] for f in r["findings"])                       # distributional with 1 member
    assert any("not in the registry" in f["message"] for f in validate(cfg, "other", inits=[init])["findings"])


# ------------------------------------------------------------------------------------------------ doctor and init
def test_doctor_on_empty_folders(tmp_path):
    from wxfidelity.doctor import _ranges, doctor
    cfg = load_config(None, overrides={"paths": {"results": str(tmp_path / "r"), "reference": str(tmp_path / "ref"), "era5": str(tmp_path / "e")},
                                       "forecasts": {"url": str(tmp_path / "f")},
                                       "registry": {"add": [{"name": "mine", "label": "Mine", "objective": "point"}]}}, search=False)
    r = doctor(cfg, inits=cfg.registry.inits[:1])
    assert set(r) >= {"environment", "settings", "inputs", "forecasts", "outputs", "next_steps", "ready"} and not r["ready"]
    cmds = [s["command"] for s in r["next_steps"]]
    assert any(c.startswith("wxfidelity prepare era5 --inits") for c in cmds) and any(c.startswith("wxfidelity convert") for c in cmds)
    era5 = [s for s in r["next_steps"] if s["command"].startswith("wxfidelity prepare era5")][0]
    assert era5["download_gb"] == pytest.approx(8.67, abs=0.1) and era5["needs_confirmation"]
    assert r["settings"]["added"] == ["mine"]
    json.dumps(r, default=str)
    assert _ranges([1, 2, 3, 7, 9, 10]) == "1-3,7,9-10"


def test_init_writes_a_loadable_config(tmp_path, capsys):
    from wxfidelity.cli import main
    main(["init", "--dir", str(tmp_path), "--model", "abc1", "--objective", "distributional", "--device", "cpu"])
    cfg = load_config(tmp_path / "wxfidelity.toml")
    assert cfg.added == ("abc1",) and cfg.registry["abc1"].objective == "distributional" and cfg.numerics.device == "cpu"
    with pytest.raises(SystemExit) as e:                               # refuses to overwrite
        main(["init", "--dir", str(tmp_path), "--model", "abc1"])
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:                               # bad name: usage error
        main(["init", "--dir", str(tmp_path / "x"), "--model", "my_model"])
    assert e.value.code == 2
    bad = tmp_path / "bad.toml"; bad.write_text("[paths\n")
    with pytest.raises(SystemExit) as e:                               # broken settings: exit 2
        main(["--config", str(bad), "doctor"])
    assert e.value.code == 2


# ------------------------------------------------------------------------------------------------ convert
def _wb2_like():
    """A WeatherBench-2-style dataset: long names, levels, ascending latitudes, longitudes -180..180, geopotential, hPa,
    deg C; three leads of one start date."""
    xr = pytest.importorskip("xarray")
    base, snap = _fields()
    lev = [500, 600, 700, 850]
    f = lambda a: np.roll(a[::-1, :], 720, axis=-1)                    # to south->north and -180..180
    lv = lambda q, s=1.0: np.stack([np.stack([f({**base, **snap}.get(f"{q}{L}", np.full((721, 1440), np.nan)) * s) for L in lev])] * 3)
    t = np.array(["2024-01-10T00"], "datetime64[ns]"); lt = np.array(LEADS, "timedelta64[h]").astype("timedelta64[ns]")
    d3, d2 = ("time", "prediction_timedelta", "level", "latitude", "longitude"), ("time", "prediction_timedelta", "latitude", "longitude")
    ds = xr.Dataset({"geopotential": (d3, lv("z", 9.80665)[None], {"units": "m**2 s**-2"}), "temperature": (d3, lv("t")[None]),
                     "u_component_of_wind": (d3, lv("u")[None]), "v_component_of_wind": (d3, lv("v")[None]),
                     "specific_humidity": (d3, lv("q")[None]),
                     "2m_temperature": (d2, np.stack([f(base["t2m"] - 273.15)] * 3)[None], {"units": "degC"}),
                     "10m_u_component_of_wind": (d2, np.stack([f(base["u10m"])] * 3)[None]),
                     "10m_v_component_of_wind": (d2, np.stack([f(base["v10m"])] * 3)[None]),
                     "mean_sea_level_pressure": (d2, np.stack([f(base["msl"] / 100)] * 3)[None], {"units": "hPa"})},
                    coords={"time": t, "prediction_timedelta": lt, "level": lev, "latitude": LAT[::-1],
                            "longitude": np.roll((LON + 180) % 360 - 180, 720)})
    return ds


def test_convert_round_trip(tmp_path):
    from wxfidelity.convert import ConvertError, Source, convert, plan
    ds = _wb2_like()
    cfg = load_config(None, overrides={"paths": {"era5": str(tmp_path / "e")}}, search=False)
    src = [Source(ds, "wb2")]
    p = plan(cfg, "mine", src)                                         # a 12-h forecast is accepted, with a note
    assert p.leads == [0.0, 6.0, 12.0] and any("end at 12 h" in w for w in p.warnings)
    with pytest.raises(ConvertError, match="without gaps"):            # gaps are refused
        plan(cfg, "mine", [Source(ds.isel(prediction_timedelta=[0, 2]), "gappy")])
    r = convert(cfg, "mine", src, out=tmp_path / "out")
    assert r["grid"]["latitudes_flipped"] and r["grid"]["longitudes_rolled"]
    assert r["units"]["z500"]["note"].startswith("geopotential") and r["units"]["msl"]["note"].startswith("hPa")
    assert r["units"]["t2m"]["note"].startswith("deg C") and not r["snapshots"]          # no snapshot lead in 0..12 h
    base, _ = _fields()
    with nc.Dataset(r["written"][0]) as d:
        assert np.allclose(d["latitude"][:], LAT) and np.allclose(d["longitude"][:], LON)
        for v, a in base.items():
            assert np.allclose(d[v][1], a, rtol=1e-6, atol=1e-6), v
        assert "conversion_json" in d.ncattrs()


def test_convert_names_missing_variables(tmp_path):
    from wxfidelity.convert import ConvertError, Source, plan
    ds = _wb2_like().drop_vars("specific_humidity")
    cfg = load_config(None, overrides={"paths": {"era5": str(tmp_path / "e")}}, search=False)
    with pytest.raises(ConvertError, match="--map q700="):
        plan(cfg, "mine", [Source(ds, "wb2")], allow_short=True)
    full = _wb2_like()
    with pytest.raises(ConvertError, match="0.25 deg"):
        plan(cfg, "mine", [Source(full.isel(latitude=slice(None, None, 4), longitude=slice(None, None, 4)), "coarse")], allow_short=True)


def test_prepare_dry_run_never_downloads(tmp_path, monkeypatch, capsys):
    """Options after the action, including --dry-run, are parsed; a dry run never builds anything."""
    from wxfidelity.cli import main
    from wxfidelity.prepare import era5
    monkeypatch.setattr(era5, "build", lambda *a, **k: (_ for _ in ()).throw(AssertionError("downloaded in a dry run")))
    cfgfile = tmp_path / "wxfidelity.toml"
    cfgfile.write_text(f'[paths]\nresults = "{tmp_path}/r"\nreference = "{tmp_path}/ref"\nera5 = "{tmp_path}/e"\n')
    init = load_config(cfgfile).registry.inits[0]
    main(["--config", str(cfgfile), "prepare", "era5", "--inits", init, "--dry-run"])
    main(["--config", str(cfgfile), "prepare", "--dry-run", "era5", "--inits", init])
    out = capsys.readouterr().out
    assert "prepare era5 --inits " + init in out and "dry run" in out
    with pytest.raises(SystemExit) as e:                               # unknown options are errors, not ignored
        main(["--config", str(cfgfile), "prepare", "era5", "--bogus", init])
    assert e.value.code == 2

