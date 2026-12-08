"""The evaluation capabilities on small hand-made inputs: SFS from one ensemble, the report card, the ERA5 builder's
helpers, the demo's storm calendar and the genesis summary of empty groups. The examples on the full demo are in
test_demo.py (slow)."""
import datetime as dt
import json

import numpy as np
import pytest

from wxfidelity.config import load_config
from wxfidelity.sfs import P_MAX, feasibility, predictable_fraction

DAYS = [1, 3, 5, 7, 10, 15]
L = np.arange(360.0)


def _Ea():
    return np.tile((L + 1.0) ** -1.5, (len(DAYS), 1))


def _P(day):
    return np.exp(-(L / (200 * np.exp(-day / 4) + 12)) ** 2)


# ------------------------------------------------------------------------------------------- SFS
def test_predictable_fraction_clips():
    Ea = np.ones(4)
    assert np.allclose(predictable_fraction([-0.2, 0.3, 1.0, 2.0], Ea), [0.0, 0.3, P_MAX, P_MAX])


def test_feasibility_from_one_ensemble():
    Ea = _Ea()
    P = np.array([_P(d) for d in DAYS])
    f = feasibility(predictable_fraction(P * Ea, Ea), Ea, DAYS)
    assert f[1]["info_rel_day1"] == pytest.approx(1.0)
    for d in DAYS:
        c = f[d]
        assert c["SFI_distributional"] == pytest.approx(1.0)
        assert 0 <= c["SFI_point"] <= 1 and 0 < c["SII"] <= 1           # SFI is clipped at 0
        assert c["SFS_distributional"] >= c["SFS_point"]               # a distributional objective is never less feasible
    assert f[15]["SII"] < f[5]["SII"] < f[1]["SII"]                   # less predictable, lower ceilings
    assert f[15]["SFS_point"] < f[1]["SFS_point"] and f[1]["SFI_point"] > f[15]["SFI_point"]
    full = feasibility(np.full_like(Ea, P_MAX), Ea, DAYS)              # everything predictable: ceilings near 1
    assert full[5]["SII"] == pytest.approx(P_MAX) and full[5]["SFI_point"] > 0.99


# ------------------------------------------------------------------------------------------- report card
def _tables(root, models=("alpha", "beta", "gamma")):
    A = root / "aggregate_a"; A.mkdir(parents=True)
    vals = {"alpha": 0.9, "beta": 0.9, "gamma": 0.6}
    T = {}
    for i, m in enumerate(models):
        v = vals[m]; R = np.tile(np.linspace(1, v, 360), (6, 1)); FI = np.tile(_P(5), (6, 1))
        T[f"{m}/m000"] = {"model": m, "family": "point", "n_dates": 3, "n_members": 1,
                          "SFI_u500": [v] * 6, "SII_u500": [0.7 + 0.01 * i] * 6, "l_eff_u500": [v] * 6, "l_info_u500": [0.1] * 6,
                          "FI_band_u500": [0.7] * 6, "sigma_pos_km_u500": [100.0 - 10 * i] * 6, "R_u500": R.tolist(), "FI_u500": FI.tolist(),
                          "bal_geostrophy_rel_era5": [1.0 + 0.1 * i] * 6, "bal_divergence_rel_era5": [0.8] * 6,
                          "bal_snap_120_rel_era5": [1.0, 0.8, 1.0 - 0.1 * i, 1.0], "ASI": 0.9 - 0.1 * i,
                          "KE_ratio_era5": [1.0 - 0.02 * i * k for k in range(6)], "tau_d_hours": 36.0 + i}
    (A / "model_tables.json").write_text(json.dumps({"meta": {"days": DAYS}, "tables": T}))
    comps = ["SFI", "SII", "l_eff", "tau_d", "EES", "PCS", "ASI"]
    rows = [{"model": m, **{c: vals[m] for c in comps}, "HMAS7": vals[m], "rank7": 1 if vals[m] == 0.9 else 3,
             "HMAS7_PCSclose": vals[m], "rank7_PCSclose": 1, "HMAS7_scheme_min": vals[m] - 0.01, "HMAS7_scheme_max": vals[m] + 0.01}
            for m in models]
    (A / "hmas_tables.json").write_text(json.dumps({d: {"kendall_W_HMAS7": 0.9, "rows": rows} for d in ("3", "5", "15")}))
    return root


def test_report_card_sections_and_ranks(tmp_path):
    from wxfidelity.report import _rank, collect, markdown, write_report
    cfg = load_config(None, overrides={"paths": {"results": str(_tables(tmp_path / "results"))}}, search=False)
    r = collect(cfg, "beta", day=5)
    assert r["hmas"]["5"]["HMAS"] == pytest.approx(0.9) and r["hmas"]["5"]["of"] == 3
    sfi = r["components"]["SFI"]
    assert sfi["rank"] == 1 and sfi["of"] == 3 and sfi["median"] == pytest.approx(0.9)   # tie with alpha: shared rank 1
    assert r["spectral"]["l_eff"]["value"] == pytest.approx(270)                          # fraction of 300 -> degree
    assert r["spectral"]["position_error_km"]["rank"] == 2                                 # lower is better
    assert r["balance"]["geostrophy_rel_era5"]["rank"] == 2                                # lower is better (as PCS)
    assert r["shared_error"]["available"] is False and r["cyclones"] == {}
    md = markdown(r)
    for h in ("# Report card", "## Holistic Model Assessment Score", "## The seven components", "## Activity and information",
              "## Balance and energy", "## Shared error"):
        assert h in md
    assert _rank({"a": 1.0, "b": 1.0, "c": 0.5}, "b") == (1, 3)
    assert _rank({"a": 1.0, "b": 2.0, "c": np.nan}, "b", higher_better=False) == (2, 2)
    p = write_report(cfg, "beta", with_figures=False)
    assert p.exists() and json.loads((p.parent / "report.json").read_text())["model"] == "beta"
    with pytest.raises(KeyError):
        collect(cfg, "delta")


def test_report_card_figures(tmp_path):
    pytest.importorskip("matplotlib")
    from wxfidelity.report import write_report
    cfg = load_config(None, overrides={"paths": {"results": str(_tables(tmp_path / "results"))}}, search=False)
    p = write_report(cfg, "gamma", out=tmp_path / "card")
    assert {"components.png", "spectra.png", "energy_balance.png"} <= {f.name for f in p.parent.iterdir()}


# ------------------------------------------------------------------------------------------- genesis summary
def test_genesis_fractions_of_empty_groups():
    from wxfidelity.cyclones.summary import _frac
    assert _frac(1, 4) == 0.25 and np.isnan(_frac(0, 0))


# ------------------------------------------------------------------------------------------- ERA5 builder helpers
def test_era5_builder_helpers():
    from wxfidelity.prepare import era5
    t = dt.datetime(2024, 1, 10)
    assert all(era5.parse_init(s) == t for s in ("2024-01-10", "20240110T000000Z", "2024-01-10T00", "20240110"))
    assert era5.tag(t) == "20240110T000000Z"
    assert era5.raw_url("geopotential", 850, t.date()).endswith("raw/date-variable-pressure_level/2024/01/10/geopotential/850.nc")
    assert era5.raw_url("surface_pressure", None, t.date()).endswith("raw/date-variable-single_level/2024/01/10/surface_pressure/surface.nc")
    need = era5.needed_days(["2024-01-10"])
    assert sorted(need) == [0, 6, 12, 18] and len(need[0]) == 16 and len(need[6]) == 15 and min(need[0]) == 10
    assert set(era5.KINDS) == {"verification", "tc_surface", "balance"}
    assert list(era5.BALANCE) == ["u850", "v850", "z850", "t500", "t600", "t700", "q500", "q600", "q850", "sp"]
    with pytest.raises(ValueError):
        era5.parse_init("10 Jan 2024")


# ------------------------------------------------------------------------------------------- demo calendar
def test_demo_storm_calendar(tmp_path):
    from wxfidelity import demo
    from wxfidelity.cyclones.match import load_ibtracs
    demo._write_ibtracs(tmp_path / "ibtracs.csv")
    storms = load_ibtracs(tmp_path / "ibtracs.csv")
    assert len(storms) == len(demo.STORMS)                              # one fixed SID per storm
    for init in demo.INITS:
        t0 = dt.datetime.strptime(init, "%Y%m%dT%H%M%SZ")
        lags = [(s["genesis"][0] - t0).total_seconds() / 3600 for s in storms.values()]
        present = [s for s in storms.values() if any(p[0] == t0 for p in s["pts"])]
        assert sum(6 <= g <= 216 for g in lags) >= 2 and len(present) >= 1
    for s in demo.STORMS:                                               # every track stays over the demo's ocean
        for h in range(s[2], s[3] + 1, 6):
            la, lo = demo._storm_position(s, h)
            assert np.cos(2 * np.deg2rad(lo)) * np.cos(np.deg2rad(la)) <= 0.25
    P = demo.predictable_fraction(120)
    assert P[0] == pytest.approx(1) and np.all(np.diff(P) <= 0)


def test_demo_storms_are_in_the_pressure_field():
    from wxfidelity import demo

    class Zeros(dict):
        def __missing__(self, k):
            return np.zeros((721, 1440))
    a = {k: np.zeros((721, 1440)) for k in demo.DRAWN}
    rng = np.random.default_rng(0)
    for t0 in (demo._hours(i) for i in demo.INITS):
        f, _ = demo._object_fields(Zeros(), a, a, 1.0, 0, 1.0, 0.0, rng, t0)
        for s in demo.STORMS:
            name, _b, h0, h1, *_t, depth, _p = s
            if h0 <= t0 <= h1:                                          # every storm present at a start date is a low
                la, lo = demo._storm_position(s, t0)
                i, j = int(round((90 - la) * 4)), int(round(lo * 4)) % 1440
                assert f["msl"][i, j] == pytest.approx(-depth, rel=0.02), name

