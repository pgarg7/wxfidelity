"""The table steps on small hand-built inputs."""
import json

import numpy as np
import pytest

from wxfidelity.composite import SCHEMES7, W6, W7, hmas_score, pcs_scores
from wxfidelity.cyclones import gcd_deg, wind_filter
from wxfidelity.sfs import ceilings, pareto_front, sfi_from_ratio
from wxfidelity.validation import compare_json


def test_weights():
    assert sum(W7.values()) == pytest.approx(1) and sum(W6.values()) == pytest.approx(1)
    assert all(sum(w.values()) == pytest.approx(1) for w in SCHEMES7.values())
    assert set(W7) == {"SFI", "SII", "l_eff", "tau_d", "EES", "PCS", "ASI"}
    assert hmas_score({k: 1.0 for k in W7}) == pytest.approx(1)
    assert np.isnan(hmas_score({**{k: 1.0 for k in W7}, "SII": np.nan}))          # no renormalisation


def test_pcs_scaling():
    assert pcs_scores([1, 1, 1]) == (0.5, 1.0)            # ERA5 itself: PCS 0.5, closeness 1
    assert pcs_scores([2, 2, 2])[0] == 0.0 and pcs_scores([0, 0, 0])[0] == 1.0
    assert pcs_scores([np.e, 1 / np.e, 1])[1] == pytest.approx(1 / 3)


def test_pareto_front():
    X = np.array([[1, 1], [0.5, 2], [0.4, 0.4], [1, 1]])
    assert pareto_front(X, ["a", "b", "c", "d"]) == ["a", "b", "d"]


def test_sfs_ceilings():
    Ea = np.ones(360); P = np.full(360, 0.5)
    c = ceilings(P, Ea)
    assert c["SII"] == pytest.approx(0.5) and c["SFI_distributional"] == 1.0
    assert c["SFI_point"] == pytest.approx(sfi_from_ratio(P)) and c["info_nats"] == pytest.approx(200 * 0.5 * np.log(2))


def test_cyclone_geometry_and_wind_filter():
    assert gcd_deg(0, 0, 0, 90) == pytest.approx(90) and gcd_deg(10, 20, 10, 20) == pytest.approx(0, abs=1e-6)
    strong = {"truncated": False, "nodes": [{"wind": 15.0}] * 12}
    weak = {"truncated": False, "nodes": [{"wind": 11.0}] * 12}
    short = {"truncated": True, "nodes": [{"wind": 13.0}] * 4}
    assert wind_filter([strong, weak, short], 12.0) == [strong, short]


def test_compare_json(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"x": [1.0, float("nan")], "y": "s"})); b.write_text(json.dumps({"x": [1.0, float("nan")], "y": "s"}))
    assert compare_json(a, b).identical_bytes
    a.write_text(json.dumps({"x": [1.0 + 1e-13, float("nan")], "y": "s"}))
    r = compare_json(a, b)
    assert not r.ok and compare_json(a, b, rtol=1e-12).ok


def test_thermal_wind_term_uses_the_snapshot_of_the_hmas_day():
    from wxfidelity.composite import components
    t = {"family": "point", "SFI_u500": [1, 1, 1], "SII_u500": [1, 1, 1], "l_eff_u500": [1, 1, 1], "tau_d_hours": 36.0, "ASI": 0.9,
         "bal_divergence_rel_era5": [1.0, 1.0, 1.0], "bal_geostrophy_rel_era5": [1.0, 1.0, 1.0],
         "bal_snap_72_rel_era5": [1, 1, 0.4, 1], "bal_snap_120_rel_era5": [1, 1, 1.0, 1], "bal_snap_360_rel_era5": [1, 1, 2.0, 1]}
    MT = {"meta": {"days": [3, 5, 15]}, "tables": {"x/m000": t, "era5": {}}}
    ET = {"meta": {"days": list(range(1, 11))}, "tables": {"x/m000": {"t2m_warm_all_regions_FI": [0.7] * 10, "t2m_cold_all_regions_FI": [0.7] * 10}}}
    pcs = lambda day, **kw: components(MT, ET, day, **kw)["x/m000"]["PCS"]
    assert pcs(3) == pytest.approx((0.5 + 0.5 + 0.8) / 3) and pcs(5) == pytest.approx(0.5) and pcs(15) == pytest.approx((0.5 + 0.5 + 0.0) / 3)
    assert pcs(3, tw_at_day=False) == pcs(15, tw_at_day=False) == pytest.approx(0.5)      # the 120 h snapshot at every day
    del t["bal_snap_360_rel_era5"]
    assert pcs(15) == pytest.approx(0.5)                                                   # no snapshot at that day: the fallback


def test_attribution_chance_level_exact_and_conditional_tests():
    from wxfidelity.attribution import _n_arrangements, adjusted_share, chance_share, exact_tests, holm
    assert chance_share(2, 13) == pytest.approx(1 / 12) and chance_share(4, 13) == pytest.approx(0.25)
    assert adjusted_share(0.25, 4, 13) == pytest.approx(0.0) and adjusted_share(1.0, 2, 13) == pytest.approx(1.0)
    obj = [0] * 8 + [1] * 5                                             # the paper's cohort: 8 point-estimate, 5 distributional
    fam = ["graph", "transformer", "transformer", "transformer", "transformer", "graph", "transformer", "spherical",
           "graph", "spherical", "latent", "latent", "transformer"]
    assert _n_arrangements(obj, fam) == 36 and _n_arrangements(fam, obj) == 10080
    rng = np.random.default_rng(0)
    clean = np.array(obj, float) + 0.01 * rng.normal(size=13)           # a diagnostic set by the objective alone
    noise = rng.normal(size=13)                                         # and one that is pure noise
    ex = exact_tests(np.array([clean, noise]), obj, fam)
    assert ex["n_objective_splits"] == 1287 and ex["n_objective_arrangements_within_family"] == 36
    assert ex["objective_p_exact"][0] == pytest.approx(1 / 1287)        # the most extreme of all splits
    assert ex["objective_given_family_p"][0] == pytest.approx(1 / 36)   # and of all arrangements within the families
    assert ex["objective_given_family"][0] > 0.5 and ex["family_given_objective"][0] < 0.01
    assert ex["objective_p_exact"][1] > 0.05 and 0 <= ex["family_given_objective_p"][1] <= 1
    assert list(holm([0.01, 0.04, 0.03])) == pytest.approx([0.03, 0.06, 0.06]) and list(holm([0.5, 0.9])) == pytest.approx([1.0, 1.0])


def test_eta_squared_of_noise_is_at_its_chance_level():
    from wxfidelity.attribution import chance_share, share
    rng = np.random.default_rng(1); g2 = np.array([0] * 8 + [1] * 5); g4 = np.array([0] * 3 + [1] * 6 + [2] * 2 + [3] * 2)
    e2 = np.mean([share(rng.normal(size=13), g2) for _ in range(4000)]); e4 = np.mean([share(rng.normal(size=13), g4) for _ in range(4000)])
    assert e2 == pytest.approx(chance_share(2, 13), abs=0.01) and e4 == pytest.approx(chance_share(4, 13), abs=0.01)


def test_hmas_reference_forecasts():
    from wxfidelity.composite.reference import energy_envelope_score, hmas, reference_components
    Ea = np.ones(360); P = np.full(360, 0.5)
    ref = reference_components(P, Ea, asi_conditional_mean=0.05, asi_era5=0.9)
    cm, sm, tr = ref["conditional_mean"], ref["ideal_sampler"], ref["era5"]
    assert cm["SII"] == sm["SII"] == pytest.approx(0.5) and cm["SFI"] == pytest.approx(sfi_from_ratio(P))      # one information, two activities
    assert sm["SFI"] == sm["l_eff"] == 1.0 and cm["l_eff"] == 1.0                                               # P = 0.5 never falls below one half
    assert reference_components(np.r_[np.ones(31), np.zeros(329)], Ea, 0.05, 0.9)["conditional_mean"]["l_eff"] == pytest.approx(30 / 300)
    assert tr["PCS"] == 0.5 and tr["tau_d"] is None and cm["PCS"] is None                                       # ERA5 scores 0.5 on balance by construction
    fill = lambda c: {k: (0.75 if v is None else v) for k, v in c.items()}
    assert hmas(fill(sm)) > hmas(fill(cm))                                                                      # the score rewards realism of a realisation
    assert hmas(fill(tr)) < 1.0                                                                                 # and ERA5 itself does not reach 1
    assert energy_envelope_score([0.98, 0.9, 0.6], [0.98, 0.9, 0.55]) == 1.0                                    # between the predicted curve and ERA5
    assert energy_envelope_score([0.98, 0.9, 0.45], [0.98, 0.9, 0.54]) == pytest.approx(1 - np.log(0.54 / 0.45) / np.log(2))
    assert energy_envelope_score([1.0, 1.1, 1.0], [0.98, 0.9, 0.54]) == pytest.approx(1 - np.log(1.1) / np.log(2))


def test_hmas_reference_on_tables_and_a_forecast_missing_from_the_theory_tests(tmp_path, capsys):
    """The whole step on small tables. A forecast that is in hmas_tables.json but not in theory_tests.json (tables
    built for different cohorts) is left out and named, instead of stopping the step."""
    import json

    from wxfidelity.composite import hmas_reference
    from wxfidelity.composite.hmas import COMPONENTS, W7, hmas_score
    from wxfidelity.config import config_from_dict
    cfg = config_from_dict({"paths": {"results": str(tmp_path)}}); A, B = cfg.layout.aggregate_a, cfg.layout.aggregate_b
    A.mkdir(parents=True, exist_ok=True); B.mkdir(parents=True, exist_ok=True); cfg.layout.figures_a.mkdir(parents=True, exist_ok=True)
    days = [1, 3, 5, 7, 10, 15]; rng = np.random.default_rng(3); l = np.arange(360.0)
    P = np.stack([np.exp(-(l / (200 * np.exp(-d / 4) + 12)) ** 2) for d in days]); Ea = np.tile(1 / (1 + l) ** 2, (len(days), 1))
    models = {"smooth": ("point", 0.3, 0.1), "sharp": ("distributional", 0.95, 0.9), "gfs": ("nwp", 0.9, 0.85), "stale": ("point", 0.5, 0.5)}

    def row(m):
        fam, sfi, asi = models[m]
        c = dict(zip(COMPONENTS, [sfi, 0.7, sfi, 0.5 + 0.1 * rng.random(), 0.6, 0.9 - 0.4 * sfi, asi]))
        return {"model": m, "family": fam, **c, "HMAS7": float(hmas_score(c, W7)), "PCS_close": 0.8, "tau_d_hours": 40 + 20 * rng.random()}
    H = {str(d): {"rows": [row(m) for m in models]} for d in (3, 5, 15)} | {"corr_day5": {"SFI_PCS_ci90_over_models": [-0.9, -0.2]}}
    (A / "hmas_tables.json").write_text(json.dumps(H))
    (A / "model_tables.json").write_text(json.dumps({"meta": {"days": days}, "tables": {
        f"{m}/m000": {"rmse_z500_global": (10 * np.sqrt(np.array(days)) * (1 + 0.1 * k)).tolist()} for k, m in enumerate(models)}}))
    (A / "ensemble_tables.json").write_text(json.dumps({"tables": {"sharp": {"P_hat_u500": P.tolist()}}}))
    (A / "era5_spectra.json").write_text(json.dumps({"u500": Ea.tolist()}))
    pred = [0.98, 0.95, 0.89, 0.8, 0.66, 0.54]
    (B / "theory_tests.json").write_text(json.dumps({"p_hat_source": ["sharp"], "energy": {
        "predicted_exact": pred, "ASI_of_predicted_curve": 0.05, "ASI_of_ERA5": 0.9,
        "measured": {"smooth": [0.98, 0.94, 0.86, 0.75, 0.6, 0.45], "sharp": [1.0] * 6, "gfs": [1.0, 1.0, 0.99, 0.99, 0.98, 0.97]}}}))
    from wxfidelity.pipeline import expected_nans
    with expected_nans():                              # three forecasts: some correlations are undefined, as in any tiny cohort
        out = hmas_reference(cfg)
    assert out["left_out"] == ["stale"] and "stale" in capsys.readouterr().out
    v = out["variants"]["5"]
    assert set(v["headline"]["score"]) == {"smooth", "sharp", "gfs"} and v["headline"]["order"][0] == "sharp"
    assert v["headline"]["spearman_with_headline"] == pytest.approx(1.0)
    r = out["reference"]["5"]
    assert r["ideal_sampler"]["HMAS"] > r["conditional_mean"]["HMAS"] and r["ideal_sampler"]["components"]["PCS"] == 0.5
    assert r["era5"]["HMAS_range"][1] - r["era5"]["HMAS_range"][0] == pytest.approx(W7["tau_d"])
    assert out["energy_envelope_score"]["smooth"] == pytest.approx(1 - np.log(0.54 / 0.45) / np.log(2)) and out["energy_envelope_score"]["sharp"] == 1.0
    assert (cfg.layout.figures_a / "table_hmas_reference_day5.csv").read_text().count("\n") == 1 + 3 + 3      # header, three references, three forecasts
    assert json.loads((B / "hmas_reference.json").read_text())["spearman_rmse_hmas"]["excluded"] == ["smooth"]   # ASI below 0.5


def test_theory_test_helpers():
    from wxfidelity.theory_tests import asi, band_mean, calibrated_rmse_ratio, conditional_mean_energy
    assert calibrated_rmse_ratio(10) == pytest.approx(np.sqrt(0.55)) and calibrated_rmse_ratio(1) == 1.0
    assert conditional_mean_energy(1.0, 0.54) == 1.0 and conditional_mean_energy(0.0, 0.54) == pytest.approx(0.46)   # the regression floor
    h = np.arange(0, 361, 6.0)
    assert asi(h, np.full(61, 100.0)) == pytest.approx(1.0) and asi(h, 100.0 * 0.5 ** (h / 354)) == pytest.approx(0.0, abs=1e-9)
    # a shorter common window (leads 1..40 = 6..240 h): the same halving rate costs less over 234 h than over 354 h,
    # and the default window is the whole series
    k = 100.0 * 0.5 ** (h / 354)
    assert asi(h, k, last=40) == pytest.approx(1 - 234 / 354) and asi(h, k, last=60) == asi(h, k)
    k[41:] = np.nan                                                    # leads past the window are never read
    assert asi(h, k, last=40) == pytest.approx(1 - 234 / 354)
    assert band_mean(np.arange(10.0), np.ones(10), 1, 3) == pytest.approx(2.0)
