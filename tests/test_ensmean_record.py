"""Ensemble means as forecasts and the matched out-of-record test: the pieces that need neither torch nor data files."""
import datetime as dt

import numpy as np
import pytest

from wxfidelity.aggregate.ensmean import predicted_activity
from wxfidelity.aggregate.record import OUT_STATS, matched
from wxfidelity.io.storage import ForecastFields
from wxfidelity.registry import load_registry

K = {q: i for i, q in enumerate(OUT_STATS)}


# ------------------------------------------------------------------ ensemble means
def test_mean_names_are_recognised_only_for_distributional_models():
    reg = load_registry(); parse = reg.ensemble_mean
    assert parse("fcn3mean10") == ("fcn3", 10) and parse("aurora15ensmean2") == ("aurora15ens", 2)
    assert parse("fengwumean10") is None                 # a point-estimate model has no members to average
    assert parse("fcn3mean1") is None and parse("fcn3") is None and parse("mean10") is None
    assert reg.ensemble_means == {}
    added = reg.with_models([{"name": "fcn3mean10", "label": "x", "objective": "point"}, {"name": "other", "label": "y", "objective": "point"}])
    assert added.ensemble_means == {"fcn3mean10": ("fcn3", 10)}


def _member(value, leads=(0, 24, 48), nlat=5, nlon=8):
    f = {"z500": np.full((len(leads), nlat, nlon), value, np.float32), "t2m": np.full((len(leads), nlat, nlon), 2 * value, np.float32)}
    return ForecastFields(np.array(leads), np.linspace(90, -90, nlat), np.arange(nlon) * 45.0, f, {"u850": {24: np.full((nlat, nlon), 10.0 * value)}})


def test_member_means_average_fields_and_snapshots_and_stop_reading():
    pytest.importorskip("torch")
    from wxfidelity.stages.ensmean import member_means
    read = []

    def members():
        for k in range(1, 7):
            read.append(k); yield _member(float(k))
    got = dict(member_means(members(), [4, 2]))
    assert sorted(got) == [2, 4] and read == [1, 2, 3, 4]                 # read only as far as the largest mean
    assert np.allclose(got[2].fields["z500"], 1.5) and np.allclose(got[4].fields["t2m"], 5.0) and got[4].fields["z500"].dtype == np.float32
    assert np.allclose(got[4].snapshots["u850"][24], 25.0) and got[4].prediction_object == "ensemble_mean_of_4"
    with pytest.raises(ValueError, match="members needed"):
        list(member_means(iter([_member(1.0)]), [2]))
    with pytest.raises(ValueError, match="other leads"):
        list(member_means(iter([_member(1.0), _member(2.0, leads=(0, 24))]), [2]))


def test_mean_of_members_of_an_ideal_sampler_has_the_predicted_activity_and_the_same_information():
    """Signal with energy P and noise with energy 1 - P per mode: the mean of M members has R = P + (1 - P)/M and
    FI = P, so it moves from the sampler (R = 1) towards the conditional mean (R = P) without gaining information."""
    rng = np.random.default_rng(11); n = 400_000
    for P in (0.8, 0.3):
        mu = np.sqrt(P) * rng.standard_normal(n); truth = mu + np.sqrt(1 - P) * rng.standard_normal(n)
        members = mu + np.sqrt(1 - P) * rng.standard_normal((10, n))
        agreement = np.mean(members[0] * members[1])                       # member agreement: the common signal
        for M in (2, 5, 10):
            mean = members[:M].mean(0)
            assert np.mean(mean ** 2) == pytest.approx(P + (1 - P) / M, abs=0.01)
            assert np.mean(mean ** 2) == pytest.approx(float(predicted_activity(np.mean(members[0] ** 2), agreement, M)), abs=0.01)
            assert np.mean(mean * truth) == pytest.approx(P, abs=0.01)     # FI unchanged by averaging
    assert predicted_activity(0.9, 0.4, 1) == pytest.approx(0.9) and predicted_activity(0.9, 0.4, 10 ** 9) == pytest.approx(0.4)


# ------------------------------------------------------------------ out-of-record temperatures, matched
def test_zbin_statistics_split_the_points_by_record_and_bin():
    pytest.importorskip("torch")
    from wxfidelity.stages.record import NB, ZBINS, zbin_stats
    rng = np.random.default_rng(5); shape = (40, 50)
    a = rng.normal(0, 2, shape); f = 0.6 * a + rng.normal(0, 0.5, shape); err = 3.0 * (f - a); w = rng.uniform(0.5, 1.5, shape)
    mask = rng.random(shape) < 0.8; rec = a > 3.0
    a[0, 0] = np.nan; mask[0, 0] = True
    X = zbin_stats(a, f, err, w, mask, rec)
    assert X.shape == (2, 5, NB)
    ok = mask & np.isfinite(a) & (a >= 0)
    assert X[:, 0].sum() == pytest.approx(w[ok].sum()) and X[:, 4].sum() == ok.sum()
    assert X[1, 0].sum() == pytest.approx(w[ok & rec].sum()) and X[1, 2].sum() == pytest.approx((w * (f - a))[ok & rec].sum())
    assert X[0, 3].sum() == pytest.approx((w * err)[ok & ~rec].sum())
    b = int(np.searchsorted(ZBINS, 1.3, side="right") - 1)                # the bin holding z_a = 1.3 is [1.25, 1.5)
    sel = ok & (a >= 1.25) & (a < 1.5)
    assert ZBINS[b] == 1.25 and X[:, 4, b].sum() == sel.sum() and X[:, 1, b].sum() == pytest.approx((w * a)[sel].sum())
    assert X[1, 4, :12].sum() == 0                                         # no record point below z_a = 3


def _bins(weight, za, dz, kelvin=1.0):
    """Bin statistics (5, NB) of one class from per-bin weight, mean z_a and mean z_f - z_a."""
    weight = np.asarray(weight, float)
    return np.stack([weight, weight * za, weight * dz, weight * dz * kelvin, weight])


def test_matched_comparison_is_zero_without_an_extrapolation_penalty_and_finds_one():
    nb = 33; z = 0.125 + 0.25 * np.arange(nb)
    w_in = np.where(z < 5, 100.0, 0.0); w_rec = np.where((z > 2) & (z < 6), 10.0, 0.0)
    regress = -0.4 * z                                                     # regression to the mean: the error grows with z_a
    X = np.stack([_bins(w_in, z, regress), _bins(w_rec, z, regress)])[None]            # one group: (1, 2, 5, NB)
    r = matched(X)
    assert r[K["penalty"]] == pytest.approx(0.0, abs=1e-12) and r[K["ratio"]] == pytest.approx(1.0)
    assert r[K["z_a_record"]] == pytest.approx(r[K["z_a_matched"]])
    assert r[K["coverage"]] == pytest.approx(12 / 16)                      # record bins beyond z = 5 have no partner within the record
    assert r[K["error_record"]] < -0.8                                     # yet the forecast falls well short at the record points
    Y = np.stack([_bins(w_in, z, regress), _bins(w_rec, z, regress - 0.3)])[None]
    assert matched(Y)[K["penalty"]] == pytest.approx(-0.3)                 # an additional shortfall beyond the record is found


def test_matching_within_regions_removes_a_difference_between_regions():
    """Records fall mostly in the region where forecasts regress more; pooled over all land this looks like a penalty,
    matched within regions it is none."""
    nb = 33; z = 0.125 + 0.25 * np.arange(nb); sel = (z > 2) & (z < 4)
    east = np.stack([_bins(np.where(sel, 100.0, 0), z, -0.2 * z), _bins(np.where(sel, 1.0, 0), z, -0.2 * z)])
    west = np.stack([_bins(np.where(sel, 100.0, 0), z, -0.6 * z), _bins(np.where(sel, 20.0, 0), z, -0.6 * z)])
    by_region = np.stack([east, west]); pooled = (east + west)[None]
    assert matched(by_region)[K["penalty"]] == pytest.approx(0.0, abs=1e-12)
    assert matched(pooled)[K["penalty"]] < -0.4


def test_record_statistics_of_one_forecast():
    pytest.importorskip("torch")
    from wxfidelity.constants import NLAT, NLON
    from wxfidelity.stages.record import record_stats

    rng = np.random.default_rng(2)
    record = rng.uniform(4.0, 8.0, (NLAT, NLON))                           # the local record lies 2 to 4 sigma from the mean

    class Ctx:
        masks = {"box": np.zeros((NLAT, NLON), bool), "global_land": np.ones((NLAT, NLON), bool)}

        def t2m_reference(self, valid):
            assert valid == dt.datetime(2024, 1, 2)
            return np.full((NLAT, NLON), 280.0), np.full((NLAT, NLON), 2.0), 280.0 - record, 280.0 + record
    Ctx.masks["box"][100:200, 300:500] = True
    era = 280.0 + 2.0 * rng.normal(0, 1.6, (2, NLAT, NLON)); fc = 280.0 + 0.5 * (era - 280.0)          # a forecast that halves every anomaly
    out = record_stats(fc, era, dt.datetime(2024, 1, 1), np.array([0, 24]), Ctx())
    assert set(k.split("/")[0] for k in out) == {"t2m_zbins", "t2m_frecord"} and "t2m_zbins/warm/box/d1" in out and "t2m_zbins/warm/box/d0" not in out
    X = out["t2m_zbins/warm/global_land/d1"]; r = matched(X[None])
    assert r[K["z_a_record"]] > 2.0 and 0.8 < r[K["coverage"]] < 1.0       # records beyond +4 sigma have no partner within it
    assert r[K["error_record"]] == pytest.approx(-0.5 * r[K["z_a_record"]], rel=1e-6)
    assert r[K["penalty"]] == pytest.approx(0.0, abs=0.05)                 # the same halving within the record: no penalty
    F = out["t2m_frecord/warm/global_land/d1"]
    assert F[3] == (era[1] > 280.0 + record).sum() and F[4] == (fc[1] > 280.0 + record).sum() and F[5] == F[4] and F[4] < F[3]
    cold = matched(out["t2m_zbins/cold/box/d1"][None])
    assert cold[K["error_record"]] < 0 and cold[K["penalty"]] == pytest.approx(0.0, abs=0.1)


def test_record_tables_pool_the_dates_and_compare_ai_with_the_physics_based_forecast(tmp_path):
    """The table step on small records with a known answer: the AI forecasts have no additional shortfall beyond the
    record, the physics-based one has 0.2 sigma, and the forecast-record frequency is the ratio of the pooled areas."""
    import json

    from wxfidelity.aggregate.record import record_tables
    from wxfidelity.config import config_from_dict
    from wxfidelity.constants import RECORD_ZBINS
    from wxfidelity.io.results import save_npz
    from wxfidelity.pipeline import expected_nans
    cfg = config_from_dict({"paths": {"results": str(tmp_path)}}); C = cfg.layout.events_c_files
    nb = len(RECORD_ZBINS); z = RECORD_ZBINS + 0.125; rng = np.random.default_rng(4)
    inits = [f"2024{m:02d}15T000000Z" for m in range(1, 7)]
    for model, extra, slope in (("aifs", 0.0, -0.3), ("fcn3", 0.0, -0.4), ("gfs", -0.2, -0.5)):
        for init in inits:
            rec = {}
            for sign in ("warm", "cold"):
                for region in ("east", "west", "global_land"):
                    for d in range(1, 11):
                        w_in = np.where(z < 5, rng.uniform(50, 150, nb), 0.0); w_rec = np.where((z > 2) & (z < 5), rng.uniform(5, 15, nb), 0.0)
                        rec[f"t2m_zbins/{sign}/{region}/d{d}"] = np.stack([_bins(w_in, z, slope * z, 2.0), _bins(w_rec, z, slope * z + extra, 2.0)])
                        rec[f"t2m_frecord/{sign}/{region}/d{d}"] = np.array([10.0, 4.0, 2.0, 100, 40, 20])
            save_npz(C / f"{model}_{init}_m000.npz", rec, {"model": model, "init": init, "member": "m000"})
    with expected_nans():
        out = record_tables(cfg)
    assert json.loads((cfg.layout.aggregate_b / "record_tables.json").read_text())["days"] == list(range(1, 11))
    j = out["days"].index(5)
    for model, extra in (("aifs", 0.0), ("fcn3", 0.0), ("gfs", -0.2)):
        r = out["tables"][model]["warm"]["region"]
        assert r["penalty"][j] == pytest.approx(extra, abs=1e-9) and r["penalty_K"][j] == pytest.approx(2 * extra, abs=1e-9)
        assert r["coverage"][j] == pytest.approx(1.0) and r["z_a_record"][j] == pytest.approx(r["z_a_matched"][j])
        lo, hi = np.array(r["penalty_ci"])[:, j]
        assert lo <= r["penalty"][j] + 1e-9 and hi >= r["penalty"][j] - 1e-9
        assert out["tables"][model]["warm"]["forecast_record_ratio"][j] == pytest.approx(0.4) and out["tables"][model]["warm"]["hit_rate"][j] == pytest.approx(0.2)
    assert out["classes"]["members"] == {"point": ["aifs"], "distributional": ["fcn3"], "ai": ["aifs", "fcn3"], "nwp": ["gfs"]} and out["classes"]["n_dates"] == 6
    assert out["classes"]["ai"]["cold"]["penalty"][j] == pytest.approx(0.0, abs=1e-9) and out["classes"]["nwp"]["warm"]["penalty"][j] == pytest.approx(-0.2)
    assert out["ai_minus_nwp"]["warm"]["penalty"][j] == pytest.approx(0.2)


# ------------------------------------------------------------------ records of other periods of years
def test_record_statistics_for_the_records_of_other_periods():
    """With record files of other periods in the reference folder the stage writes the same statistics per period, the
    first of which here is the reference record; a cell in two regions is counted in the first."""
    pytest.importorskip("torch")
    from wxfidelity.constants import NLAT, NLON
    from wxfidelity.stages.record import record_stats

    rng = np.random.default_rng(6); record = rng.uniform(4.0, 8.0, (NLAT, NLON))

    class Ctx:
        masks = {"east": np.zeros((NLAT, NLON), bool), "west": np.zeros((NLAT, NLON), bool), "global_land": np.ones((NLAT, NLON), bool)}

        def t2m_reference(self, valid):
            return np.full((NLAT, NLON), 280.0), np.full((NLAT, NLON), 2.0), 280.0 - record, 280.0 + record

        def t2m_records(self, valid):                       # the reference record, and one that lies 1 K lower (an earlier period)
            return np.array([[1990, 2023], [1979, 2015]]), np.stack([280.0 - record, 281.0 - record]), np.stack([280.0 + record, 279.0 + record])
    Ctx.masks["east"][100:200, 300:500] = True; Ctx.masks["west"][150:250, 400:600] = True                # they overlap
    era = 280.0 + 2.0 * rng.normal(0, 1.6, (2, NLAT, NLON)); fc = 280.0 + 0.5 * (era - 280.0)
    out = record_stats(fc, era, dt.datetime(2024, 1, 1), np.array([0, 24]), Ctx())
    assert out["periods"].tolist() == [[1990, 2023], [1979, 2015]]
    for kind in ("t2m_zbins", "t2m_frecord"):
        P_ = out[f"{kind}_periods/warm/global_land/d1"]; assert len(P_) == 2 and np.array_equal(P_[0], out[f"{kind}/warm/global_land/d1"])
    F = out["t2m_frecord_periods/warm/global_land/d1"]; assert F[1, 3] > F[0, 3]                           # a lower record is exceeded more often
    assert F[1, 3] == (era[1] > 279.0 + record).sum()
    n_east = out["t2m_zbins/warm/east/d1"][:, 4].sum(); n_west = out["t2m_zbins/warm/west/d1"][:, 4].sum()
    ok = np.isfinite(era[1]) & (era[1] - 280.0 >= 0)
    assert n_east == (Ctx.masks["east"] & ok).sum() and n_west == (Ctx.masks["west"] & ~Ctx.masks["east"] & ok).sum()


def test_points_between_two_records_and_the_exact_test():
    from wxfidelity.aggregate.record import between, exact_two_group_test
    nb = 33; z = 0.125 + 0.25 * np.arange(nb)
    early = np.stack([_bins(np.where(z < 5, 100.0, 0), z, -0.3 * z), _bins(np.where(z > 2, 10.0, 0), z, -0.5 * z)])     # beyond the early record
    late = np.stack([_bins(np.where(z < 5, 104.0, 0), z, -0.3 * z), _bins(np.where(z > 2, 6.0, 0), z, -0.4 * z)])      # of which 6 are beyond the late one too
    B = between(early, late)
    assert np.array_equal(B[0], early[0])                                  # the points within the early record are the comparison set
    sel = z > 2; assert np.allclose(B[1, 0][sel], 4.0) and np.all(B[1, 0][~sel] == 0)
    assert np.allclose(B[1, 2][sel] / B[1, 0][sel], (10 * -0.5 * z - 6 * -0.4 * z)[sel] / 4)          # the mean error of the points in between
    t = exact_two_group_test([-0.25, -0.2, -0.3], [-0.05, -0.1, 0.0])
    assert t["arrangements"] == 20 and t["difference"] == pytest.approx(-0.2) and t["p_two_sided"] == pytest.approx(2 / 20)


def test_record_tables_for_training_periods_and_recent_records(tmp_path):
    """Known answers: beyond the record of its own training period every AI model has no additional shortfall, the
    physics-based forecast has 0.2 sigma at the same records, and at the records set in the years between the model
    trained early has 0.15 sigma more than the model trained late."""
    from wxfidelity.aggregate.record import record_tables
    from wxfidelity.config import config_from_dict
    from wxfidelity.constants import RECORD_ZBINS
    from wxfidelity.io.results import save_npz
    from wxfidelity.pipeline import expected_nans
    from wxfidelity.registry import load_registry
    reg = tmp_path / "registry.toml"
    reg.write_text('''[cohort]
days = [1, 3, 5]
hmas_days = [3, 5]
inits = []
[[models]]
name = "early"
label = "Early"
objective = "point"
architecture = "graph"
training_period = [1979, 2015]
[[models]]
name = "late"
label = "Late"
objective = "distributional"
architecture = "graph"
training_period = [1979, 2023]
[[models]]
name = "gfs"
label = "GFS"
objective = "nwp"
''')
    assert load_registry(reg).training_period == {"early": (1979, 2015), "late": (1979, 2023)}
    cfg = config_from_dict({"paths": {"results": str(tmp_path)}, "registry": {"file": str(reg)}}); C = cfg.layout.events_c_files
    nb = len(RECORD_ZBINS); z = RECORD_ZBINS + 0.125; rng = np.random.default_rng(9); periods = np.array([[1979, 2015], [1979, 2023]])
    inits = [f"2024{m:02d}15T000000Z" for m in range(1, 7)]
    # extra shortfall of each forecast at the points beyond the early record only (set in between), and beyond both records
    extra = {"early": (-0.15, 0.0), "late": (0.0, 0.0), "gfs": (-0.2, -0.2)}
    for model, (x_between, x_both) in extra.items():
        for init in inits:
            rec = {"periods": periods}
            for sign in ("warm", "cold"):
                for region in ("east", "west", "global_land"):
                    for d in range(1, 11):
                        w_in = np.where(z < 5, rng.uniform(50, 150, nb), 0.0); w_b = np.where((z > 2) & (z < 5), rng.uniform(4, 8, nb), 0.0); w_l = np.where((z > 2) & (z < 5), rng.uniform(4, 8, nb), 0.0)
                        slope = -0.4 * z
                        both = _bins(w_l, z, slope + x_both); btw = _bins(w_b, z, slope + x_between)
                        P0 = np.stack([_bins(w_in, z, slope), btw + both])                    # the early record: in between + beyond both
                        P1 = np.stack([_bins(w_in, z, slope) + btw, both])                    # the late record
                        rec[f"t2m_zbins/{sign}/{region}/d{d}"] = P1; rec[f"t2m_frecord/{sign}/{region}/d{d}"] = np.array([10.0, 4.0, 2.0, 100, 40, 20])
                        rec[f"t2m_zbins_periods/{sign}/{region}/d{d}"] = np.stack([P0, P1])
                        rec[f"t2m_frecord_periods/{sign}/{region}/d{d}"] = np.array([[12.0, 6.0, 3.0, 120, 60, 30], [10.0, 4.0, 2.0, 100, 40, 20]])
            save_npz(C / f"{model}_{init}_m000.npz", rec, {"model": model, "init": init, "member": "m000"})
    with expected_nans():
        out = record_tables(cfg)
    j = out["days"].index(5); tr = out["training"]
    assert out["periods"] == [[1979, 2015], [1979, 2023]] and tr["period"] == {"early": [1979, 2015], "late": [1979, 2023]}
    assert tr["tables"]["late"]["warm"]["penalty"][j] == pytest.approx(0.0, abs=1e-9)
    assert tr["tables"]["early"]["warm"]["forecast_record_ratio"][j] == pytest.approx(0.5) and tr["tables"]["late"]["warm"]["forecast_record_ratio"][j] == pytest.approx(0.4)
    assert -0.15 < tr["tables"]["early"]["warm"]["penalty"][j] < 0.0                       # part of its record points carry the extra shortfall
    # the control's comparison set within the late record includes the points set in between, which carry its shortfall too
    assert -0.2 < tr["control"]["gfs"]["1979-2023"]["warm"]["penalty"][j] < -0.17
    assert tr["ai_minus_nwp"]["warm"]["penalty"][j] > 0.05                                 # the AI models fall short by less than the control
    assert len(tr["classes"]["ai"]["warm"]["penalty_lead_mean"]) == 3 and "penalty_K" in tr["classes"]["ai"]["warm"]
    rc = out["recent"][0]
    assert (rc["early"], rc["late"]) == ([1979, 2015], [1979, 2023]) and rc["members"] == {"unseen": ["early"], "seen": ["late"], "nwp": ["gfs"]}
    assert rc["unseen_minus_seen"]["warm"]["penalty"][j] == pytest.approx(-0.15, abs=1e-9)
    assert rc["beyond_both"]["unseen_minus_seen"]["warm"]["penalty"][j] == pytest.approx(0.0, abs=1e-9)
    assert rc["unseen_minus_seen_net_of_beyond_both"]["warm"]["penalty"][j] == pytest.approx(-0.15, abs=1e-9)
    assert rc["classes"]["nwp"]["warm"]["penalty"][j] == pytest.approx(-0.2, abs=1e-9)
    lo, hi = np.array(rc["unseen_minus_seen"]["warm"]["penalty_ci"])[:, j]; assert lo <= -0.15 + 1e-9 and hi >= -0.15 - 1e-9
    assert "across_models" not in rc                                                       # one model per group: no test across models
    # the reference record (here the late one) matched within start dates: none for the model without an extra shortfall,
    # and a small positive value for 'early', whose comparison points in between carry its shortfall
    assert out["tables"]["late"]["warm"]["region_date"]["penalty"][j] == pytest.approx(0.0, abs=1e-9)
    assert 0.0 < out["tables"]["early"]["warm"]["region_date"]["penalty"][j] < 0.02
