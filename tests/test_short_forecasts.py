"""Forecasts shorter than 15 days: padding, NaN-safe components and summaries (the full demo run is in the docs)."""
import numpy as np
import pytest

from wxfidelity.stages._leads import check_prefix, pad


def test_check_prefix():
    era = list(range(0, 361, 6))
    assert check_prefix(range(0, 241, 6), era) == 41 and check_prefix(era, era) == 61
    for bad in ([6, 12], [0, 12, 18], []):
        with pytest.raises(ValueError):
            check_prefix(bad, era)


def test_pad_records_to_the_era5_axis():
    res = {"rmse/z500/global": np.ones(3), "spec/u500/Ef": np.ones((3, 4), np.float32), "lead_hours": np.array([0, 6, 12]),
           "balance_snap/72": np.ones(4), "rank_hist/t850": np.ones((3, 5), int), "model": "m"}
    pad(res, 3, 5)
    assert res["rmse/z500/global"].shape == (5,) and np.isnan(res["rmse/z500/global"][3:]).all()
    assert res["spec/u500/Ef"].shape == (5, 4) and res["spec/u500/Ef"].dtype == np.float32
    assert res["rank_hist/t850"].shape == (5, 5) and np.isnan(res["rank_hist/t850"][4]).all()
    assert res["lead_hours"].shape == (3,) and res["balance_snap/72"].shape == (4,) and res["model"] == "m"
    full = {"a": np.ones(5)}
    assert pad(full, 5, 5)["a"] is full["a"]                         # full-length records are untouched


def test_components_keep_missing_values_missing():
    from wxfidelity.composite.hmas import _cap, pcs_scores
    assert np.isnan(_cap(float("nan"))) and _cap(1.7) == 1.0 and _cap(-0.2) == 0.0 and _cap(0.4) == 0.4
    assert all(np.isnan(x) for x in pcs_scores([1.0, float("nan"), 1.0]))
    assert pcs_scores([1, 1, 1]) == (0.5, 1.0)


def test_shared_error_leaves_out_forecasts_without_the_day():
    from wxfidelity.aggregate.consensus import ecr_from_gram, mean_r
    G = np.array([[1.0, 0.5, np.nan], [0.5, 1.0, np.nan], [np.nan, np.nan, np.nan]])
    assert ecr_from_gram(G, [0, 1, 2]) == pytest.approx(ecr_from_gram(G[:2, :2], [0, 1]))
    assert mean_r(G, [(0, 1), (0, 2)]) == pytest.approx(0.5) and np.isnan(mean_r(G, [(0, 2)]))


def test_acc_horizon_of_a_shorter_forecast():
    from wxfidelity.aggregate.per_date import horizon
    days = list(range(1, 16))
    full = np.linspace(1, 0.2, 15)
    assert np.isfinite(horizon(full, days))
    short = full.copy(); short[7:] = np.nan
    assert horizon(short, days) == pytest.approx(horizon(full, days)) if full[6] < 0.6 else np.isnan(horizon(short, days))
    above = np.full(15, 0.9); above[7:] = np.nan
    assert np.isnan(horizon(above, days))                            # still above 0.6 where it ends: unknown
    assert horizon(np.full(15, 0.9), days) == float("inf")           # full length and never below: "beyond day 15"
