"""The table steps on small hand-built inputs."""
import json

import numpy as np
import pytest

from hmas.composite import SCHEMES7, W6, W7, hmas_score, pcs_scores
from hmas.cyclones import gcd_deg, wind_filter
from hmas.sfs import ceilings, pareto_front, sfi_from_ratio
from hmas.validation import compare_json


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
