"""Shared error as energy: the error budget identities, the combination bound, and why correlations mislead."""
import json
from pathlib import Path

import numpy as np
import pytest

from wxfidelity.aggregate.shared_error import combo_weights, cov_class, error_budget, member_var, stack, var_class


@pytest.fixture(scope="module")
def errors():
    """Truth a = mu + eps (U = 0.6). Two deterministic models h_i = mu + common + own_i and two members of model 0."""
    rng = np.random.default_rng(3); n = 400_000; U, common, own, sig = 0.6, 0.30, 0.35, 0.7
    eps = rng.normal(0, np.sqrt(U), n); c = rng.normal(0, common, n); o = [rng.normal(0, own, n) for _ in range(2)]
    e = {"det0": c + o[0] - eps, "det1": c + o[1] - eps,
         "mem0": c + o[0] + rng.normal(0, sig, n) - eps, "mem0b": c + o[0] + rng.normal(0, sig, n) - eps}
    names = list(e); G = np.array([[np.mean(e[a] * e[b]) for b in names] for a in names])
    return {"G": G, "U": U, "common2": common ** 2, "own2": own ** 2, "noise2": sig ** 2}


def test_error_budget_identities(errors):
    G, U = errors["G"], errors["U"]
    det = error_budget(G[0, 0], G[0, 1])                                  # a deterministic forecast: shared | specific
    assert det["shared_with_ai"] == pytest.approx(U + errors["common2"], abs=0.01) and det["specific"] == pytest.approx(errors["own2"], abs=0.01)
    mem = error_budget(0.5 * (G[2, 2] + G[3, 3]), G[2, 1], G[2, 3])       # a member: shared | own systematic | noise
    assert mem["member_noise"] == pytest.approx(errors["noise2"], abs=0.01)
    assert mem["own_systematic"] == pytest.approx(errors["own2"], abs=0.01)
    assert mem["shared_with_ai"] + mem["own_systematic"] + mem["member_noise"] == pytest.approx(mem["error_energy"])


def test_correlation_orders_pairs_by_noise_not_by_shared_error(errors):
    G = errors["G"]; r = lambda i, j: G[i, j] / np.sqrt(G[i, i] * G[j, j])
    assert G[2, 3] > G[0, 1]                 # two members of one model share MORE error than two different models
    assert r(2, 3) < r(0, 1)                 # yet their error correlation is lower, because each carries noise


def test_perfect_forecasts_share_the_unpredictable_error():
    rng = np.random.default_rng(4); n = 400_000; mu = rng.normal(0, 1, n); eps = rng.normal(0, np.sqrt(0.6), n); a = mu + eps
    cm = mu - a; s1 = mu + rng.normal(0, np.sqrt(0.6), n) - a; s2 = mu + rng.normal(0, np.sqrt(0.6), n) - a
    cov = lambda x, y: np.mean(x * y); corr = lambda x, y: cov(x, y) / np.sqrt(cov(x, x) * cov(y, y))
    for pair in ((cm, cm), (cm, s1), (s1, s2)):
        assert cov(*pair) == pytest.approx(np.mean(eps ** 2), abs=0.01)   # the same shared error, U, for every pair class
    assert corr(cm, cm) == pytest.approx(1) and corr(cm, s1) == pytest.approx(1 / np.sqrt(2), abs=0.01) and corr(s1, s2) == pytest.approx(0.5, abs=0.01)


def test_combination_bound(errors):
    G, U = errors["G"], errors["U"]; idx = [0, 1, 2, 3]
    w = combo_weights(G, idx); e = float(w @ G @ w)
    assert w.sum() == pytest.approx(1) and e <= np.diag(G).min() + 1e-12   # no worse than the best single forecast
    assert e >= U - 0.01                                                    # and never below the unpredictable energy
    assert e <= float(np.full(4, 0.25) @ G @ np.full(4, 0.25)) + 1e-12      # at least as good as the equal-weight mean


def test_stack_and_class_means_skip_missing_forecasts():
    order = ["a/m000", "b/m000", "b/m001"]
    g1 = np.arange(9, dtype=float).reshape(1, 3, 3); g2 = np.ones((1, 2, 2))
    recs = [({"objects": order}, {"gram/z500/global": g1}), ({"objects": order[:2]}, {"gram/z500/global": g2})]
    Gs = stack(recs, "gram/z500/global", order)
    assert Gs.shape == (2, 1, 3, 3) and np.isnan(Gs[1, 0, 2]).all() and np.isnan(Gs[1, 0, :, 2]).all()
    G = np.nanmean(Gs, axis=0)
    assert cov_class(G, [(0, 1)])[0] == pytest.approx(0.5 * (g1[0, 0, 1] + 1.0)) and cov_class(G, [(1, 2)])[0] == g1[0, 1, 2]
    assert np.isnan(cov_class(G, [])).all() and var_class(G, [0])[0] == pytest.approx(0.5 * (g1[0, 0, 0] + 1.0))
    assert member_var(G, [(1, 2)])[0] == pytest.approx(0.5 * (0.5 * (g1[0, 1, 1] + 1.0) + g1[0, 2, 2]))
    json.dumps(error_budget(1.0, 0.4))                                       # plain floats: serialisable


def test_shared_error_for_single_start_dates(tmp_path):
    """The table also gives the shared error of each pair class, relative to two members of one model, for every start
    date on its own (the individual values behind the pooled ratio); a date on which a class has no pair gives NaN."""
    from wxfidelity.aggregate.shared_error import shared_error
    from wxfidelity.config import config_from_dict
    from wxfidelity.io.results import read_json
    cfg = config_from_dict({"paths": {"results": str(tmp_path)}})                   # the paper's cohort: 8 point-estimate, 5 distributional, GFS
    reg = cfg.registry; order = [f"{m}/m000" for m in reg.point + reg.distributional] + ["gfs/m000"] + [f"{m}/m001" for m in reg.distributional]
    rng = np.random.default_rng(5); days = list(range(1, 16)); C = Path(cfg.layout.consensus_inits); C.mkdir(parents=True)
    grams = []
    for q in range(4):
        objs = order if q else [o for o in order if not o.endswith("/m001")]          # the first date has no second members
        e = rng.normal(size=(len(days), len(objs), 300)) + rng.normal(size=(len(days), 1, 300)); G = np.einsum("tik,tjk->tij", e, e) / 300
        grams.append((objs, G)); arrays = {"days": np.array(days)}
        for v in ("z500", "t850", "t2m", "u500"):
            for r in ("global", "nhx", "tropics"):
                arrays[f"gram__{v}__{r}"] = G
        for v in ("z500", "u500"):
            arrays[f"xspec__{v}"] = np.repeat(G[[0, 2, 4, 6, 9, 14], :, :, None], 201, axis=3)
        np.savez(C / f"consensus_2025010{q + 1}T000000Z.npz", meta=json.dumps({"init": f"2025010{q + 1}T000000Z", "objects": objs}), **arrays)
    shared_error(cfg)
    S = read_json(cfg.layout.aggregate_b / "shared_error.json"); r = S["z500/global"]["per_date_rel_within"]
    assert S["inits"] == [f"2025010{q + 1}T000000Z" for q in range(4)] and "per_date_rel_within" not in S["z500/nhx"]
    assert set(r) == {"point-point", "point-dist", "dist-dist", "AI-AI", "AI-GFS"} and np.array(r["point-point"], float).shape == (4, 15)
    assert np.isnan(np.array(r["point-point"], float)[0]).all()                      # no pair of members on the first date
    K = {n: k for k, n in enumerate(grams[2][0])}; G = grams[2][1]
    within = np.mean([G[:, K[f"{m}/m000"], K[f"{m}/m001"]] for m in reg.distributional], axis=0)
    from itertools import combinations
    pp = np.mean([G[:, K[f"{a}/m000"], K[f"{b}/m000"]] for a, b in combinations(reg.point, 2)], axis=0)
    assert np.array(r["point-point"], float)[2] == pytest.approx(pp / within)

