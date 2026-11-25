"""The packaged registry reproduces the cohort lists of the original analysis."""
from hmas.registry import PAPER, load_registry

POINT = ["aifs", "aurora", "aurora15", "fengwu", "fuxi", "graphcast", "pangu", "sfno"]
DISTRIB = ["aifsens", "fcn3", "atlas", "atlascrps", "aurora15ens"]


def test_forecasts_and_order():
    assert PAPER.point == POINT
    assert PAPER.distributional == DISTRIB
    assert PAPER.forecasts == POINT + DISTRIB + ["gfs"]
    assert PAPER.family == {m: "point" for m in POINT} | {m: "distributional" for m in DISTRIB} | {"gfs": "nwp"}


def test_architecture_families():
    fam = PAPER.architecture
    assert {m for m, f in fam.items() if f == "graph"} == {"aifs", "aifsens", "graphcast"}
    assert {m for m, f in fam.items() if f == "spherical"} == {"sfno", "fcn3"}
    assert {m for m, f in fam.items() if f == "latent"} == {"atlas", "atlascrps"}
    assert "gfs" not in fam and len(fam) == 13


def test_cohort():
    assert len(PAPER.inits) == 30 and PAPER.inits == tuple(sorted(PAPER.inits))
    assert PAPER.days == (1, 3, 5, 7, 10, 15) and PAPER.hmas_days == (3, 5, 15)
    assert len(PAPER.pairs) == 4 and len(PAPER.temperature_cases) == 6 and len(PAPER.target_storms) == 3


def test_registry_file_roundtrip(tmp_path):
    p = tmp_path / "r.toml"
    p.write_text('[[models]]\nname = "x"\nlabel = "X"\nobjective = "point"\n')
    r = load_registry(p)
    assert r.forecasts == ["x"] and r["x"].label == "X"


def test_registry_add_through_settings(tmp_path, monkeypatch):
    from hmas.config import load_config
    monkeypatch.chdir(tmp_path); monkeypatch.delenv("HMAS_CONFIG", raising=False)
    (tmp_path / "hmas.toml").write_text('[[registry.add]]\nname = "mymodel"\nlabel = "My model"\nobjective = "point"\n'
                                        'architecture = "transformer"\ncolor = "#7f7f7f"\n')
    r = load_config().registry
    assert r.point == POINT + ["mymodel"] and r.forecasts[-1] == "gfs" and r["mymodel"].label == "My model"
    import pytest
    with pytest.raises(ValueError, match="already in the registry"):
        r.with_models([{"name": "aifs", "label": "x", "objective": "point"}])


def test_model_names_cannot_break_file_names():
    import pytest
    with pytest.raises(ValueError, match="letters and digits"):
        PAPER.with_models([{"name": "my_model", "label": "x", "objective": "point"}])
