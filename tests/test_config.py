"""Settings: defaults, merging, references between paths, validation."""
import pytest

from wxfidelity.config import load_config, config_from_dict


def test_defaults_reproduce_the_paper(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path); monkeypatch.delenv("WXFIDELITY_CONFIG", raising=False)
    c = load_config()
    assert c.numerics.is_paper_default
    assert c.numerics.thermal_wind_temperature == "T" and c.numerics.sht_dtype == "float32"
    assert c.composite.ees_day == 5 and c.composite.thermal_wind_snapshot_h == 120 and c.composite.thermal_wind_at_hmas_day is True
    assert c.sources == ("defaults",)


def test_user_file_and_path_references(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path); monkeypatch.delenv("WXFIDELITY_CONFIG", raising=False)
    (tmp_path / "wxfidelity.toml").write_text('[paths]\nera5 = "/data/e5"\n'
                                              '[forecasts]\nurl = "s3://example-bucket/fc"\n')
    c = load_config()
    assert str(c.paths.era5) == "/data/e5"
    assert c.era5.verification == "/data/e5/verification/era5_verif_{init}.nc"
    assert c.forecasts.location("aifs", "20240110T000000Z", "m000") == "s3://example-bucket/fc/aifs/aifs_20240110T000000Z_m000.nc"
    assert c.layout.era5_record("20240110T000000Z").name == "era5_20240110T000000Z_m000.npz"


def test_unknown_key_is_an_error():
    with pytest.raises(ValueError, match="unknown setting"):
        config_from_dict({"numerics": {"sht_dtyp": "float64"}})


def test_variant_numerics_are_flagged():
    c = config_from_dict({"numerics": {"thermal_wind_temperature": "Tv"}})
    assert not c.numerics.is_paper_default
    with pytest.raises(ValueError):
        config_from_dict({"numerics": {"thermal_wind_temperature": "virtual"}})
