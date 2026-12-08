"""Finding forecast files: member discovery, per-model locations, in-memory forecasts."""
import numpy as np

from wxfidelity.config import config_from_dict
from wxfidelity.io.storage import ArrayForecastStore, ForecastFields, LocalForecastStore, open_store


def test_local_store_lists_members_and_overrides(tmp_path):
    for m, mem in (("aifs", "m000"), ("fcn3", "m000"), ("fcn3", "m001"), ("fcn3", "m010")):
        (tmp_path / m).mkdir(exist_ok=True); (tmp_path / m / f"{m}_20240110T000000Z_{mem}.nc").write_bytes(b"")
    (tmp_path / "fcn3" / "fcn3_20240213T000000Z_m000.nc").write_bytes(b"")
    (tmp_path / "other").mkdir(); (tmp_path / "other" / "g_20240110T000000Z_m000.nc").write_bytes(b"")
    cfg = config_from_dict({"forecasts": {"url": str(tmp_path), "overrides": {"gfs": {"url": str(tmp_path / "other"), "template": "g_{init}_{member}.nc"}}}})
    st = open_store(cfg.forecasts)
    assert isinstance(st, LocalForecastStore)
    assert st.members("fcn3", "20240110T000000Z") == ["m000", "m001", "m010"]
    assert st.jobs("20240110T000000Z", ["aifs", "fcn3", "gfs", "pangu"]) == [
        ("aifs", "m000"), ("fcn3", "m000"), ("fcn3", "m001"), ("fcn3", "m010"), ("gfs", "m000")]
    assert st.read("gfs", "20240110T000000Z", "m000") == tmp_path / "other" / "g_20240110T000000Z_m000.nc"


def test_array_store():
    ff = ForecastFields(np.arange(3), np.linspace(90, -90, 721), np.arange(1440) * 0.25, {})
    st = ArrayForecastStore({"aifs": {"20240110T000000Z": {"m000": ff}}})
    assert st.jobs("20240110T000000Z", ["aifs", "gfs"]) == [("aifs", "m000")]
    assert st.read("aifs", "20240110T000000Z", "m000") is ff
