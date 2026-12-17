"""ESPC FMRC "best" datasets can split variables across 'time' and 'time1'.

espc_ts and espc_uv must fold them onto one 'time' axis so a single
.sel(time=...) gives 2-D (depth, lat, lon) fields for every variable.
Offline: the THREDDS open is replaced by synthetic datasets.
"""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ioos_model_comparisons import models


def _split_dataset(var_on_time, var_on_time1, times, times1):
    shape = (2, 3, 4)  # depth, lat, lon
    coords = {"depth": [0.0, 10.0], "lat": [10.0, 11.0, 12.0],
              "lon": [140.0, 141.0, 142.0, 143.0]}
    return xr.Dataset(
        {
            var_on_time: (("time", "depth", "lat", "lon"),
                          np.ones((len(times),) + shape)),
            var_on_time1: (("time1", "depth", "lat", "lon"),
                           np.full((len(times1),) + shape, 2.0)),
            "time_offset": (("time",), np.zeros(len(times))),
            "time1_run": (("time1",), np.zeros(len(times1))),
        },
        coords={"time": times, "time1": times1, **coords},
    )


@pytest.fixture
def fake_open(monkeypatch):
    def install(ds):
        monkeypatch.setattr(models, "_open_cf_dataset_sanitize_time",
                            lambda *a, **k: ds.copy())
    return install


TIMES = pd.date_range("2026-12-16", periods=5, freq="6h").values


def test_espc_uv_folds_v_on_time1(fake_open):
    fake_open(_split_dataset("water_u", "water_v", TIMES, TIMES))
    ds = models.espc_uv(rename=True)
    assert "time1" not in ds.dims
    snap = ds.sel(time=TIMES[1])
    assert snap["u"].dims == ("depth", "lat", "lon")
    assert snap["v"].dims == ("depth", "lat", "lon")
    assert float(snap["v"].isel(depth=0, lat=0, lon=0)) == 2.0
    assert ds.attrs["model"] == "ESPC"


def test_espc_ts_folds_temperature_on_time1(fake_open):
    fake_open(_split_dataset("salinity", "water_temp", TIMES, TIMES))
    ds = models.espc_ts(rename=True)
    snap = ds.sel(time=TIMES[0])
    assert snap["temperature"].dims == ("depth", "lat", "lon")
    assert snap["salinity"].dims == ("depth", "lat", "lon")


def test_fold_keeps_only_shared_times_when_axes_differ(fake_open):
    fake_open(_split_dataset("water_u", "water_v", TIMES, TIMES[:-1]))
    ds = models.espc_uv(rename=True)
    assert ds.sizes["time"] == len(TIMES) - 1
    assert "time_offset" not in ds.variables and "time1_run" not in ds.variables


def test_fold_raises_when_axes_share_nothing(fake_open):
    later = TIMES + np.timedelta64(1, "h")
    fake_open(_split_dataset("water_u", "water_v", TIMES, later))
    with pytest.raises(ValueError, match="share no timestamps"):
        models.espc_uv(rename=True)


def test_single_time_axis_is_left_alone(fake_open):
    ds_in = _split_dataset("water_u", "water_v", TIMES, TIMES)
    ds_in = ds_in.drop_vars(["water_v", "time1_run"]).drop_dims("time1")
    ds_in["water_v"] = ds_in["water_u"] * 3
    fake_open(ds_in)
    ds = models.espc_uv(rename=True)
    assert ds.sizes["time"] == len(TIMES)
    assert float(ds["v"].isel(time=0, depth=0, lat=0, lon=0)) == 3.0
