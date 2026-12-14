"""Depth-averaged currents: calc.depth_average_uv must reproduce the Redwing
method (interpolate to 1 m, NaN-skipping mean; scripts/redwing/
glider_da-currents_maps_guam.py) and the plumbing must name the product
currents_0-1000m everywhere (files, catalog, portal)."""

import datetime as dt

import numpy as np
import pytest
import xarray as xr

from ioos_model_comparisons.calc import depth_average_uv
from ioos_model_comparisons.regions import currents_depth_average, currents_plot_depths

RTOFS_Z = [0, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90,
           100, 125, 150, 200, 250, 300, 350, 400, 500, 600, 700, 800, 900, 1000,
           1250, 1500, 2000]
CMEMS_Z = [0.494, 1.54, 2.65, 3.82, 5.08, 6.44, 7.93, 9.57, 11.4, 13.5, 15.8, 18.5,
           21.6, 25.2, 29.4, 34.4, 40.3, 47.4, 55.8, 65.8, 77.9, 92.3, 109.7, 130.7,
           155.9, 186.1, 222.5, 266.0, 318.1, 380.2, 453.9, 541.1, 643.6, 763.3,
           902.3, 1045.8, 1213.4]


def _redwing(ds, lo=0, hi=1000, step=1):
    """The Redwing script's core, verbatim in effect (positive depths)."""
    d = ds[["u", "v"]].sortby("depth")
    z = d["depth"].values
    start, end = max(lo, float(z.min())), min(hi, float(z.max()))
    target = np.arange(start, end + step, step)
    return d.sel(depth=slice(start, end)).interp(depth=target).mean(dim="depth", skipna=True)


def _dataset(z, bottom=None, seed=0):
    rng = np.random.default_rng(seed)
    z = np.asarray(z, float)
    ny, nx = 4, 5
    u = rng.normal(0, 0.5, (z.size, ny, nx))
    v = rng.normal(0, 0.5, (z.size, ny, nx))
    if bottom is not None:  # NaN below the seafloor, per column
        wet = z[:, None, None] <= np.asarray(bottom)[None, :, :]
        u, v = np.where(wet, u, np.nan), np.where(wet, v, np.nan)
    return xr.Dataset(
        {"u": (("depth", "lat", "lon"), u), "v": (("depth", "lat", "lon"), v)},
        coords={"depth": z, "lat": np.arange(ny), "lon": np.arange(nx),
                "time": np.datetime64("2026-12-09")},
        attrs={"model": "RTOFS"},
    )


def test_matches_redwing_method_deep_water():
    ds = _dataset(RTOFS_Z)
    got, ref = depth_average_uv(ds), _redwing(ds)
    np.testing.assert_allclose(got["u"], ref["u"], atol=1e-6)
    np.testing.assert_allclose(got["v"], ref["v"], atol=1e-6)
    assert got.attrs["model"] == "RTOFS"
    assert "time" in got.coords and "depth" not in got.dims


def test_shallow_columns_average_wet_part_only():
    bottom = np.full((4, 5), 5000.0)
    bottom[0, :] = 60.0    # shelf
    bottom[1, :] = 300.0   # slope
    ds = _dataset(RTOFS_Z, bottom=bottom)
    got, ref = depth_average_uv(ds), _redwing(ds)
    # Same wet-column mean; at most one boundary sample can differ.
    np.testing.assert_allclose(got["u"], ref["u"], atol=2e-2)
    assert np.isfinite(got["u"]).all()


def test_model_without_level_at_max_depth_still_reaches_it():
    # u = z/1000 is linear, so its 0..1000 m mean is 0.5. CMEMS has no 1000 m
    # level (902 m, 1046 m); the Redwing slice stopped at 902 m (mean ~0.45).
    z = np.asarray(CMEMS_Z)
    lin = np.broadcast_to((z / 1000)[:, None, None], (z.size, 2, 2)).copy()
    ds = xr.Dataset({"u": (("depth", "y", "x"), lin), "v": (("depth", "y", "x"), lin)},
                    coords={"depth": z})
    got = depth_average_uv(ds)
    np.testing.assert_allclose(got["u"], (0.494 + 1000) / 2 / 1000, atol=1e-3)
    assert got.attrs["depth_average"]["max"] == 1000


def test_uv_stored_as_coordinates():
    # rtofs_binary_model_comparisons.load_rtofs_binary() set_coords(["u", "v"]).
    ds = _dataset(RTOFS_Z).set_coords(["u", "v"])
    got = depth_average_uv(ds)
    assert set(got.data_vars) == {"u", "v"}
    np.testing.assert_allclose(got["u"], _redwing(_dataset(RTOFS_Z))["u"], atol=1e-6)


def test_surface_only_dataset_returns_none():
    ds = _dataset([0.0])
    assert depth_average_uv(ds) is None
    assert depth_average_uv(ds.isel(depth=0)) is None


def test_plot_depth_tokens():
    cur = {"bool": True, "depths": [0, 200], "depth_average": {"range": [0, 1000]}}
    assert currents_depth_average(cur) == (0, 1000)
    assert currents_plot_depths(cur) == [0, 200, "0-1000"]
    assert currents_plot_depths({**cur, "depth_average": None}) == [0, 200]
    assert currents_plot_depths({**cur, "bool": False}) == []


def test_figure_name_round_trip_and_var_depth():
    from ioos_model_comparisons import figure_names as fn
    p = ("maps/guam/currents_0-1000m/2026/12/"
         "guam_2026-12-09T000000Z_currents-0-1000m_rtofs-vs-espc.png")
    meta = fn.parse(p)
    assert meta.product == "streamplot" and meta.depth is None
    assert meta.var_depth == "currents_0-1000m"
    assert fn.build(meta) == p
    # The single-depth pattern must not swallow it, nor it a single depth.
    assert fn.parse(p.replace("0-1000m", "0m")).var_depth == "currents_0m"


def test_portal_predicts_depth_average_path():
    from ioos_model_comparisons.registry import load_registry
    rel = load_registry().predict_rel("rtofs-vs-espc", "guam", "Guam", "currents_0-1000m",
                                      dt.datetime(2026, 12, 9))
    assert rel == ("maps/guam/currents_0-1000m/2026/12/"
                   "guam_2026-12-09T000000Z_currents-0-1000m_rtofs-vs-espc.png")


def test_every_currents_region_offers_depth_average():
    from ioos_model_comparisons.registry import load_registry
    reg = load_registry()
    for key in reg.region_keys():
        cur = reg.region_defaults(key).get("currents") or {}
        if cur.get("bool"):
            assert currents_depth_average(cur) == (0, 1000), key


@pytest.mark.parametrize("dav, ok", [
    ({"range": [0, 1000], "limits": [0, 0.5, 0.05]}, True),
    ({"range": [1000, 0]}, False),
    ({"range": [0]}, False),
    ({"range": [0, 1000], "limits": [0.5, 0, 0.05]}, False),
    ([0, 1000], False),
])
def test_validation(dav, ok):
    from ioos_model_comparisons.regions_store import validate
    errors, _ = validate({"currents": {"bool": True, "depths": [0], "depth_average": dav}})
    assert (not any("depth_average" in e for e in errors)) == ok
