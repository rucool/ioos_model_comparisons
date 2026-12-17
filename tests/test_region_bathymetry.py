"""platforms.region_bathymetry: per-region GEBCO, including across the antimeridian."""
import numpy as np
import pytest
import xarray as xr

from ioos_model_comparisons.platforms import region_bathymetry


@pytest.fixture
def gebco(tmp_path):
    # GEBCO layout: elevation(lat, lon), lon -180..180, both ascending.
    # Elevation encodes position so pieces can be checked after stitching.
    lon = np.arange(-180, 180, 0.25) + 0.125
    lat = np.arange(-90, 90, 0.25) + 0.125
    elev = (lon[None, :] * 10 + lat[:, None]).astype("float32")
    path = tmp_path / "gebco.nc"
    xr.Dataset(
        {"elevation": (("lat", "lon"), elev)},
        coords={"lon": lon, "lat": lat},
    ).to_netcdf(path)
    return str(path)


def test_ordinary_region(gebco):
    ds = region_bathymetry([-167, -138, 10, 27], step=1, pad=0, source=gebco)
    assert set(ds.data_vars) == {"z"}
    assert ds.z.dims == ("latitude", "longitude")
    assert -167 < ds.longitude.min() < -166.5 and -138.5 < ds.longitude.max() < -138


def test_fiji_crosses_antimeridian(gebco):
    # Fiji's extent from config/regions/fiji.yml (0-360 longitude).
    ds = region_bathymetry([139.75, 190.25, -30.25, -4.75], step=1, pad=0, source=gebco)
    lon = ds.longitude.values
    assert lon.min() > 139.75 and lon.max() < 190.25
    # One continuous, increasing axis through 180: no jump back to -180.
    assert np.all(np.diff(lon) > 0)
    assert np.allclose(np.diff(lon), 0.25)
    # The piece east of 180 is the data from -180.., moved to 180..
    east = ds.z.sel(longitude=180.125, method="nearest")
    lat0 = float(east.latitude[0])
    assert float(east[0]) == pytest.approx(-179.875 * 10 + lat0)


def test_region_east_of_antimeridian(gebco):
    ds = region_bathymetry([185, 200, 0, 10], step=1, pad=0, source=gebco)
    assert 185 < ds.longitude.min() and ds.longitude.max() < 200


def test_step_thins_grid(gebco):
    full = region_bathymetry([0, 10, 0, 10], step=1, pad=0, source=gebco)
    thin = region_bathymetry([0, 10, 0, 10], step=4, pad=0, source=gebco)
    assert thin.sizes["longitude"] == -(-full.sizes["longitude"] // 4)
