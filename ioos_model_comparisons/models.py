import xarray as xr
import numpy as np
from ioos_model_comparisons.calc import (
    calculate_transect,
    lon180to360,
    lon360to180,
    rotate_vector
    )
import os
import random
import time as _time
import copernicusmarine as cm
from dateutil import parser
import logging
logging.basicConfig(level=logging.INFO)  # or adjust logging level as needed
import cftime
import xarray as xr
import pandas as pd
from scipy.spatial import cKDTree
import datetime as dt
import re
from typing import Optional, List, Tuple
from functools import lru_cache
import requests

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

logger = logging.getLogger(__name__)

edict = {'water_temp': 'temperature',
        'water_u': 'u',
        'water_v': 'v',
        }

# =============================================================================
# LUSITANIA CONFIGURATION
# =============================================================================
# File naming: YYYYMMDDHH.nc (e.g., 2026010300.nc)
# Each file contains one complete day: from 00:00 GMT of the date to 00:00 GMT 
# of the next day. For example, 2026010300.nc covers 2026-01-03 00:00 GMT to 
# 2026-01-04 00:00 GMT.
#
# The model runs daily with a hindcast period (day -2), current day, and 
# 6 days ahead forecast, providing approximately 3-day forecast capability.
# =============================================================================

LUSITANIA_CONFIG = {
    'base_url': 'https://thredds.atlanticsense.com/thredds',
    'catalog_path': '/catalog/atlDatasets/Lusitania/catalog.html',
    'opendap_base': '/dodsC/atlDatasets/Lusitania/',
    'file_pattern': r'(\d{10})\.nc',  # YYYYMMDDHH.nc
    'timeout': 30,
}


def amseas(rename=False):
    url = "https://www.ncei.noaa.gov/thredds-coastal/dodsC/ncom_amseas_agg/AmSeas_Dec_17_2020_to_Current_best.ncd"
    ds = xr.open_dataset(url)
    ds.attrs['model'] = 'AMSEAS'
    if rename:
        ds = ds.rename(
            {
                "surf_el": "sea_surface_height",
                "water_temp": "temperature", 
                "water_u": "u",
                "water_v": "v"
                }
            )
    return ds


def rtofs_source(source='east'):
    """(url, model_attr, stream, version) for an RTOFS source, from rtofs.yml.

    source: 'east' / 'west' (operational stream) or 'parallel' /
    'parallel-west' (parallel stream, where configured). An RTOFS upgrade is an
    rtofs.yml edit — see docs/rtofs_upgrade.md.
    """
    from ioos_model_comparisons.registry import load_registry

    reg = load_registry()
    stream_name, _, domain = source.partition('-') if source.startswith('parallel') else ('operational', '', source)
    domain = domain or 'east'
    try:
        stream = reg.rtofs_stream(stream_name)
        url = stream.thredds[domain]
    except KeyError:
        raise ValueError(f"unknown RTOFS source {source!r} (rtofs.yml defines: " +
                         ", ".join(f"{s}:{','.join(v.thredds)}" for s, v in reg.rtofs.streams.items()) + ")")
    return url, stream.model_attr, stream_name, reg.rtofs_version_at(stream_name)


def rtofs(rename=None, source='east', chunks=None):
    from ioos_model_comparisons.registry import load_registry

    url, model, stream, version = rtofs_source(source)

    if chunks:
        ds = xr.open_dataset(url, chunks={"MT":1})  # <--- key change
    else:
        ds = xr.open_dataset(url)

    ds = ds.rename(load_registry().rtofs.rename)
    ds = ds.set_coords(['lon', 'lat'])

    # The scraped THREDDS aggregations occasionally contain duplicate
    # timestamps (e.g. both a nowcast and forecast file landing on the same
    # MT value). A non-unique time index breaks .sel(..., method="nearest"),
    # so drop duplicates here, keeping the most recently scraped file.
    if ds.get_index('time').duplicated().any():
        ds = ds.drop_duplicates('time', keep='last')

    ds.attrs['model'] = model
    ds.attrs['rtofs_stream'] = stream
    if version:
        ds.attrs['rtofs_version'] = version
    return ds

class RTOFS():
    def __init__(self) -> None:
        self._data_orig = self.load()
        self._data_orig = self._data_orig.set_coords(['u', 'v'])
        self.data = self._data_orig.copy()
        self.x = self.data.x.values
        self.y = self.data.y.values
        self.grid_lons = self.data.lon.values[0,:]
        self.grid_lats = self.data.lat.values[:,0]

    def load(self):
        url, model, _stream, _version = rtofs_source('east')
        ds = xr.open_dataset(url).set_coords(['lon', 'lat'])
        ds.attrs['model'] = model
        return ds

    def subset(self, extent):
         # Find x, y indexes of the area we want to subset
        lons_ind = np.interp(extent[:2], self.grid_lons, self.x)
        lats_ind = np.interp(extent[2:], self.grid_lats, self.y)

        # Use np.floor on the first index and np.ceiling on  the second index
        # of each slice in order to widen the area of the extent slightly.
        extent = [
            np.floor(lons_ind[0]).astype(int),
            np.ceil(lons_ind[1]).astype(int),
            np.floor(lats_ind[0]).astype(int),
            np.ceil(lats_ind[1]).astype(int)
        ]

        # Use the xarray .isel selector on x/y 
        # since we know the exact indexes we want to slice
        self.data = self._data_orig.isel(
            x=slice(extent[0], extent[1]),
            y=slice(extent[2], extent[3])
            )

    def transect(self, start, end, grid_spacing=5000):
        """
        # Return a transect 

        Args:
            start (array): Start of transect (lon, lat)
            end (array): End of transect (lon, lat)
            grid_spacing (int, optional): Distance (meters) between each point along transect. Defaults to 5000.

        Returns:
            _type_: _description_
        """
        return calculate_transect(start, end, grid_spacing)

    # @classmethod
    def profile(self, lon, lat, method='nearest'):
        # Find x, y indexes of the area we want to subset
        lons_ind = np.interp(lon, self.grid_lons, self.x)
        lats_ind = np.interp(lat, self.grid_lats, self.y)

        if method == 'nearest':
            xds = self._data_orig.sel(x=lons_ind, y=lats_ind, method='nearest')
            # rdsp = rds.sel(time=ctime, method='nearest')
        elif method == 'interp':
            xds = self._data_orig.interp(x=lons_ind, y=lats_ind)
        return xds
        

def gofs(rename=False):
    url = "https://tds.hycom.org/thredds/dodsC/GLBy0.08/expt_93.0"
    ds = _open_cf_dataset_sanitize_time(url, drop_variables="tau")
    ds.attrs['model'] = 'GOFS'
    if rename:
        ds = ds.rename(
            {
                "surf_el": "sea_surface_height",
                "water_temp": "temperature",
                "water_u": "u",
                "water_v": "v"
                }
            )
    return ds

def espc_uv_archive(rename=False, year=None):
    if year is None:
        year = pd.Timestamp.now().year
    url_u = f"https://tds.hycom.org/thredds/dodsC/ESPC-D-V02/u3z/{year}"
    url_v = f"https://tds.hycom.org/thredds/dodsC/ESPC-D-V02/v3z/{year}"

    # Open only selected variables
    ds_u = _open_cf_dataset_sanitize_time(url_u, drop_variables="tau")
    ds_v = _open_cf_dataset_sanitize_time(url_v, drop_variables="tau")

    # Manually combine variables into one dataset (no merge)
    ds = xr.Dataset()
    ds["water_u"] = ds_u["water_u"]
    ds["water_v"] = ds_v["water_v"]

    ds.attrs['model'] = 'ESPC'

    if rename:
        ds = ds.rename(
            {
                # "water_temp": "temperature",
                "water_u": "u",
                "water_v": "v"
            }
        )

    return ds

def espc_uv(rename=False):
    url_uv = "https://tds.hycom.org/thredds/dodsC/FMRC_ESPC-D-V02_uv3z/FMRC_ESPC-D-V02_uv3z_best.ncd"
    # url_ts = "https://tds.hycom.org/thredds/dodsC/FMRC_ESPC-D-V02_ts3z/FMRC_ESPC-D-V02_ts3z_best.ncd"

    # Open only selected variables
    ds_uv = _open_cf_dataset_sanitize_time(url_uv, drop_variables="tau")[["water_u", "water_v"]]
    # ds_ts = xr.open_dataset(url_ts, drop_variables="tau")#[["water_temp", 'salinity']]

    ds = ds_uv
    # Manually combine variables into one dataset (no merge)
    # ds = xr.Dataset()
    ds["water_u"] = ds_uv["water_u"]
    ds["water_v"] = ds_uv["water_v"]
    # ds["water_temp"] = ds_ts["water_temp"]
    # ds["salinity"] = ds_ts["salinity"]

    # The uv aggregation can split its variables across 'time' and 'time1'
    # too (seen December 2026: water_u on time, water_v on time1), which
    # leaves v with every forecast hour after a .sel(time=...).
    ds = _fold_time1(ds)

    ds.attrs['model'] = 'ESPC'

    if rename:
        ds = ds.rename(
            {
                # "water_temp": "temperature",
                "water_u": "u",
                "water_v": "v"
            }
        )

    return ds

def _fold_time1(ds):
    """Put every variable of an ESPC FMRC "best" dataset on one 'time' axis.

    The aggregation sometimes hands back two time axes, with some variables
    on 'time' and others on 'time1' (ts: water_temp on time1, salinity on
    time). Left alone, a .sel(time=...) only collapses the 'time' variables
    and the rest keep every forecast hour. Fold time1 back into time so one
    .sel reduces them all.
    """
    if "time1" not in ds.dims:
        return ds
    if "time" not in ds.dims:
        return ds.rename({"time1": "time"})

    time_vals = ds["time"].values
    time1_vals = ds["time1"].values
    if not np.array_equal(time1_vals, time_vals):
        # THREDDS occasionally publishes 'time' and 'time1' a step or two
        # out of sync (e.g. one axis has a trailing forecast hour the
        # other hasn't posted yet). Rather than fail outright, fold on
        # whatever timestamps both axes actually share.
        common = np.intersect1d(time_vals, time1_vals)
        if common.size == 0:
            raise ValueError(
                "ESPC 'time' and 'time1' axes share no timestamps -- "
                "cannot fold them into a single time dimension."
            )
        logger.warning(
            "ESPC 'time' (%d) and 'time1' (%d) axes differ -- folding on "
            "%d shared timestamp(s) and dropping the rest.",
            time_vals.size, time1_vals.size, common.size,
        )
        ds = ds.sel(time=common, time1=common)
    drop = [v for v in ("time_offset", "time1_offset", "time1_run")
            if v in ds.variables]
    ds = ds.drop_vars(drop)
    return xr.Dataset(
        {
            name: da.rename({"time1": "time"}) if "time1" in da.dims else da
            for name, da in ds.data_vars.items()
        },
        attrs=ds.attrs,
    )


def _open_cf_dataset_sanitize_time(url, drop_variables=None, chunks=None):
    # THREDDS FMRC aggregations occasionally leak an unmasked fill value (e.g. ~-6.4e270) into the time axis, which blows up CF decoding for the whole dataset.
    kwargs = dict(decode_times=False)
    if drop_variables is not None:
        kwargs["drop_variables"] = drop_variables
    if chunks:
        kwargs["chunks"] = chunks
    ds = xr.open_dataset(url, **kwargs)

    for time_dim in ("time", "time1"):
        if time_dim in ds.variables:
            raw = ds[time_dim].values
            valid = np.isfinite(raw) & (np.abs(raw) < 1e10)
            if not valid.all():
                logger.warning(
                    "%s: '%s' axis has %d invalid timestamp(s) -- dropping "
                    "them before decoding.",
                    url, time_dim, int((~valid).sum()),
                )
                ds = ds.isel({time_dim: valid})

    return xr.decode_cf(ds)


def espc_ts(rename=False, chunks=None):
    # url_uv = "https://tds.hycom.org/thredds/dodsC/FMRC_ESPC-D-V02_uv3z/FMRC_ESPC-D-V02_uv3z_best.ncd"
    url_ts = "https://tds.hycom.org/thredds/dodsC/FMRC_ESPC-D-V02_ts3z/FMRC_ESPC-D-V02_ts3z_best.ncd"

    # Open only selected variables
    # ds_uv = xr.open_dataset(url_uv, drop_variables="tau")[["water_u", "water_v"]]

    ds_ts = _open_cf_dataset_sanitize_time(url_ts, drop_variables="tau", chunks=chunks)

    ds = ds_ts
    # Manually combine variables into one dataset (no merge)
    # ds = xr.Dataset()
    # # ds["water_u"] = ds_uv["water_u"]
    # # ds["water_v"] = ds_uv["water_v"]
    # ds["water_temp"] = ds_ts["water_temp"]
    # ds["salinity"] = ds_ts["salinity"]

    ds = _fold_time1(ds)

    ds.attrs['model'] = 'ESPC'

    if rename:
        ds = ds.rename(
            {
                "water_temp": "temperature",
                # "water_u": "u",
                # "water_v": "v"
            }
        )

    return ds

def espc_ts_archive(rename=False, year=None):
    if year is None:
        year = pd.Timestamp.now().year
    url_s = f'https://tds.hycom.org/thredds/dodsC/ESPC-D-V02/s3z/{year}'
    url_t = f'https://tds.hycom.org/thredds/dodsC/ESPC-D-V02/t3z/{year}'

    # Open only selected variables
    ds_t = _open_cf_dataset_sanitize_time(url_t, drop_variables="tau")
    ds_s = _open_cf_dataset_sanitize_time(url_s, drop_variables="tau")

    # Manually combine variables into one dataset (no merge)
    ds = xr.Dataset()
    ds["water_temp"] = ds_t["water_temp"]
    ds["salinity"] = ds_s["salinity"]

    ds.attrs['model'] = 'ESPC'

    if rename:
        ds = ds.rename(
            {
                "water_temp": "temperature",
                # "water_u": "u",
                # "water_v": "v"
            }
        )

    return ds

class ESPC:
    '''
    Class for handling ESPC data with lazy loading and subsetting for specific times and regions.
    '''

    def __init__(self, uv=True, year=pd.Timestamp.now().year) -> None:
        '''
        Initialize the ESPC instance by lazily loading the datasets.
        '''
        self.datasets = {}  # Store datasets lazily in a dictionary
        self.year_loaded = year
        self._load_data()
        self.snapshot_cache = {}

    def _load_data(self):
        """Load individual datasets lazily and store them."""
        datasets = {
            'water_temp': f'https://tds.hycom.org/thredds/dodsC/ESPC-D-V02/t3z/{self.year_loaded}',
            'salinity': f'https://tds.hycom.org/thredds/dodsC/ESPC-D-V02/s3z/{self.year_loaded}',
            'water_u': f'https://tds.hycom.org/thredds/dodsC/ESPC-D-V02/u3z/{self.year_loaded}',
            'water_v': f'https://tds.hycom.org/thredds/dodsC/ESPC-D-V02/v3z/{self.year_loaded}'
        }
        # Lazy load and store each dataset in a dictionary
        for var, url in datasets.items():
            print(f"Loading {var} dataset...")
            self.datasets[var] = _open_cf_dataset_sanitize_time(url, drop_variables='tau', chunks={"MT": 1})  # Lazy load by default


    def get_variable(self, var_name):
        """
        Retrieve a variable lazily from the relevant dataset.

        Args:
        - var_name (str): Variable name to retrieve (temperature, salinity, u, v).
        
        Returns:
        - xarray.DataArray: The lazy-loaded variable.
        """
        if var_name in self.datasets:
            return self.datasets[var_name][var_name]
        raise ValueError(f"Variable {var_name} not found.")

    def get_subset(self, var_name, lon_extent, lat_extent, time=None):
        """
        Subset the data by variable, longitude/latitude extents, and time (optional).

        Args:
        - var_name (str): The variable to subset (e.g., 'temperature', 'salinity', 'u', 'v').
        - lon_extent (tuple): Longitude range for subsetting.
        - lat_extent (tuple): Latitude range for subsetting.
        - time (datetime): Optional time for subsetting.

        Returns:
        - xarray.DataArray: Subset of the requested variable.
        """
        lon_extent_360 = lon180to360(lon_extent)
        data = self.get_variable(var_name)

        # Handle extents that cross the prime meridian (lon_min_360 > lon_max_360)
        if lon_extent_360[0] > lon_extent_360[1]:
            mask = (data.lon >= lon_extent_360[0]) | (data.lon <= lon_extent_360[1])
            subset = data.where(mask, drop=True).sel(lat=slice(lat_extent[0], lat_extent[1]))
        else:
            subset = data.sel(lon=slice(lon_extent_360[0], lon_extent_360[1]),
                              lat=slice(lat_extent[0], lat_extent[1]))

        subset['lon'] = lon360to180(subset['lon'])
        subset = subset.sortby('lon')
        if time:
            subset = subset.sel(time=time)  # Exact match only
        return subset

    def get_combined_subset(self, lon_extent, lat_extent, time=None, uv=True):
        """
        Get a combined subset of all variables (temperature, salinity, u, v) for the given extents and time.

        Args:
        - lon_extent (tuple): Longitude range for subsetting.
        - lat_extent (tuple): Latitude range for subsetting.
        - time (datetime): Optional time for subsetting.

        Returns:
        - xarray.Dataset: Dataset with temperature, salinity, u, and v.
        """
        # temperature = self.get_subset('temperature', lon_extent, lat_extent, time)
        salinity = self.get_subset('salinity', lon_extent, lat_extent, time)

        u = self.get_subset('water_u', lon_extent, lat_extent, time)
        v = self.get_subset('water_v', lon_extent, lat_extent, time)

        ds = xr.Dataset(
            {'salinity': salinity,
             'u': u,
             'v': v,
             }
            )

        # ds = ds.rename(
        #     {
        #         'water_u': 'u',
        #         'water_v': 'v',
        #         # 'water_temp': 'temperature'
        #         }
        #     )
        # xr.Dataset(
        #     {'temperature': temperature,
        #      'salinity': salinity, 
        #      'u': u,
        #      'v': v}
        # )

        ds.attrs['model'] = 'ESPC'

        return ds
    


    @staticmethod
    def _is_flat_profile(da, dim='depth', atol=1e-4):
        """
        Check whether a profile is suspiciously constant across depth.

        ESPC has occasionally published a newest time step where a variable
        (seen so far with salinity) is filled with a single repeated value
        at every depth instead of a real profile -- almost certainly a
        placeholder/incomplete write upstream rather than real ocean
        structure. This flags that case so callers can fall back to the
        previous time step instead of silently plotting/using it.
        """
        if dim not in da.dims or da.sizes[dim] < 2:
            return False
        vals = np.asarray(da.values, dtype=float)
        valid = vals[~np.isnan(vals)]
        if valid.size < 2:
            return False
        return bool(np.allclose(valid, valid[0], atol=atol))

    def _select_point_with_fallback(self, da, lon, lat, time, max_time_fallback=4):
        """
        Select the nearest time/lon/lat point from `da`, stepping backward
        through earlier time steps (up to `max_time_fallback` steps) if the
        selected profile is flat with depth (see `_is_flat_profile`).
        """
        da_pt = da.sel(time=time, lon=lon, lat=lat, method='nearest')

        if not self._is_flat_profile(da_pt):
            return da_pt

        times = da['time'].values
        sel_time = da_pt['time'].values
        idx = int(np.argmin(np.abs(times - sel_time)))

        for step in range(1, max_time_fallback + 1):
            prev_idx = idx - step
            if prev_idx < 0:
                break
            candidate = da.sel(time=times[prev_idx], lon=lon, lat=lat, method='nearest')
            if not self._is_flat_profile(candidate):
                print(f"ESPC: '{da.name}' at {pd.Timestamp(sel_time)} was flat with depth "
                      f"(likely a bad/incomplete upstream time step); falling back to "
                      f"{pd.Timestamp(times[prev_idx])}")
                return candidate

        print(f"ESPC: '{da.name}' at {pd.Timestamp(sel_time)} was flat with depth and stayed "
              f"flat after stepping back {max_time_fallback} time steps; returning it as-is")
        return da_pt

    def get_point(self, lon, lat, time, interp=False, vars=None):
        """
        Retrieve data for a specific lon/lat/time point.

        Returns:
        - xarray.Dataset
        """

        if vars is None:
            vars = ['temperature', 'salinity', 'u', 'v']

        def convert_var(var):
            """
            Convert variable names to standard names.

            Args:
            - var (str): Variable name to convert.

            Returns:
            - str: Converted variable name.
            """

            if var == 'temperature':
                return 'water_temp'
            elif var == 'u':
                return 'water_u'
            elif var == 'v':
                return 'water_v'
            else:
                return var


        lon = lon180to360(lon)

        var_data = []

        for var in vars:

            var = convert_var(var)

            da = self.get_variable(var)
            if interp:
                da = da.interp(time=time, lon=lon, lat=lat)
            else:
                da = self._select_point_with_fallback(da, lon, lat, time)
            var_data.append(da)

        ds = xr.merge(var_data, compat='override')

        # Rename variables only if needed
        rename_map = {
            'water_temp': 'temperature',
            'water_u': 'u',
            'water_v': 'v'
        }
        ds = ds.rename({k: v for k, v in rename_map.items() if k in ds.data_vars})

        # Adjust lon back to -180 to 180
        if 'lon' in ds.coords:
            ds['lon'] = lon360to180(ds['lon'])

        ds.attrs['model'] = 'ESPC'

        return ds

class CMEMS:
    '''
    Class for handling CMEMS data with lazy loading and subsetting for specific times and regions.
    '''

    def __init__(self, username=None, password=None) -> None:
        '''
        Initialize the CMEMS instance with user credentials.

        Credentials resolve in this order: the arguments, then the
        CMEMS_USERNAME/CMEMS_PASSWORD environment variables (including a repo
        .env, via env.load_env), then the copernicusmarine toolbox's own
        resolution (COPERNICUSMARINE_SERVICE_USERNAME/PASSWORD or the file
        written by `copernicusmarine login`). Never hardcode them here.

        Args:
        - username (str): CMEMS username.
        - password (str): CMEMS password.
        '''
        from ioos_model_comparisons.env import load_env
        load_env()
        self.username = username or os.getenv('CMEMS_USERNAME') or None
        self.password = password or os.getenv('CMEMS_PASSWORD') or None
        if not (self.username and self.password):
            logger.info("CMEMS_USERNAME/CMEMS_PASSWORD not set; falling back "
                        "to copernicusmarine's stored credentials")
        self.datasets = {}  # Store datasets lazily in a dictionary
        self._load_data()

    def _load_data(self):
        """Load individual datasets lazily and store them."""
        datasets = {
            'temperature': "cmems_mod_glo_phy-thetao_anfc_0.083deg_PT6H-i",
            'salinity': "cmems_mod_glo_phy-so_anfc_0.083deg_PT6H-i",
            'currents': "cmems_mod_glo_phy-cur_anfc_0.083deg_PT6H-i"
        }
        # Lazy load and store each dataset in a dictionary
        for var, dataset_id in datasets.items():
            self.datasets[var] = self._load_single_dataset(dataset_id)

    def _load_single_dataset(self, dataset_id):
        """Lazy load a single dataset from CMEMS."""
        return cm.open_dataset(
            dataset_id=dataset_id,
            username=self.username,
            password=self.password,
            chunk_size_limit=0,
            service = "arco-geo-series"
        )  # Lazy load by default

    def get_variable(self, var_name):
        """
        Retrieve a variable lazily from the relevant dataset.

        Args:
        - var_name (str): Variable name to retrieve (temperature, salinity, currents).
        
        Returns:
        - xarray.DataArray: The lazy-loaded variable.
        """
        if var_name == 'temperature':
            return self.datasets['temperature']['thetao']  # Lazy access to temperature
        elif var_name == 'salinity':
            return self.datasets['salinity']['so']  # Lazy access to salinity
        elif var_name in ['uo', 'vo']:
            return self.datasets['currents'][var_name]  # Lazy access to current components
        else:
            raise ValueError(f"Variable {var_name} not recognized.")

    def get_subset(self, var_name, lon_extent, lat_extent, time=None):
        """
        Subset the data by variable, longitude/latitude extents, and time (optional).

        Args:
        - var_name (str): The variable to subset (e.g., 'temperature', 'salinity', 'u', 'v').
        - lon_extent (tuple): Longitude range for subsetting.
        - lat_extent (tuple): Latitude range for subsetting.
        - time (datetime): Optional time for subsetting.

        Returns:
        - xarray.DataArray: Subset of the requested variable.
        """
        data = self.get_variable(var_name)
        subset = data.sel(
            longitude=slice(lon_extent[0], lon_extent[1]),
            latitude=slice(lat_extent[0], lat_extent[1]),
        )

        if time is not None and "time" in subset.coords:
            target_time = pd.to_datetime(time)
            try:
                subset = subset.sel(time=target_time)
            except KeyError:
                interpolated = subset.interp(
                    time=xr.DataArray([np.datetime64(target_time)], dims="time"),
                    kwargs={"fill_value": "extrapolate"},
                )
                subset = interpolated.squeeze("time", drop=True)

        return subset

    def get_combined_subset(self, lon_extent, lat_extent, time=None):
        """
        Get a combined subset of all variables (temperature, salinity, u, v) for the given extents and time.

        Args:
        - lon_extent (tuple): Longitude range for subsetting.
        - lat_extent (tuple): Latitude range for subsetting.
        - time (datetime): Optional time for subsetting.

        Returns:
        - xarray.Dataset: Dataset with temperature, salinity, u, and v.
        """
        temperature = self.get_subset('temperature', lon_extent, lat_extent, time)
        salinity = self.get_subset('salinity', lon_extent, lat_extent, time)
        u = self.get_subset('uo', lon_extent, lat_extent, time)
        v = self.get_subset('vo', lon_extent, lat_extent, time)

        ds = xr.merge(
            [
                temperature.to_dataset(name='temperature'),
                salinity.to_dataset(name='salinity'),
                u.rename('u').to_dataset(name='u'),
                v.rename('v').to_dataset(name='v'),
            ],
            join='inner'
        )
        ds.attrs['model'] = 'CMEMS'

        rename_map = {}
        if 'longitude' in ds.coords:
            rename_map['longitude'] = 'lon'
        if 'latitude' in ds.coords:
            rename_map['latitude'] = 'lat'
        if rename_map:
            ds = ds.rename(rename_map)

        return ds

    def get_point(self, lon, lat, time, interp=False, vars=None):
        """
        Retrieve data for a specific longitude and latitude point at a certain time.

        Args:
        - lon (float): Longitude of the point.
        - lat (float): Latitude of the point.
        - time (datetime, optional): Time for subsetting. Defaults to None.

        Returns:
        - xarray.Dataset: Dataset containing temperature, salinity, u, and v at the specific point and time.
        """
        # Check if vars is provided, if not, use default variables
        if vars is None:
            vars = ['temperature', 'salinity', 'uo', 'vo']
        # lon = lon180to360(lon)

        xr_dict = {}

        # Retrieve the variables
        if 'temperature' in vars:
            temperature = self.get_variable('temperature')

            if interp:
                temperature = temperature.interp(time=time, longitude=lon, latitude=lat)
            else:
                temperature = temperature.sel(time=time, longitude=lon, latitude=lat, method='nearest')
            
            xr_dict['temperature'] = temperature

        if 'salinity' in vars:
            salinity = self.get_variable('salinity')
            if interp:
                salinity = salinity.interp(time=time, longitude=lon, latitude=lat)
            else:
                salinity = salinity.sel(time=time, longitude=lon, latitude=lat, method='nearest')

            xr_dict['salinity'] = salinity

        if 'currents' in vars:
            u = self.get_variable('uo')
            v = self.get_variable('vo')
            if interp:
                u = u.interp(time=time, longitude=lon, latitude=lat)
                v = v.interp(time=time, longitude=lon, latitude=lat)
            else:
                u = u.sel(longitude=lon, time=time, latitude=lat, method='nearest')
                v = v.sel(longitude=lon, time=time, latitude=lat, method='nearest')

            xr_dict['u'] = u
            xr_dict['v'] = v
        # Iteratively merge the variables into a single dataset when ready

        ds = xr.Dataset(xr_dict)
        ds.attrs['model'] = 'CMEMS'

        ds = ds.rename(
            {
                'longitude': 'lon',
                'latitude': 'lat'
                }
            )
        # ds.load()

        return ds


# =============================================================================
# LUSITANIA MODEL FUNCTIONS
# =============================================================================

def _parse_lusitania_catalog(timeout: int = 30) -> List[Tuple[dt.datetime, str]]:
    """
    Parse the Lusitania_Vertical THREDDS catalog to get available files.
    
    Parameters
    ----------
    timeout : int, optional
        Request timeout in seconds
        
    Returns
    -------
    list of tuple
        List of (datetime, filename) tuples sorted by date ascending
    """
    catalog_url = (
        f"{LUSITANIA_CONFIG['base_url']}{LUSITANIA_CONFIG['catalog_path']}"
    )
    
    try:
        response = requests.get(catalog_url, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        logger.error(f"Failed to fetch Lusitania catalog: {exc}")
        return []
    
    # Parse HTML to find netCDF file links
    pattern = re.compile(LUSITANIA_CONFIG['file_pattern'])
    available_files = []
    
    if BeautifulSoup is not None:
        soup = BeautifulSoup(response.text, 'html.parser')
        for link in soup.find_all('a'):
            text = link.get_text(strip=True)
            match = pattern.search(text)
            if match:
                date_str = match.group(1)
                try:
                    file_date = dt.datetime.strptime(date_str, '%Y%m%d%H')
                    available_files.append((file_date, text))
                except ValueError as exc:
                    logger.warning(f"Could not parse date from {text}: {exc}")
                    continue
    else:
        # Fallback: use regex on raw HTML
        for match in pattern.finditer(response.text):
            date_str = match.group(1)
            filename = f"{date_str}.nc"
            try:
                file_date = dt.datetime.strptime(date_str, '%Y%m%d%H')
                if (file_date, filename) not in available_files:
                    available_files.append((file_date, filename))
            except ValueError as exc:
                logger.warning(f"Could not parse date from {filename}: {exc}")
                continue
    
    available_files.sort(key=lambda x: x[0])
    
    logger.info(f"Found {len(available_files)} Lusitania files in catalog")
    if available_files:
        logger.info(f"Date range: {available_files[0][0]} to {available_files[-1][0]}")
    
    return available_files


@lru_cache(maxsize=1)
def _get_lusitania_catalog() -> List[Tuple[dt.datetime, str]]:
    """Get cached catalog listing (refreshes once per session)."""
    return _parse_lusitania_catalog(timeout=LUSITANIA_CONFIG['timeout'])


def _find_lusitania_file(
    target_time: dt.datetime,
    available_files: Optional[List[Tuple[dt.datetime, str]]] = None,
    method: str = 'nearest'
) -> Optional[Tuple[dt.datetime, str]]:
    """
    Find the Lusitania file nearest to the target time.
    
    Since each file contains one full day (00:00 GMT to 00:00 GMT next day),
    for a target time in the middle of a day, use method='before' to ensure
    you get the file that contains that timestamp.
    
    Parameters
    ----------
    target_time : datetime
        Target time to match
    available_files : list, optional
        List of (datetime, filename) tuples. If None, fetches from catalog.
    method : str, optional
        Selection method: 
        - 'nearest': Find file with minimum time difference (default)
        - 'before': Find latest file with start time <= target (recommended 
          for getting the file containing a specific timestamp)
        - 'after': Find earliest file with start time >= target
        
    Returns
    -------
    tuple or None
        (datetime, filename) of the best matching file, or None if no match
    """
    if available_files is None:
        available_files = _get_lusitania_catalog()
    
    if not available_files:
        logger.warning("No Lusitania files available in catalog")
        return None
    
    # Make target_time naive if it has timezone info
    if target_time.tzinfo is not None:
        target_time = target_time.replace(tzinfo=None)
    
    if method == 'before':
        candidates = [f for f in available_files if f[0] <= target_time]
        if not candidates:
            logger.warning(f"No Lusitania files available before {target_time}")
            return None
        return candidates[-1]
    
    elif method == 'after':
        candidates = [f for f in available_files if f[0] >= target_time]
        if not candidates:
            logger.warning(f"No Lusitania files available after {target_time}")
            return None
        return candidates[0]
    
    else:  # 'nearest'
        best_match = None
        min_diff = None
        
        for file_date, filename in available_files:
            diff = abs((file_date - target_time).total_seconds())
            if min_diff is None or diff < min_diff:
                min_diff = diff
                best_match = (file_date, filename)
        
        if best_match:
            logger.info(
                f"Nearest Lusitania file to {target_time}: "
                f"{best_match[1]} (offset: {min_diff/3600:.1f} hours)"
            )
        
        return best_match


def lusitania_uv(target_time: Optional[dt.datetime] = None, rename: bool = True, method: str = 'nearest'):
    """
    Load Lusitania model data from the AtlanticSense THREDDS server.
    
    This function crawls the THREDDS catalog to find the file closest to the
    requested time, then loads the data via OPeNDAP.
    
    File Structure
    --------------
    Each file (e.g., 2026010300.nc) contains one complete day of data:
    from 00:00 GMT of the file date to 00:00 GMT of the next day.
    
    The model runs daily with hindcast (day -2), current day, and 6-day 
    forecast, providing approximately 3-day forecast capability.
    
    Parameters
    ----------
    target_time : datetime, optional
        Target time to load. If None, loads the most recent available file.
        The function will find the file whose date contains this time.
    rename : bool, optional
        If True, rename velocity variables to 'u' and 'v' for consistency.
        Default True.
    method : str, optional
        Time matching method: 'nearest', 'before', or 'after'. Default 'nearest'.
        
    Returns
    -------
    xr.Dataset or None
        Dataset containing velocity variables, or None if loading fails.
        
    Examples
    --------
    >>> # Load most recent data
    >>> ds = lusitania_uv()
    
    >>> # Load data for a specific date (will get file containing that time)
    >>> ds = lusitania_uv(target_time=dt.datetime(2026, 1, 7, 12, 0))
    """
    # If no target time, use most recent file
    if target_time is None:
        available = _get_lusitania_catalog()
        if not available:
            logger.error("No Lusitania files available")
            return None
        file_date, filename = available[-1]
        logger.info(f"Loading most recent Lusitania file: {filename}")
    else:
        result = _find_lusitania_file(target_time, method=method)
        if result is None:
            return None
        file_date, filename = result
    
    # Construct OPeNDAP URL
    opendap_url = (
        f"{LUSITANIA_CONFIG['base_url']}"
        f"{LUSITANIA_CONFIG['opendap_base']}{filename}"
    )
    
    logger.info(f"Loading Lusitania data from: {opendap_url}")
    
    try:
        ds = xr.open_dataset(opendap_url)
        
        logger.info(f"Lusitania variables: {list(ds.data_vars)}")
        logger.info(f"Lusitania coordinates: {list(ds.coords)}")
        logger.info(f"Lusitania dimensions: {dict(ds.dims)}")
        
        ds.attrs['model'] = 'Lusitania'
        ds.attrs['source_file'] = filename
        ds.attrs['source_url'] = opendap_url
        
        if rename:
            rename_map = {}
            u_candidates = ['uo', 'water_u', 'u_velocity', 'U', 'ucur']
            v_candidates = ['vo', 'water_v', 'v_velocity', 'V', 'vcur']
            
            for u_name in u_candidates:
                if u_name in ds.data_vars:
                    rename_map[u_name] = 'u'
                    break
            
            for v_name in v_candidates:
                if v_name in ds.data_vars:
                    rename_map[v_name] = 'v'
                    break
            
            if rename_map:
                logger.info(f"Renaming variables: {rename_map}")
                ds = ds.rename(rename_map)
        
        return ds
        
    except Exception as exc:
        logger.error(f"Failed to load Lusitania data: {exc}")
        return None


def clear_lusitania_cache():
    """Clear the cached Lusitania catalog listing."""
    _get_lusitania_catalog.cache_clear()
    logger.info("Lusitania catalog cache cleared")


class Lusitania:
    """
    Class for handling Lusitania model data with lazy loading and subsetting.
    
    Similar interface to ESPC and CMEMS classes.
    
    File Structure
    --------------
    Each file (e.g., 2026010300.nc) contains one complete day of data:
    from 00:00 GMT of the file date to 00:00 GMT of the next day.
    
    The model runs daily with hindcast (day -2), current day, and 6-day 
    forecast, providing approximately 3-day forecast capability.
    
    Examples
    --------
    >>> lus = Lusitania()
    >>> ds = lus.get_combined_subset([-20, -10], [30, 40])
    
    >>> # Load for a specific date
    >>> lus = Lusitania(target_time=dt.datetime(2026, 1, 7))
    >>> ds = lus.get_combined_subset([-20, -10], [30, 40])
    """
    
    def __init__(self, target_time: Optional[dt.datetime] = None) -> None:
        """
        Initialize the Lusitania instance by loading the dataset.
        
        Parameters
        ----------
        target_time : datetime, optional
            Target time to load. If None, loads most recent available file.
        """
        self.target_time = target_time
        self.dataset = None
        self._load_data()
    
    def _load_data(self):
        """Load the Lusitania dataset."""
        logger.info("Loading Lusitania dataset...")
        self.dataset = lusitania_uv(target_time=self.target_time, rename=True)
        
        if self.dataset is not None:
            # Identify coordinate names
            self.lon_coord = None
            self.lat_coord = None
            
            for coord in ['lon', 'longitude', 'nav_lon']:
                if coord in self.dataset.coords or coord in self.dataset.dims:
                    self.lon_coord = coord
                    break
            
            for coord in ['lat', 'latitude', 'nav_lat']:
                if coord in self.dataset.coords or coord in self.dataset.dims:
                    self.lat_coord = coord
                    break
            
            logger.info(f"Lusitania loaded: lon_coord={self.lon_coord}, lat_coord={self.lat_coord}")
    
    def get_variable(self, var_name: str):
        """
        Retrieve a variable from the dataset.
        
        Parameters
        ----------
        var_name : str
            Variable name to retrieve ('u', 'v', 'temperature', etc.)
            
        Returns
        -------
        xarray.DataArray
            The requested variable.
        """
        if self.dataset is None:
            raise ValueError("Dataset not loaded")
        
        if var_name in self.dataset.data_vars:
            return self.dataset[var_name]
        raise ValueError(f"Variable {var_name} not found in Lusitania dataset")
    
    def get_subset(self, var_name: str, lon_extent, lat_extent, time=None):
        """
        Subset the data by variable, longitude/latitude extents, and time.
        
        Parameters
        ----------
        var_name : str
            The variable to subset (e.g., 'u', 'v').
        lon_extent : tuple
            Longitude range for subsetting (lon_min, lon_max).
        lat_extent : tuple
            Latitude range for subsetting (lat_min, lat_max).
        time : datetime, optional
            Time for subsetting.
            
        Returns
        -------
        xarray.DataArray
            Subset of the requested variable.
        """
        data = self.get_variable(var_name)
        
        # Build selection dict based on coordinate names
        sel_dict = {}
        
        if self.lon_coord:
            sel_dict[self.lon_coord] = slice(lon_extent[0], lon_extent[1])
        if self.lat_coord:
            sel_dict[self.lat_coord] = slice(lat_extent[0], lat_extent[1])
        
        subset = data.sel(**sel_dict)
        
        if time is not None and 'time' in subset.coords:
            subset = subset.sel(time=time, method='nearest')
        
        return subset
    
    def get_combined_subset(self, lon_extent, lat_extent, time=None):
        """
        Get a combined subset of u and v for the given extents and time.
        
        Parameters
        ----------
        lon_extent : tuple
            Longitude range for subsetting (lon_min, lon_max).
        lat_extent : tuple
            Latitude range for subsetting (lat_min, lat_max).
        time : datetime, optional
            Time for subsetting.
            
        Returns
        -------
        xarray.Dataset
            Dataset with u and v velocity components.
        """
        if self.dataset is None:
            logger.error("Lusitania dataset not loaded")
            return None
        
        u = self.get_subset('u', lon_extent, lat_extent, time)
        v = self.get_subset('v', lon_extent, lat_extent, time)
        
        ds = xr.Dataset({'u': u, 'v': v})
        ds.attrs['model'] = 'Lusitania'
        
        # Standardize coordinate names if needed
        rename_coords = {}
        if self.lon_coord and self.lon_coord != 'lon':
            rename_coords[self.lon_coord] = 'lon'
        if self.lat_coord and self.lat_coord != 'lat':
            rename_coords[self.lat_coord] = 'lat'
        
        if rename_coords:
            ds = ds.rename(rename_coords)
        
        return ds
    
    def get_point(self, lon: float, lat: float, time=None, interp: bool = False):
        """
        Retrieve data for a specific lon/lat point.
        
        Parameters
        ----------
        lon : float
            Longitude of the point.
        lat : float
            Latitude of the point.
        time : datetime, optional
            Time for selection.
        interp : bool, optional
            If True, interpolate to exact location. If False, use nearest.
            
        Returns
        -------
        xarray.Dataset
            Dataset containing u and v at the specific point.
        """
        if self.dataset is None:
            raise ValueError("Dataset not loaded")
        
        sel_dict = {}
        if self.lon_coord:
            sel_dict[self.lon_coord] = lon
        if self.lat_coord:
            sel_dict[self.lat_coord] = lat
        
        if interp:
            ds = self.dataset.interp(**sel_dict)
        else:
            ds = self.dataset.sel(**sel_dict, method='nearest')
        
        if time is not None and 'time' in ds.coords:
            if interp:
                ds = ds.interp(time=time)
            else:
                ds = ds.sel(time=time, method='nearest')
        
        ds.attrs['model'] = 'Lusitania'
        return ds


def cnaps(rename=False):
    url = "http://3.236.148.88:8080/thredds/dodsC/fmrc/useast_coawst_roms/COAWST-ROMS_SWAN_Forecast_Model_Run_Collection_best.ncd"
    ds = xr.open_dataset(url)
    ds = ds.drop('ocean_time').squeeze()
    ds.attrs['model'] = 'CNAPS'

    if rename:
        ds = ds.rename(
            {
                'temp': 'temperature',
                'salt': 'salinity',
                'lat_rho': 'lat',
                'lon_rho': 'lon',
                'u_eastward': 'u',
                'v_northward': 'v'
                }
            )
    return ds


# =============================================================================
# DOPPIO (ROMS) — Rutgers University high-resolution East Coast model
# =============================================================================
DOPPIO_URL = (
    "https://tds.marine.rutgers.edu/thredds/dodsC/"
    "roms/doppio/2017_da/his/History_Best"
)
DOPPIO_DEPTHS = [
    0, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90,
    100, 125, 150, 200, 250, 300, 350, 400, 500, 600, 700, 800, 900, 1000,
    1250, 1500, 2000, 2500, 3000, 4000, 5000,
]  # matches RTOFS depth levels (m)


def _roms_s_to_z(h, hc, Cs_r, s_rho, Vtransform):
    """Compute ROMS z-depths (positive-down, metres) from s-coordinates.

    Assumes free-surface zeta = 0 (mean-depth approximation).
    Returns array of shape (s_rho, eta_rho, xi_rho).
    """
    h  = np.asarray(h,    dtype=float)
    Cs = np.asarray(Cs_r, dtype=float)[:, None, None]
    s  = np.asarray(s_rho, dtype=float)[:, None, None]
    H  = h[None, :, :]

    if int(Vtransform) == 2:
        S = (hc * s + H * Cs) / (hc + H)
        z = S * H
    else:  # Vtransform == 1
        S = hc * s + (H - hc) * Cs
        z = S

    return -z  # ROMS z is negative-up; return positive-down


def _roms_interp_to_z(data, z_rho, target_depths):
    """Interpolate ROMS data from terrain-following s-levels to fixed z-depths.

    Parameters
    ----------
    data          : ndarray (s_rho, eta, xi)
    z_rho         : ndarray (s_rho, eta, xi) - positive-down metres.
                    z_rho[0] is the deepest level, z_rho[-1] is nearest the surface.
    target_depths : sequence of target depths in metres (positive-down).

    Returns
    -------
    ndarray (len(target_depths), eta, xi)
    """
    ns, neta, nxi = data.shape
    td = np.asarray(target_depths, dtype=float)
    nd = len(td)
    N  = neta * nxi

    dr = data.reshape(ns, N)
    zr = z_rho.reshape(ns, N)

    # Flip so axis-0 goes from surface (small z) to bottom (large z)
    dr = dr[::-1, :]
    zr = zr[::-1, :]

    result = np.full((nd, N), np.nan, dtype=float)

    for k, depth in enumerate(td):
        idx = np.sum(zr < depth, axis=0).astype(int)   # columns shallower than depth

        below   = idx >= ns
        surface = idx == 0

        idx_hi = np.clip(idx,     1, ns - 1)
        idx_lo = np.clip(idx - 1, 0, ns - 2)
        col    = np.arange(N)

        z_lo = zr[idx_lo, col];  z_hi = zr[idx_hi, col]
        d_lo = dr[idx_lo, col];  d_hi = dr[idx_hi, col]

        dz  = z_hi - z_lo
        w   = np.where(dz > 0, (depth - z_lo) / dz, 0.5)
        w   = np.clip(w, 0.0, 1.0)
        val = d_lo + w * (d_hi - d_lo)

        # Mask below-bathymetry and NaN source cells
        val = np.where(below | np.isnan(d_lo) | np.isnan(d_hi), np.nan, val)
        # At surface: extrapolate with the shallowest valid level
        val = np.where(surface & ~np.isnan(dr[0, col]), dr[0, col], val)

        result[k] = val

    return result.reshape(nd, neta, nxi)


def _doppio_at_time(raw_ds, z_rho, time, method='nearest'):
    """Select one time step from the raw Doppio dataset and return on z-levels.

    Returns xarray.Dataset with:
    - variables: temperature, salinity, u, v, zeta
    - coords: depth (m, positive-down), lon (2D), lat (2D), time (scalar)
    - dims: depth, y, x   (y=eta_rho, x=xi_rho — matches RTOFS convention)
    """
    ds_t = raw_ds.sel(time=time, method=method)

    temp = ds_t['temp'].values   # (s_rho, eta_rho, xi_rho)
    salt = ds_t['salt'].values
    ns, neta, nxi = temp.shape

    # Interpolate u from (s_rho, eta_u, xi_u) to rho-points
    u_s = ds_t['u'].values                               # (ns, neta, nxi-1)
    u_r = np.empty((ns, neta, nxi))
    u_r[:, :, 0]    = u_s[:, :, 0]
    u_r[:, :, 1:-1] = 0.5 * (u_s[:, :, :-1] + u_s[:, :, 1:])
    u_r[:, :, -1]   = u_s[:, :, -1]

    # Interpolate v from (s_rho, eta_v, xi_v) to rho-points
    v_s = ds_t['v'].values                               # (ns, neta-1, nxi)
    v_r = np.empty((ns, neta, nxi))
    v_r[:, 0, :]    = v_s[:, 0, :]
    v_r[:, 1:-1, :] = 0.5 * (v_s[:, :-1, :] + v_s[:, 1:, :])
    v_r[:, -1, :]   = v_s[:, -1, :]

    temp_z = _roms_interp_to_z(temp, z_rho, DOPPIO_DEPTHS)
    salt_z = _roms_interp_to_z(salt, z_rho, DOPPIO_DEPTHS)
    u_z    = _roms_interp_to_z(u_r,  z_rho, DOPPIO_DEPTHS)
    v_z    = _roms_interp_to_z(v_r,  z_rho, DOPPIO_DEPTHS)

    lon2d = raw_ds['lon_rho'].values   # (eta_rho, xi_rho)
    lat2d = raw_ds['lat_rho'].values

    ds_out = xr.Dataset(
        {
            'temperature': (['depth', 'y', 'x'], temp_z,
                            {'units': 'degrees_C', 'long_name': 'Temperature'}),
            'salinity':    (['depth', 'y', 'x'], salt_z,
                            {'units': 'psu', 'long_name': 'Salinity'}),
            'u':           (['depth', 'y', 'x'], u_z,
                            {'units': 'm s-1', 'long_name': 'Eastward velocity'}),
            'v':           (['depth', 'y', 'x'], v_z,
                            {'units': 'm s-1', 'long_name': 'Northward velocity'}),
            'zeta':        (['y', 'x'], ds_t['zeta'].values,
                            {'units': 'm', 'long_name': 'Sea surface height'}),
        },
        coords={
            'depth': (['depth'], DOPPIO_DEPTHS, {'units': 'm', 'positive': 'down'}),
            'lon':   (['y', 'x'], lon2d, {'units': 'degrees_east'}),
            'lat':   (['y', 'x'], lat2d, {'units': 'degrees_north'}),
            'time':  ds_t['time'].values,
        },
    )
    ds_out.attrs['model'] = 'Doppio'
    return ds_out


class Doppio:
    """Doppio ROMS model with lazy loading and s→z coordinate conversion.

    Use .sel(time=...) to retrieve data for a specific time. Returns an
    xarray.Dataset with temperature, salinity, u, v on fixed depth levels
    and 2-D lon/lat coordinates — compatible with the rest of the comparison
    framework.

    Examples
    --------
    >>> dop = Doppio()
    >>> ds  = dop.sel(time=datetime(2024, 6, 1))
    >>> ds['temperature'].sel(depth=0, method='nearest')
    """

    def __init__(self):
        # Open once to read static metadata, then close immediately.
        # Re-opening per sel() call avoids persistent OPeNDAP connections that
        # cause NC_EAUTH failures when multiple worker processes hit the THREDDS
        # server simultaneously.
        _ds = xr.open_dataset(DOPPIO_URL)
        self._z_rho   = _roms_s_to_z(
            _ds['h'].values,
            float(_ds['hc']),
            _ds['Cs_r'].values,
            _ds['s_rho'].values,
            int(_ds['Vtransform']),
        )
        self._lon_rho = _ds['lon_rho'].values
        self._lat_rho = _ds['lat_rho'].values
        _grid_shape   = _ds['h'].shape
        _max_depth    = float(self._z_rho.max())
        _ds.close()
        self.attrs = {'model': 'Doppio'}
        logger.info("Doppio loaded. Grid: %s  Max depth: %.0f m", _grid_shape, _max_depth)

    def sel(self, time=None, method='nearest', **kwargs):
        """Return dataset at *time* with depth coordinate in metres."""
        if time is None:
            raise ValueError("time is required")
        last_exc = None
        for attempt in range(4):
            if attempt > 0:
                _time.sleep(2 ** attempt + random.uniform(0, 1))
            ds = xr.open_dataset(DOPPIO_URL)
            try:
                return _doppio_at_time(ds, self._z_rho, time, method=method)
            except RuntimeError as e:
                last_exc = e
            finally:
                ds.close()
        raise last_exc

    def subset_indices(self, extent):
        """Return (eta_slice, xi_slice) for the bounding box *extent* = [lon0,lon1,lat0,lat1]."""
        mask = ((self._lon_rho >= extent[0]) & (self._lon_rho <= extent[1]) &
                (self._lat_rho >= extent[2]) & (self._lat_rho <= extent[3]))
        eta_i, xi_i = np.where(mask)
        if len(eta_i) == 0:
            return slice(None), slice(None)
        return (slice(int(eta_i.min()), int(eta_i.max()) + 1),
                slice(int(xi_i.min()),  int(xi_i.max())  + 1))


def doppio(rename=False):
    """Load Doppio ROMS model from Rutgers THREDDS.

    Returns a Doppio instance. Call .sel(time=...) to get data for a
    specific time with s→z conversion and staggered-grid averaging applied.
    """
    return Doppio()


# =============================================================================
# ECCOFS (ROMS) — Rutgers/UCSC/Fathom/NOAA East Coast Community Ocean
# Forecast System, published to the public "noaa-nos-eccofs-pds" S3 bucket
# (NOAA Open Data Dissemination). See https://registry.opendata.aws/noaa-nos-eccofs/
#
# There is no THREDDS/OPeNDAP endpoint for this dataset. Reading it directly
# over HTTPS via the netCDF-C byte-range reader was tried first, but the
# files are netCDF-3 classic format, where all variables for a given time
# step are interleaved into one on-disk "record" — so a remote read's cost
# is dominated by the number of variables touched, not by how small a
# spatial subset is requested (~60s per variable regardless of subset
# size). Instead, the whole qck file (~12 GB) is downloaded once to a local
# cache (data/eccofs/); every later read — any timestep, any worker, any
# script re-run — is then a plain fast local-disk read. The cache is keyed
# on the S3 object's size, and downloads are staged to a ".part" file and
# atomically renamed on completion, so a crash mid-download never leaves a
# corrupt file behind and a re-run just resumes cleanly from scratch.
#
# The "qck" (quicksave) product is used rather than the full "his"/"avg"
# 50-level output because it is ~1000x smaller: it stores surface fields
# plus 3 fixed depth slices (2, 50, 100 m) instead of the full s-level
# water column, which is enough for the depths this project plots (deeper
# requests like 150/200 m simply resolve to the nearest available slice,
# same as the AMSEAS/CMEMS integrations).
ECCOFS_BUCKET = "noaa-nos-eccofs-pds"


def _eccofs_cache_dir():
    from ioos_model_comparisons import configs as conf

    cache_dir = conf.path_data / "eccofs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _eccofs_s3_client():
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config

    return boto3.client("s3", config=Config(signature_version=UNSIGNED))


def _eccofs_latest_key():
    """Return the S3 key of the most recently published ECCOFS qck file.

    Excludes the older "_fwd" continuation files (no longer produced for
    recent dates) — the base qck file already spans a hindcast + forecast
    window of about a week.
    """
    s3 = _eccofs_s3_client()
    paginator = s3.get_paginator("list_objects_v2")
    candidates = []
    for page in paginator.paginate(Bucket=ECCOFS_BUCKET, Prefix="qck/"):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".nc") and "_fwd" not in obj["Key"]:
                candidates.append(obj)
    if not candidates:
        raise RuntimeError("No ECCOFS qck files found in S3 bucket.")
    latest = max(candidates, key=lambda o: o["LastModified"])
    return latest["Key"]


def ensure_eccofs_cached(key=None):
    """Ensure the ECCOFS qck file for *key* is downloaded to the local cache.

    Returns the local path, downloading first only if no up-to-date copy is
    already cached (checked by comparing file size to S3's ContentLength).
    Also drops any other cached qck files, since only the current "latest"
    one is ever needed.

    Safe to call from multiple places: ECCOFS() calls it, and the main
    comparison script also calls it once up front (before spawning parallel
    workers) so that workers racing to instantiate ECCOFS() on a cold cache
    don't each try to download the same 12 GB file concurrently.
    """
    key = key or _eccofs_latest_key()
    s3 = _eccofs_s3_client()
    remote_size = s3.head_object(Bucket=ECCOFS_BUCKET, Key=key)["ContentLength"]

    cache_dir  = _eccofs_cache_dir()
    local_path = cache_dir / os.path.basename(key)

    if local_path.is_file() and local_path.stat().st_size == remote_size:
        logger.info(f"ECCOFS: using cached file {local_path} ({remote_size / 1024**3:.1f} GB)")
        return local_path

    logger.info(f"ECCOFS: downloading {key} ({remote_size / 1024**3:.1f} GB) to {local_path} ...")
    tmp_path = local_path.with_suffix(local_path.suffix + ".part")
    t0 = _time.time()
    s3.download_file(ECCOFS_BUCKET, key, str(tmp_path))
    os.replace(tmp_path, local_path)  # atomic — avoids partial-file races
    logger.info(f"ECCOFS: download complete in {(_time.time() - t0) / 60:.1f} min")

    for f in cache_dir.glob("eccofs_qck_*.nc"):
        if f != local_path:
            logger.info(f"ECCOFS: removing stale cached file {f}")
            f.unlink(missing_ok=True)

    return local_path


def _eccofs_at_time(raw_ds, time, method="nearest"):
    """Eagerly load one full-domain timestep from the raw ECCOFS qck dataset.

    Returns an in-memory xarray.Dataset with variables temperature, salinity,
    u, v on a discrete depth dimension (2, 50, 100 m, positive-down) and 2-D
    lon/lat coordinates — compatible with the rest of the comparison
    framework (same shape as the Doppio integration).
    """
    sub = raw_ds.sel(time=time, method=method)
    sub = sub[["temp_slice", "salt_slice", "u_eastward_slice", "v_northward_slice"]]
    sub = sub.rename({
        "temp_slice": "temperature",
        "salt_slice": "salinity",
        "u_eastward_slice": "u",
        "v_northward_slice": "v",
    })
    sub.load()  # local-disk read, once per timestep instead of once per region
    return sub


class ECCOFS:
    """ECCOFS ROMS quicksave (qck) product, downloaded once to a local cache.

    Use .sel(time=...) to retrieve data for a specific time. Returns an
    in-memory xarray.Dataset with temperature, salinity, u, v on fixed depth
    levels (2, 50, 100 m) and 2-D lon/lat coordinates.

    Examples
    --------
    >>> ec = ECCOFS()
    >>> ds = ec.sel(time=datetime(2026, 7, 29))
    >>> ds['temperature'].sel(depth=0, method='nearest')
    """

    def __init__(self):
        key = _eccofs_latest_key()
        local_path = ensure_eccofs_cached(key)
        self.source = str(local_path)
        raw = xr.open_dataset(local_path, engine="netcdf4")

        depth = (-raw["z_slice"].values).astype(float)  # ROMS z (neg-down) -> positive-down
        raw = raw.assign_coords(z_slice=depth).rename({
            "ocean_time": "time",
            "eta_rho": "y",
            "xi_rho": "x",
            "lon_rho": "lon",
            "lat_rho": "lat",
            "z_slice": "depth",
        })
        raw = raw.set_coords(["lon", "lat"])
        raw["lon"] = raw["lon"].load()
        raw["lat"] = raw["lat"].load()

        self._ds = raw
        self.attrs = {"model": "ECCOFS"}
        logger.info("ECCOFS loaded from %s. Grid: %s", local_path, raw["lon"].shape)

    def sel(self, time=None, method="nearest", **kwargs):
        """Return dataset at *time* (eagerly loaded, full domain)."""
        if time is None:
            raise ValueError("time is required")
        ds = _eccofs_at_time(self._ds, time, method=method)
        ds.attrs["model"] = "ECCOFS"
        return ds


def eccofs(rename=False):
    """Load the latest ECCOFS qck product from NOAA's public S3 bucket.

    Returns an ECCOFS instance. Call .sel(time=...) to get data for a
    specific time (eagerly loaded, full domain — see ECCOFS docstring).
    """
    return ECCOFS()


# =============================================================================
# ECCOFS full-depth (ROMS "his" product) — used where full water-column
# resolution matters (temperature/salinity/current comparisons, glider
# profile validation), trading away the "qck" product's 3-hourly cadence
# for one full-depth (50 s-level) snapshot per calendar day. Unlike "qck"
# (one file spans ~8 days), "his" is one file per timestep (~4.3 GB each),
# so only the specific calendar-day files a caller actually asks for get
# downloaded/cached — not the whole rolling window. Depths are native ROMS
# s-levels, so this reuses the same s->z interpolation machinery as the
# Doppio integration above.
#
# NOTE: Ocean Heat Content specifically does *not* need this — see
# ECCOFSHeatContent below, which reads a precomputed 'ohc' field straight
# out of the "avg" product instead of re-deriving it from "his".
def _eccofs_his_index():
    """Return [(datetime, s3_key, size_bytes), ...] for the latest published
    ECCOFS cycle's own file set (sequence 0001-0003 = that cycle's 3-day
    analysis window, 0004-0008 = its 5-day forecast), sorted by time.

    Deliberately uses only the single most-recently-published cycle, not
    each date's own separate initialization: this project's other models
    (RTOFS, ESPC, ...) are read from "best" THREDDS aggregations, which for
    a given valid time serve whatever forecast lead the latest available
    run happens to have for it. Matching ECCOFS the same way -- latest
    cycle, nearest-time match within its own analysis+forecast span -- is
    what makes "RTOFS's field for 2026-08-08" and "ECCOFS's field for
    2026-08-08" apples-to-apples: both come from a run initialized on
    2026-08-07, not ECCOFS's own from-scratch analysis run three weeks
    earlier that also happens to cover 2026-08-08.

    Sequence numbering: 0001 = the cycle's own reference date (embedded in
    the filename), 0002 = +1 day, ..., 0008 = +7 days -- confirmed directly
    by an ECCOFS developer. Each file's date is derived from its filename
    rather than opened remotely to confirm (one S3 listing instead of
    dozens of remote reads); _eccofs_his_at_time()/sel() cross-check the
    real ocean_time once a file is actually opened, so a future naming
    convention change would surface as a loud mismatch, not a silently
    wrong date.
    """
    s3 = _eccofs_s3_client()
    paginator = s3.get_paginator("list_objects_v2")
    objs = []
    for page in paginator.paginate(Bucket=ECCOFS_BUCKET, Prefix="his/"):
        objs.extend(page.get("Contents", []))

    pattern = re.compile(r"eccofs_his_(\d{8})_(\d{4})\.nc$")
    by_ref = {}
    for obj in objs:
        m = pattern.search(obj["Key"])
        if m:
            by_ref.setdefault(m.group(1), []).append((m.group(2), obj))
    if not by_ref:
        raise RuntimeError("No ECCOFS his files found in S3 bucket.")
    latest_ref = max(by_ref)

    index = []
    for seq, obj in sorted(by_ref[latest_ref], key=lambda e: int(e[0])):
        t = pd.Timestamp(latest_ref) + pd.Timedelta(days=int(seq) - 1)
        index.append((t, obj["Key"], obj["Size"]))
    return index


def prune_eccofs_his_cache(index=None):
    """Delete cached "his" files that don't belong to the latest cycle.

    *index* is an already-built _eccofs_his_index() result, if the caller
    has one handy (avoids an extra S3 listing); otherwise this builds one
    itself. Shared by ECCOFSFullDepth.__init__ and the harvest script
    (scripts/harvest/grab_eccofs.py) so both prune the same way.
    """
    index = index if index is not None else _eccofs_his_index()
    current_keys = {os.path.basename(k) for _, k, _ in index}
    removed = []
    for f in (_eccofs_cache_dir() / "his").glob("eccofs_his_*.nc"):
        if f.name not in current_keys:
            logger.info(f"ECCOFS his: removing stale cached file {f} (reference date no longer in S3 bucket)")
            f.unlink(missing_ok=True)
            removed.append(f)
    return removed


def ensure_eccofs_his_cached(key, size=None):
    """Ensure a single ECCOFS "his" file is downloaded to the local cache.

    Same atomic-download / size-check pattern as ensure_eccofs_cached, just
    per-timestep-file instead of the one big "qck" file.
    """
    s3 = _eccofs_s3_client()
    if size is None:
        size = s3.head_object(Bucket=ECCOFS_BUCKET, Key=key)["ContentLength"]

    cache_dir  = _eccofs_cache_dir() / "his"
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_path = cache_dir / os.path.basename(key)

    if local_path.is_file() and local_path.stat().st_size == size:
        logger.info(f"ECCOFS his: using cached file {local_path} ({size / 1024**3:.1f} GB)")
        return local_path

    logger.info(f"ECCOFS his: downloading {key} ({size / 1024**3:.1f} GB) to {local_path} ...")
    tmp_path = local_path.with_suffix(local_path.suffix + ".part")
    t0 = _time.time()
    s3.download_file(ECCOFS_BUCKET, key, str(tmp_path))
    os.replace(tmp_path, local_path)
    logger.info(f"ECCOFS his: download complete in {(_time.time() - t0) / 60:.1f} min")
    return local_path


def _eccofs_his_at_time(raw_ds, z_rho, lon2d, lat2d, angle):
    """Interpolate one ECCOFS "his" snapshot from s-levels to DOPPIO_DEPTHS.

    Same staggered-grid averaging + s->z interpolation as _doppio_at_time,
    plus a grid-to-earth rotation that Doppio's grid doesn't need: ECCOFS's
    raw 'u'/'v' are along the curvilinear grid's local xi/eta axes, not
    true east/north, until rotated by the per-cell 'angle' variable -- non-
    trivial across this domain (tens of degrees, not a small correction).

    Uses calc.rotate_vector(), which expects degrees and rotates by -theta
    (its formula is the transpose of the standard CCW rotation matrix), so
    'angle' (radians, CCW from the XI-axis to true east) must be negated
    and converted to degrees before calling it. Verified against the Gulf
    Stream east of Cape Hatteras (u,v at the surface there should point
    ~30-70 deg compass bearing): rotate_vector(u, v, -degrees(angle)) gives
    ~47 deg at 1.27 m/s; +degrees(angle) gives ~127 deg (wrong quadrant),
    and passing angle in radians un-converted gives ~87 deg (barely
    different from the unrotated ~87 deg raw value -- confirms that
    skipping the radians->degrees conversion silently produces almost no
    rotation at all, not an obviously-wrong result).
    """
    temp = raw_ds['temp'].isel(ocean_time=0).values
    salt = raw_ds['salt'].isel(ocean_time=0).values
    ns, neta, nxi = temp.shape

    u_s = raw_ds['u'].isel(ocean_time=0).values
    u_r = np.empty((ns, neta, nxi))
    u_r[:, :, 0]    = u_s[:, :, 0]
    u_r[:, :, 1:-1] = 0.5 * (u_s[:, :, :-1] + u_s[:, :, 1:])
    u_r[:, :, -1]   = u_s[:, :, -1]

    v_s = raw_ds['v'].isel(ocean_time=0).values
    v_r = np.empty((ns, neta, nxi))
    v_r[:, 0, :]    = v_s[:, 0, :]
    v_r[:, 1:-1, :] = 0.5 * (v_s[:, :-1, :] + v_s[:, 1:, :])
    v_r[:, -1, :]   = v_s[:, -1, :]

    # Rotate grid-relative (xi, eta) velocity to Earth-relative (east, north).
    # See docstring above for why the angle is negated and degree-converted.
    angle_deg = -np.degrees(angle)
    u_east, v_north = rotate_vector(u_r, v_r, angle_deg)

    temp_z = _roms_interp_to_z(temp, z_rho, DOPPIO_DEPTHS)
    salt_z = _roms_interp_to_z(salt, z_rho, DOPPIO_DEPTHS)
    u_z    = _roms_interp_to_z(u_east,  z_rho, DOPPIO_DEPTHS)
    v_z    = _roms_interp_to_z(v_north, z_rho, DOPPIO_DEPTHS)

    ds_out = xr.Dataset(
        {
            'temperature': (['depth', 'y', 'x'], temp_z),
            'salinity':    (['depth', 'y', 'x'], salt_z),
            'u':           (['depth', 'y', 'x'], u_z),
            'v':           (['depth', 'y', 'x'], v_z),
        },
        coords={
            'depth': (['depth'], DOPPIO_DEPTHS, {'units': 'm', 'positive': 'down'}),
            'lon':   (['y', 'x'], lon2d, {'units': 'degrees_east'}),
            'lat':   (['y', 'x'], lat2d, {'units': 'degrees_north'}),
            'time':  raw_ds['ocean_time'].isel(ocean_time=0).values,
        },
    )
    ds_out.attrs['model'] = 'ECCOFS'
    return ds_out


class ECCOFSFullDepth:
    """Full-depth (50 s-level) ECCOFS from the "his" (history) product.

    Unlike ECCOFS (the "qck" product, used for temperature/salinity/
    currents comparisons), this resolves the full water column — needed
    for full-depth T/S comparisons and glider profile validation — at the
    cost of only one snapshot per calendar day instead of qck's 3-hourly
    cadence. For Ocean Heat Content specifically, prefer ECCOFSHeatContent
    below instead of integrating this yourself.

    Always sourced from the single most-recently-published ECCOFS cycle
    (see _eccofs_his_index()) — .sel(time=D) returns whichever of that
    cycle's own analysis (days 0-2) or forecast (days 3-7) fields is
    nearest D, not D's own from-scratch initialization from a different
    cycle. That matters for comparing against this project's other models:
    RTOFS/ESPC/etc. are read from "best" THREDDS aggregations, which serve
    whatever forecast lead the latest run has for a given valid time, so
    matching that same "latest cycle" behavior here is what makes e.g.
    RTOFS's and ECCOFS's fields for the same date genuinely apples-to-
    apples (both from a run initialized the same day), rather than
    comparing RTOFS's forecast against ECCOFS's own separately-timed
    analysis for that date.

    Only the specific calendar-day "his" files actually requested via
    .sel(time=...) are downloaded, so the first call for a new date pays a
    ~4.3 GB download; later calls (any run, any process) for a date already
    cached are instant. Once a newer cycle is published, this instance's
    __init__ prunes any cached files from the now-superseded older cycle.

    Examples
    --------
    >>> ec = ECCOFSFullDepth()
    >>> ds = ec.sel(time=datetime(2026, 7, 29))
    >>> ds['temperature'].sel(depth=0, method='nearest')
    """

    def __init__(self):
        self._index = _eccofs_his_index()
        _, first_key, _ = self._index[0]

        # Static grid metadata is identical across every his snapshot (same
        # model grid every day) — read it once, directly over HTTPS
        # byte-range, rather than downloading a whole 4.3 GB file just for
        # a few small non-record variables.
        url = f"https://{ECCOFS_BUCKET}.s3.amazonaws.com/{first_key}#mode=bytes"
        with xr.open_dataset(url, engine="netcdf4") as _ds:
            self._z_rho = _roms_s_to_z(
                _ds['h'].values,
                float(_ds['hc']),
                _ds['Cs_r'].values,
                _ds['s_rho'].values,
                int(_ds['Vtransform']),
            )
            self._lon_rho = _ds['lon_rho'].values
            self._lat_rho = _ds['lat_rho'].values
            self._angle   = _ds['angle'].values

        self._cache = {}  # s3 key -> already-interpolated in-memory Dataset
        self.attrs = {"model": "ECCOFS"}

        # Only the latest cycle's files are ever wanted again — drop any
        # cached files left over from a now-superseded older cycle.
        prune_eccofs_his_cache(self._index)

        logger.info("ECCOFS his index built: %d snapshot(s), %s to %s",
                    len(self._index), self._index[0][0], self._index[-1][0])

    def sel(self, time=None, method="nearest", **kwargs):
        """Return the latest cycle's field nearest *time*, on fixed z-depths.

        Logs a warning when *time* falls more than 12 hours outside the
        latest cycle's own 8-day (3-day analysis + 5-day forecast) span —
        that means the request is asking for a date the current cycle
        doesn't actually cover, so the nearest edge of that span is being
        substituted rather than a genuine match for the requested date.
        """
        if time is None:
            raise ValueError("time is required")
        target = pd.Timestamp(time)
        ts, key, size = min(self._index, key=lambda item: abs((item[0] - target).total_seconds()))
        if abs((ts - target).total_seconds()) > 12 * 3600:
            logger.warning(
                "ECCOFS his: %s is outside the latest cycle's coverage — using nearest available, %s (%s)",
                target, ts, key,
            )

        if key not in self._cache:
            local_path = ensure_eccofs_his_cached(key, size)
            raw = xr.open_dataset(local_path, engine="netcdf4")
            actual_ts = pd.Timestamp(raw['ocean_time'].values[0])
            if actual_ts != ts:
                # The index trusts the filename's reference date rather than
                # opening every file remotely (see _eccofs_his_index()) — if
                # that assumption ever breaks, flag it loudly rather than
                # silently mislabeling this snapshot's date.
                logger.error(
                    "ECCOFS his: %s's actual ocean_time (%s) doesn't match its "
                    "reference-date-derived timestamp (%s) — naming convention "
                    "may have changed.", key, actual_ts, ts,
                )
            self._cache[key] = _eccofs_his_at_time(raw, self._z_rho, self._lon_rho, self._lat_rho, self._angle)
            raw.close()

        ds = self._cache[key]
        ds.attrs["model"] = "ECCOFS"
        return ds

    def get_point(self, lon, lat, time, method="nearest"):
        """Return the full-depth profile at the curvilinear grid point nearest
        (lon, lat), for the his snapshot nearest *time*.

        Nearest-neighbor is brute-force (no KD-tree) since this is only ever
        called a handful of times per snapshot (e.g. once per Argo profile),
        not in a tight loop.
        """
        ds = self.sel(time=time, method=method)
        dist2 = (self._lon_rho - lon) ** 2 + (self._lat_rho - lat) ** 2
        iy, ix = np.unravel_index(np.argmin(dist2), dist2.shape)
        point = ds.isel(y=int(iy), x=int(ix))
        point.attrs["model"] = "ECCOFS"
        return point


# =============================================================================
# ECCOFS Ocean Heat Content — read directly from the "avg" (daily average)
# product's precomputed 'ohc' field, rather than downloading the "his"
# product and integrating temperature/density ourselves (as
# ECCOFSFullDepth's docstring used to recommend).
#
# Confirmed directly by an ECCOFS developer (John Wilkin, Rutgers): 'avg'
# carries a native 'ohc' variable — units kJ/cm^2, description "Ocean Heat
# Content for T > 26C" — the same Leipper Hurricane Heat Potential
# definition and units as calc.ocean_heat_content(), computed by ROMS on
# its full 50 s-level resolution rather than first interpolated to fixed
# z-levels the way ECCOFSFullDepth's temperature/salinity are. So this is
# both more accurate and drastically cheaper: 'avg' files are netCDF4/HDF5
# (unlike 'qck', which is netCDF-3 classic and forces a full-file
# download — see the ECCOFS_BUCKET comment above), so h5py+s3fs can read
# just the small 'ohc'/'lon_rho'/'lat_rho'/'mask_rho'/'ocean_time'
# variables over HTTPS byte-range requests directly — a few MB and a few
# seconds, instead of downloading the whole ~7 GB file. No local disk
# cache is used (or needed) here; each read is only ever this cheap.
def _eccofs_s3fs():
    import s3fs

    return s3fs.S3FileSystem(anon=True, default_block_size=8 * 1024 * 1024,
                              default_cache_type='readahead')


def _eccofs_avg_index():
    """Same latest-cycle-only pattern as _eccofs_his_index(), for 'avg/'.

    See _eccofs_his_index()'s docstring for why only the latest cycle is
    used (apples-to-apples with RTOFS/ESPC/etc.'s own "latest run" THREDDS
    behavior) and why each file's date comes from its filename.
    """
    s3 = _eccofs_s3_client()
    paginator = s3.get_paginator("list_objects_v2")
    objs = []
    for page in paginator.paginate(Bucket=ECCOFS_BUCKET, Prefix="avg/"):
        objs.extend(page.get("Contents", []))

    pattern = re.compile(r"eccofs_avg_(\d{8})_(\d{4})\.nc$")
    by_ref = {}
    for obj in objs:
        m = pattern.search(obj["Key"])
        if m:
            by_ref.setdefault(m.group(1), []).append((m.group(2), obj))
    if not by_ref:
        raise RuntimeError("No ECCOFS avg files found in S3 bucket.")
    latest_ref = max(by_ref)

    index = []
    for seq, obj in sorted(by_ref[latest_ref], key=lambda e: int(e[0])):
        t = pd.Timestamp(latest_ref) + pd.Timedelta(days=int(seq) - 1)
        index.append((t, obj["Key"]))
    return index


def _eccofs_avg_ohc_at(key):
    """Read just the 'ohc' field (+ its coordinates) from one ECCOFS avg
    file, over HTTPS byte-range requests — no local download.
    """
    import h5py

    fs = _eccofs_s3fs()
    with fs.open(f"{ECCOFS_BUCKET}/{key}", "rb") as f:
        h = h5py.File(f, "r")
        ohc  = h["ohc"][0]    # drop the length-1 leading time dim
        lon  = h["lon_rho"][:]
        lat  = h["lat_rho"][:]
        mask = h["mask_rho"][:]

        t_raw = float(h["ocean_time"][0])
        t_units = h["ocean_time"].attrs["units"]
        if isinstance(t_units, bytes):
            t_units = t_units.decode()
        ref_str = t_units.split("since", 1)[1].strip()
        time = pd.Timestamp(ref_str) + pd.Timedelta(seconds=t_raw)

    ohc = np.where(mask > 0, ohc, np.nan)

    ds = xr.Dataset(
        {"ohc": (["y", "x"], ohc)},
        coords={
            "lon":  (["y", "x"], lon, {"units": "degrees_east"}),
            "lat":  (["y", "x"], lat, {"units": "degrees_north"}),
            "time": time,
        },
    )
    ds.attrs["model"] = "ECCOFS"
    return ds


class ECCOFSHeatContent:
    """ECCOFS Ocean Heat Content, read straight from the "avg" product's
    precomputed 'ohc' field — see the module comment above for why this is
    preferred over ECCOFSFullDepth + calc.ocean_heat_content() for OHC.

    .sel(time=...) returns an in-memory xarray.Dataset with just 'ohc' on
    the curvilinear (2-D lon/lat, y/x) grid — no temperature/salinity/
    density, since none of that is needed once 'ohc' is already computed.

    Examples
    --------
    >>> ec = ECCOFSHeatContent()
    >>> ds = ec.sel(time=datetime(2026, 7, 29))
    >>> ds['ohc']
    """

    def __init__(self):
        self._index = _eccofs_avg_index()
        self._cache = {}
        self.attrs = {"model": "ECCOFS"}

    def sel(self, time=None, method="nearest", **kwargs):
        """Return the latest cycle's 'ohc' field nearest *time*.

        Logs a warning when *time* falls more than 12 hours outside the
        latest cycle's own coverage — see ECCOFSFullDepth.sel()'s docstring
        for why (same reasoning, same threshold).
        """
        if time is None:
            raise ValueError("time is required")
        target = pd.Timestamp(time)
        ts, key = min(self._index, key=lambda item: abs((item[0] - target).total_seconds()))
        if abs((ts - target).total_seconds()) > 12 * 3600:
            logger.warning(
                "ECCOFS avg: %s is outside the latest cycle's coverage — using nearest available, %s (%s)",
                target, ts, key,
            )

        if key not in self._cache:
            self._cache[key] = _eccofs_avg_ohc_at(key)

        ds = self._cache[key]
        ds.attrs["model"] = "ECCOFS"
        return ds


if __name__ == '__main__':
    ds = rtofs()