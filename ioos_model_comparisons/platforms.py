import datetime as dt
import inspect
import io
import multiprocessing
from collections import namedtuple
from pprint import pprint
# urllib.error.HTTPError
from urllib.error import HTTPError as uHTTPError
from urllib.error import URLError
import httpx
import numpy as np
import pandas as pd
import requests
from erddapy import ERDDAP
from joblib import Parallel, delayed
from numpy import isin
from requests.exceptions import HTTPError as rHTTPError
import re
import xarray as xr
from functools import wraps
import random
import time


import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

Argo = namedtuple('Argo', ['name', 'lon', 'lat'])
Glider = namedtuple('Glider', ['name', 'lon', 'lat'])
time_formatter = '%Y-%m-%dT%H:%M:%SZ'

rename_gliders = {}
# rename_gliders["time (UTC)"] = "time"
rename_gliders["longitude"] = "lon"
rename_gliders["latitude"] = "lat"

rename_argo = {}
rename_argo["platform_number"] = "argo"
rename_argo["time (UTC)"] = "time"
rename_argo["longitude (degrees_east)"] = "lon"
rename_argo["latitude (degrees_north)"] = "lat"

ARGO_GOOD_QC_FLAGS = frozenset({"1", "2", "5", "8"})
ARGO_LOCATION_QC_VARIABLES = ("time_qc", "position_qc")
ARGO_PROFILE_QC_VARIABLES = ("profile_pres_qc", "profile_temp_qc", "profile_psal_qc")
ARGO_DATA_QC_VARIABLES = ("pres_qc", "temp_qc", "psal_qc")
ARGO_DEFAULT_QC_VARIABLES = (
    ARGO_LOCATION_QC_VARIABLES
    + ARGO_PROFILE_QC_VARIABLES
    + ARGO_DATA_QC_VARIABLES
)


def _coerce_argo_qc_variables(include_qc):
    if include_qc is True:
        return list(ARGO_DEFAULT_QC_VARIABLES)
    if not include_qc:
        return []
    if isinstance(include_qc, str):
        return [include_qc]
    return list(include_qc)


def _normalize_argo_qc_flag(value):
    if pd.isna(value):
        return None
    value = str(value).strip()
    return value or None


def filter_argo_by_qc(df, qc_columns=None, allowed_flags=ARGO_GOOD_QC_FLAGS, keep_missing=False):
    """Filter an Argo dataframe to rows whose QC flags are acceptable.

    Args:
        df: Argo dataframe returned by ``get_argo_floats_by_time``.
        qc_columns: Iterable of QC columns to evaluate. Defaults to the
            standard location, profile, and measurement QC fields when ``None``.
        allowed_flags: QC flags that should be retained.
        keep_missing: When ``True``, retain rows whose QC field is empty/NaN.

    Returns:
        Filtered dataframe with the original index preserved.
    """
    if df.empty:
        return df

    qc_columns = list(ARGO_DEFAULT_QC_VARIABLES if qc_columns is None else qc_columns)
    qc_columns = [col for col in qc_columns if col in df.columns]
    if not qc_columns:
        return df

    allowed_flags = {str(flag).strip() for flag in allowed_flags}
    mask = pd.Series(True, index=df.index)

    for column in qc_columns:
        qc_values = df[column].map(_normalize_argo_qc_flag)
        column_mask = qc_values.isin(allowed_flags)
        if keep_missing:
            column_mask |= qc_values.isna()
        mask &= column_mask.fillna(False)

    return df.loc[mask]

def retry_on_exception(max_retries=3, delay=2, backoff=2, exceptions=(Exception,), default_factory=None):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            retries = 0
            wait = delay
            while retries < max_retries:
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    retries += 1
                    print(f"Retry {retries}/{max_retries} for {func.__name__} due to error: {e}")
                    time.sleep(wait)
                    wait *= backoff
            print(f"Giving up after {max_retries} retries for {func.__name__}")
            if default_factory is not None:
                return default_factory()
            return (args[0], pd.DataFrame())  # Return empty DataFrame if all retries fail
        return wrapper
    return decorator

# ERDDAP's erddapy client makes requests via httpx; network/timeout failures
# surface as httpx.HTTPError, not requests.exceptions.HTTPError.
ERDDAP_ERRORS = (rHTTPError, httpx.HTTPError)

@retry_on_exception(max_retries=3, delay=2, backoff=2, exceptions=ERDDAP_ERRORS, default_factory=pd.DataFrame)
def get_argo_floats_by_time(bbox=(-110, -45, 0, 46),
                            time_start=None, time_end=dt.date.today(),
                            wmo_id=None, variables=None, include_qc=False):
    """_summary_

    Args:
        bbox (_type_, optional): _description_. Defaults to None.
        time_start (_type_, optional): Start time. Defaults to None.
        time_end (_type_, optional): End time. Defaults to dt.date.today().
        floats (_type_, optional): _description_. Defaults to None.
        add_vars (_type_, optional): _description_. Defaults to None.

    Returns:
        _type_: _description_
    """
    # Accept both tuples and lists, but turn tuple into a list if passed a tuple
    if isinstance(variables, tuple):
        variables = list(variables)
        
    time_start = time_start or (time_end - dt.timedelta(days=1))
    
    requested_variables = ['platform_number', 'time', 'longitude', 'latitude']

    # Convert dates to strings
    # time_start = time_start.strftime('%Y-%m-%dT%H:%M:%SZ')
    # time_end = time_end.strftime('%Y-%m-%dT%H:%M:%SZ')
    
    constraints = {
        'time>=': str(time_start),
        'time<=': str(time_end),
    }

    if bbox:
        constraints['longitude>='] = bbox[0]
        constraints['longitude<='] = bbox[1]
        constraints['latitude>='] = bbox[2]
        constraints['latitude<='] = bbox[3]

    if wmo_id:
        if isinstance(wmo_id, int) or isinstance(wmo_id, float):
            wmo_id = str(wmo_id)
            
        constraints['platform_number='] = wmo_id

    if variables:
        requested_variables.extend(variables)

    requested_variables.extend(_coerce_argo_qc_variables(include_qc))
    requested_variables = list(dict.fromkeys(requested_variables))
        
    e = ERDDAP(
        server='IFREMER',
        protocol='tabledap',
        response='csv'
    )

    e.dataset_id = 'ArgoFloats'
    e.constraints = constraints
    e.variables = requested_variables

    df = e.to_pandas(
        index_col="time (UTC)",
        parse_dates=True,
    ).dropna().tz_localize(None)
    df = df.reset_index().rename(rename_argo, axis=1)
    df = df.set_index(["argo", "time"]).sort_index()
    return df


def get_active_gliders(bbox=None, t0=None, t1=dt.date.today(), variables=None, 
                       timeout=5, parallel=False):
    # variables = variables or ['time', 'latitude', 'longitude', ]
    variables = variables or [
        "time",
        "longitude",
        "latitude",
        "profile_id", "depth"
        ]
    bbox = bbox or [-100, -40, 18, 60]
    t0 = t0 or (t1 - dt.timedelta(days=1))

    # Convert dates to strings
    t0 = t0.strftime('%Y-%m-%dT%H:%M:%SZ')
    t1 = t1.strftime('%Y-%m-%dT%H:%M:%SZ')

    # Initialize GliderDAC Object
    e = ERDDAP(server='NGDAC')

    # Set timeout (seconds)
    e.requests_kwargs['timeout'] = timeout

    # Grab every dataset available
    # Search constraints
    kw = dict()
    kw['min_time'] = t0
    kw['max_time'] = t1

    if bbox:
        kw['min_lon'] = bbox[0]
        kw['max_lon'] = bbox[1]
        kw['min_lat'] = bbox[2]
        kw['max_lat'] = bbox[3]

    search_url = e.get_search_url(search_for=None, response='csv', **kw)

    # Fetch the search with a timeout: pd.read_csv(url) has none, and a
    # search NGDAC never answered hung the hourly RTOFS binary cron for
    # good (three stuck runs on 2026-12-18). ERDDAP answers 404 when
    # nothing matches.
    try:
        resp = httpx.get(search_url, timeout=timeout, follow_redirects=True)
        if resp.status_code == 404:
            return pd.DataFrame()
        resp.raise_for_status()
        search = pd.read_csv(io.StringIO(resp.text))
    except (httpx.HTTPError, uHTTPError, URLError) as error:
        print(f"{inspect.currentframe().f_code.co_name} - Error: {error}")
        return pd.DataFrame()

    # Extract the IDs
    gliders = search['Dataset ID'].values

    # Remove any glider datasets that have 'delayed' in the title
    gliders = gliders[~np.array(["delayed" in g for g in gliders])]

    # Remove any gliders with 'unit' in the title
    # gliders = gliders[~np.array(["unit" in g for g in gliders])]

    # Only keep this glider ru29-20250715T1838
    # gliders = gliders[isin(gliders, ['ru29-20250715T1838'])]

    msg = f"Found {len(gliders)} Glider Datasets: "
    pprint(msg + ', '.join(gliders.tolist()))

    # Setting constraints
    constraints = {
            'time>=': t0,
            'time<=': t1,
            # 'longitude>=': bbox[0],
            # 'longitude<=': bbox[1],
            # 'latitude>=': bbox[2],
            # 'latitude<=': bbox[3],
            }
    
    @retry_on_exception(max_retries=3, delay=1, backoff=2, exceptions=(Exception,))
    def request_multi(dataset_id, protocol="tabledap"): # variables=None):
        # variables = variables or ['depth', 'latitude', 'longitude']
        e.constraints = constraints
        e.protocol = protocol
        # e.variables = ['time', 'latitude', 'longitude']
        e.variables = variables
        e.dataset_id = dataset_id
        
        # Drop units in the first line and Nans
        try:
            df = e.to_pandas(
                response="csv", 
                index_col="time",
                parse_dates=True,
                skiprows=(1,)
                ).dropna().tz_localize(None)
            # # Save df to csv
            # df.to_csv(f'/Users/mikesmith/Documents/gliders_{dataset_id}.csv')
        except rHTTPError:
            df = pd.DataFrame()
        return (dataset_id, df)

    # If we want to take advantage of parallel processing,
    # parellel = True as an optional argument input.
    if parallel:
        if isinstance(parallel, bool):
            num_cores = multiprocessing.cpu_count()
        else:
            num_cores = parallel
        
        downloads = Parallel(n_jobs=num_cores)(
            delayed(request_multi)(dataset_id) for dataset_id in gliders
        )
        dfs = {glider: df for (glider, df) in downloads}
    else:
        dfs = {glider: df for (glider, df) in [request_multi(id) for id in gliders]}

    try:
        df = pd.concat(dfs)
        df.index.names = ["glider", "time"]
        df = df.sort_index().rename(rename_gliders, axis=1)
    except ValueError:
        df = pd.DataFrame()
    return df

def rename_glider_vars(df):
    dict_var = {}
    
    # Display the results
    for k in df.keys():
        # Regular expression to find text before and within parentheses
        match = re.search(r'([^\s]+) \((.*?)\)', k)

        # Extract the texts, if a match is found
        if match:
            dict_var[k] = match.group(1)
            units = match.group(2)
            print(f"Variable: {dict_var[k]}, Units: {units}") 
            if dict_var[k] == 'pressure':
                if units == 'bar':
                    print('Pressure reported in bar. Converting to decibar')
                    # Convert from bars to decibar
                    df[k] = df[k]*10
        else:
            print("No matching pattern found")

    df.index.name = 'time'
    df = df.rename(columns=dict_var)

    return df
     
@retry_on_exception(max_retries=3, delay=2, backoff=2, exceptions=ERDDAP_ERRORS, default_factory=pd.DataFrame)
def get_glider_by_id(dataset_id=None, bbox=None, start=None, end=None, vars=None):
    """_summary_

    Args:
        dataset_id (_type_, optional): _description_. Defaults to None.
        bbox (_type_, optional): _description_. Defaults to None.
        start (_type_, optional): _description_. Defaults to None.
        end (_type_, optional): _description_. Defaults to None.
        vars (_type_, optional): _description_. Defaults to None.

    Raises:
        TypeError: _description_

    Returns:
        _type_: _description_
    """
    if dataset_id is None:
        raise TypeError('glider_id must be a string containing a dataset id from https://gliders.ioos.us/')
    

    variables = [
        "time",
        "longitude",
        "latitude",
        "pressure",
        "depth",
        "temperature",
        "salinity",
        "density",
        "profile_id"
        ]
      
    e = ERDDAP(
        server='NGDAC',
        protocol="tabledap")

    constraints = {}

    if bbox:
        constraints['longitude>='] =  bbox[0]
        constraints['longitude<='] = bbox[1]
        constraints['latitude>='] = bbox[2]
        constraints['latitude<='] = bbox[3]

    if start:
        # Convert dates to strings
        start = start.strftime('%Y-%m-%dT%H:%M:%SZ')
        end = end.strftime('%Y-%m-%dT%H:%M:%SZ')
        constraints["time>="] =  start
        constraints["time<="] =  end
        
    
    if constraints: 
        e.constraints = constraints
    
    if vars:
        variables = variables + vars
        
    # print('Reading ' + id)
    e.dataset_id = dataset_id
    e.variables = variables
    
    df = e.to_pandas(
        index_col='time (UTC)',
        parse_dates=True,
        skiprows=(1,)  # units information can be dropped.
    ).dropna().tz_localize(None)
    df = rename_glider_vars(df)
    return df


def active_drifters(bbox=None, time_start=None, time_end=None):
    bbox = bbox or [-100, -40, 18, 60]
    time_end = time_end or dt.date.today()
    time_start = time_start or (time_end - dt.timedelta(days=1))
    t0 = time_start.strftime('%Y-%m-%dT%H:%M:%SZ')
    t1 = time_end.strftime('%Y-%m-%dT%H:%M:%SZ')

    e = ERDDAP(server='OSMC', protocol="tabledap")
    e.dataset_id = "gdp_interpolated_drifter"

    # Setting constraints
    e.constraints = {
        "time>=": t0,
        "time<=": t1,
        'longitude>=': bbox[0],
        'longitude<=': bbox[1],
        'latitude>=': bbox[2],
        'latitude<=': bbox[3],
    }

    # e.variables = [
    #     "WMO",
    #     "latitude",
    #     "longitude",
    #     "time",
    # ]

    try:
        df = e.to_pandas()
    except ValueError:
        return pd.DataFrame()

    return df


@retry_on_exception(max_retries=3, delay=2, backoff=2, exceptions=ERDDAP_ERRORS, default_factory=pd.DataFrame)
def get_ndbc(bbox=None, time_start=None, time_end=None, buoy=None):
    bbox = bbox or [-100, -45, 5, 46]
    time_end = time_end or dt.date.today()
    time_start = time_start or (time_end - dt.timedelta(days=1))
    buoy = buoy or False
    time_formatter = '%Y-%m-%dT%H:%M:%SZ'

    e = ERDDAP(
        server='CSWC',
        protocol='tabledap',
        response='csv'
    )

    e.dataset_id = 'cwwcNDBCMet'
    e.constraints = {
        'time>=': time_start.strftime(time_formatter),
        'time<=': time_end.strftime(time_formatter),
    }

    if bbox:
        e.constraints['longitude>='] = bbox[0]
        e.constraints['longitude<='] = bbox[1]
        e.constraints['latitude>='] = bbox[2]
        e.constraints['latitude<='] = bbox[3]

    e.variables = [
        "station",
        "latitude",
        "longitude",
        "time"
    ]

    if buoy:
        e.constraints['station='] = buoy

    df = e.to_pandas(
        parse_dates=['time (UTC)'],
        skiprows=(1,)  # units information can be dropped.
    ).dropna()

    return df


def get_ohc(bbox=None, time=None):
    bbox = bbox or [-100, -45, 5, 46]

    lons = bbox[:2]
    lats = bbox[2:]

    time = time or dt.date.today()

    # Accept datetime/Timestamp or date.
    if hasattr(time, 'date'):
        date = time.date()
    else:
        date = time

    lat_min, lat_max = min(lats), max(lats)
    lon_min, lon_max = min(lons), max(lons)

    # CoastWatch publishes this OHC product as separate per-basin datasets,
    # on two servers (ERDDAP griddap and a THREDDS/OpenDAP aggregation) —
    # each has gone down independently at different times, so this tries one
    # and falls back to the other rather than depending on either alone.
    # Each basin has a "Daily"-composite dataset (Apr 2020-Jan 2024) and a
    # "14Day"-composite one (Jan 2024-present). "NA" (northwest Atlantic) is
    # native -180/180; "NP" (north Pacific) is native 0-360, so its query
    # longitudes and the returned coordinate need converting.
    if -100 <= lon_min and lon_max <= 0:
        basin = "NA"
    else:
        # Re-check in 0-360 terms in case the bbox was given in -180/180
        # (e.g. Hawaii's [-167, -138]) but actually falls in the Pacific.
        lon_min_360 = lon_min % 360
        lon_max_360 = lon_max % 360
        if 100 <= lon_min_360 and lon_max_360 <= 280:
            basin = "NP"
        else:
            print(f"No NESDIS OHC dataset covers lon [{lon_min}, {lon_max}] — defaulting to Atlantic.")
            basin = "NA"

    is_14day = date >= dt.date(2024, 1, 15)

    if basin == "NP":
        lon_min_360, lon_max_360 = lon_min % 360, lon_max % 360
    else:
        lon_min_360, lon_max_360 = lon_min, lon_max

    def _from_erddap():
        # Dataset IDs use lowercase basin suffixes here, unlike THREDDS's
        # (see _from_thredds). Build the griddap URL directly rather than
        # going through erddapy's griddap_initialize(), which hits the .dds
        # metadata endpoint — that returns 403 on CoastWatch even though the
        # data itself is public.
        dataset_id = f"{'noaacwOHC14' if is_14day else 'noaacwOHC'}{basin.lower()}"
        time_str = f"{date}T12:00:00Z"
        url = (
            f"https://coastwatch.noaa.gov/erddap/griddap/{dataset_id}.nc"
            f"?ohc[({time_str})]"
            f"[({lat_min}):1:({lat_max})]"
            f"[({lon_min_360}):1:({lon_max_360})]"
        )
        # CoastWatch's ERDDAP blocks requests without a browser-like
        # User-Agent (403, even though the data is public).
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, timeout=60, headers=headers)
        response.raise_for_status()
        # .load() so the sortby() below (needed for the NP basin) doesn't
        # operate on a still-lazy scipy-backed array, which errors on the
        # fancy indexing sortby requires.
        return xr.open_dataset(io.BytesIO(response.content)).load()

    def _from_thredds():
        dataset_id = f"OHC{basin}{'14DayAgg' if is_14day else 'DailyAgg'}"
        url = f"https://coastwatch.noaa.gov/thredds/dodsC/{dataset_id}"

        # Use noon as the target time; nearest available step is used since
        # this is a daily/14-day composite, not necessarily an exact match.
        target_time = pd.Timestamp(date) + pd.Timedelta(hours=12)

        ds = xr.open_dataset(url)[['ohc']]
        ds = ds.sel(time=target_time, method='nearest', tolerance=pd.Timedelta(days=1))

        # Bounding-box subset by index position rather than .sel(slice(...)),
        # since we don't know this dataset's lat/lon storage order upfront.
        lat_idx = np.where((ds.latitude.values >= lat_min) & (ds.latitude.values <= lat_max))[0]
        lon_idx = np.where((ds.longitude.values >= lon_min_360) & (ds.longitude.values <= lon_max_360))[0]
        if len(lat_idx) == 0 or len(lon_idx) == 0:
            raise ValueError("No data available for this bounding box.")
        ds = ds.isel(
            latitude=slice(lat_idx.min(), lat_idx.max() + 1),
            longitude=slice(lon_idx.min(), lon_idx.max() + 1),
        )
        return ds.load()

    try:
        ds = _from_erddap()
    except Exception as erddap_exc:
        try:
            ds = _from_thredds()
        except Exception as thredds_exc:
            print(
                f"No data available for this time period "
                f"(ERDDAP: {erddap_exc}; THREDDS: {thredds_exc})"
            )
            return

    if basin == "NP":
        # Convert the returned coordinate back to -180/180 to match the rest
        # of the codebase's convention.
        ds = ds.assign_coords(longitude=((ds.longitude + 180) % 360) - 180)
        ds = ds.sortby("longitude")

    return ds

def get_goes(satellite='goes16'):
    """
    Load GOES SST data.

    Args:
        satellite (str): 'goes16' for hourly GOES-16 (default) or 'goes19' for daily-average GOES-19.

    Returns:
        xarray.Dataset or None
    """
    try:
        if satellite == 'goes19':
            url = 'https://basin.ceoe.udel.edu/thredds/dodsC/noaagoes19cleansst2.nc'
            sstdata = xr.open_dataset(url)
            sstdata = sstdata.rename({'latitude': 'lat', 'longitude': 'lon'})
        else:
            url = 'http://basin.ceoe.udel.edu/thredds/dodsC/GOESNOAASST.nc'
            sstdata = xr.open_dataset(url)
            sstdata = sstdata.rename({'latitude': 'lat', 'longitude': 'lon'})
        sst_sorted = sstdata.isel(time=~sstdata['time'].to_series().duplicated()).sortby('time')
        logger.info(f'SST data loaded successfully ({satellite}).')
    except Exception as e:
        logger.error(f"Failed to load SST data ({satellite}): {e}")
        sst_sorted = None
    return sst_sorted


def get_bathymetry(bbox=None):
    """
    Function to select bathymetry within a bounding box.
    This function pulls GEBCO 2014 bathy data from hfr.marine.rutgers.edu 

    Args:
        bbox (list, optional): Cartopy bounding box. Defaults to None.

    Returns:
        xarray.Dataset: xarray Dataset containing bathymetry data
    """

    # Set the bounding box
    bbox = bbox or [-100, -45, 5, 46]
    # lons = bbox[:2]
    # lats = bbox[2:]
    
    ds = xr.open_dataset('https://tds.marine.rutgers.edu/thredds/dodsC/other/bathymetry/GEBCO_2023/GEBCO_2023_sub_ice_topo.nc')

    ds = ds.sel(
        lon=slice(bbox[0], bbox[1]),
        lat=slice(bbox[2], bbox[3])
    )

    ds = ds.rename(
        {
            'lat': 'latitude',
            'lon': 'longitude',
            'elevation': 'z'
            }
        )
    return ds


GEBCO_URL = 'https://tds.marine.rutgers.edu/thredds/dodsC/other/bathymetry/GEBCO_2023/GEBCO_2023_sub_ice_topo.nc'


def region_bathymetry(extent, step=4, pad=0.5, source=GEBCO_URL):
    """GEBCO bathymetry for one region's map, loaded into memory.

    Handles regions that cross the antimeridian. Their extent is stored in
    0-360 longitude with lonmax > 180 (Fiji: [139.75, 190.25, ...]), but
    GEBCO runs -180..180. Such an extent is fetched in two pieces, and the
    piece east of 180 is shifted by +360, so longitude increases without a
    jump and contours draw cleanly on the 180-centered map from
    plotting.region_transform().

    ``step`` thins the 15-arcsecond grid (4 = 1 arcminute), which is plenty
    for the 100 m / 1000 m isobaths on a regional map and keeps the
    download small. Returns a Dataset with ``longitude``, ``latitude``,
    ``z``, the names the plotting functions expect.
    """
    lonmin, lonmax, latmin, latmax = extent
    lonmin, lonmax = lonmin - pad, lonmax + pad
    lat = slice(max(latmin - pad, -90), min(latmax + pad, 90))

    with xr.open_dataset(source) as ds:
        def piece(lo, hi, shift=0):
            z = ds['elevation'].sel(lon=slice(lo, hi), lat=lat)[::step, ::step].load()
            return z.assign_coords(lon=z.lon + shift)

        if lonmin >= 180:      # entirely east of the antimeridian, in 0-360
            parts = [piece(lonmin - 360, lonmax - 360, 360)]
        elif lonmax > 180:     # crosses it
            parts = [piece(lonmin, 180), piece(-180, lonmax - 360, 360)]
        else:
            parts = [piece(lonmin, lonmax)]

    z = xr.concat(parts, dim='lon') if len(parts) > 1 else parts[0]
    return z.rename(lon='longitude', lat='latitude').to_dataset(name='z')
    
