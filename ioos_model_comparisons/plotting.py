import datetime as dt
from datetime import datetime, timedelta
import os
import re
import warnings
from itertools import cycle
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io.shapereader import Reader
from cartopy.mpl.geoaxes import GeoAxesSubplot
import cmocean
import matplotlib.colors
import matplotlib.lines as mlines
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.io import loadmat
import scipy.ndimage as ndimage
import tcmarkers
import tropycal.tracks as tracks
import xarray as xr

from cool_maps.plot import add_bathymetry, add_features, add_ticks, create
import ioos_model_comparisons.configs as conf
from ioos_model_comparisons.calc import categorical_cmap, depth_average_uv
from ioos_model_comparisons.regions import currents_depth_average, currents_plot_depths
from oceans.ocfis import spdir2uv, uv2spdir
from shapely.geometry.polygon import LinearRing
import cartopy.mpl.ticker as cticker

# basin = tracks.TrackDataset(basin='north_atlantic', include_btk=True)

# from tropycal import realtime
# realtime_obj = realtime.Realtime()

# Suppresing warnings for a "pretty output."
warnings.simplefilter("ignore")

proj = dict(
    map=ccrs.Mercator(), # the projection that you want the map to be in
    data=ccrs.PlateCarree() # the projection that the data is.
    )


def region_transform(extent):
    """
    Build a map/data transform dict for a region, recentering the map
    projection on the antimeridian when the region's extent crosses it.

    Regions that cross the antimeridian (e.g. Fiji) store their extent in
    extended 0-360 longitude, with lonmax > 180 (see regions.py), so that
    model subsetting works directly against 0-360 grids. Handing that
    straight to the default central_longitude=0 Mercator/PlateCarree blows
    ax.set_extent() out to the whole globe, since its implicit Geodetic
    domain can't reconcile a longitude past 180 with a projection centered
    on 0. Recentering on 180 puts the antimeridian at the middle of the map
    and the projection's discontinuity at the prime meridian, which is
    clear of every such region.
    """
    central_longitude = 180 if extent[1] > 180 else 0
    return dict(
        map=ccrs.Mercator(central_longitude=central_longitude),
        data=ccrs.PlateCarree(),
    )


# Reference-location markers drawn on Guam-region maps (open red symbols,
# shapes chosen to stay distinct from the Argo/glider markers).
GUAM_REGION_MARKERS = [
    dict(lon=144.73, lat=13.41, label='Guam', marker='D'),
    dict(lon=134.48, lat=7.40, label='Palau', marker='s'),
]


def add_location_markers(axes, markers=GUAM_REGION_MARKERS, markersize=12,
                         legend_markersize=None, legend_zorder=None):
    """Draw open red reference markers on each axis, plus a lower-right legend."""
    if legend_markersize is None:
        legend_markersize = markersize
    style = dict(markeredgecolor='red', markeredgewidth=2, color='None')
    handles = [
        mlines.Line2D([], [], marker=m['marker'], markersize=legend_markersize,
                      linestyle='None', **style)
        for m in markers
    ]
    labels = [m['label'] for m in markers]
    for ax in axes:
        for m in markers:
            ax.plot(m['lon'], m['lat'], marker=m['marker'], markersize=markersize,
                    transform=ccrs.PlateCarree(), zorder=10000, **style)
        leg = ax.legend(handles=handles, labels=labels, loc='lower right',
                        fontsize=10, framealpha=0.8)
        if legend_zorder is not None:
            leg.set_zorder(legend_zorder)


def _register(path):
    """Record a just-saved figure in the figure catalog (catalog.py). Never
    raises; a no-op for paths outside the published plots root."""
    try:
        from ioos_model_comparisons import catalog
        catalog.register_figure(path)
    except Exception:
        pass


def export_fig(path, fname, script=None, dpi=150):
    """
    Helper function to save a figure with some nice formatting.
    Include script to print the script that created the plot for future ref.

    Args:
        path (str or Path): Full file name including path
        script (str, optional): Print name of script on plot. Defaults to None.
        dpi (int, optional): Dots per inch. Defaults to 150.
    """
    
    if isinstance(path, str):
        path = Path(path)
    
    os.makedirs(path, exist_ok=True)
    
    if script:
        now = dt.datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')
        plt.figtext(.98, 0.20, f"{script} {now}",  fontsize=10, rotation=90)
        
    plt.savefig(path / fname, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
    _register(path / fname)


def cmaps(variable):
    if variable == 'salinity':
        cmap = cmocean.cm.haline
    elif variable == 'temperature':
        cmap = cmocean.cm.thermal
    elif variable == 'sea_surface_height':
        cmap = cmocean.cm.balance
    return cmap


def map_add_argo(ax, df, transform=proj['data'], linestyle='None'):
    tdf = df.reset_index()
    # most_recent = tdf.loc[tdf.groupby('argo')['time'].idxmax()]
    most_recent = tdf


    # Limit the dataframe to the most recent 50 floats
    # most_recent = most_recent[most_recent['time'] == most_recent['time'].max()]

    # if most_recent.shape[0] > 50:
    #     most_recent = tdf.sample(n=50, random_state=1)
    #     custom_cmap = matplotlib.colors.ListedColormap('red', N=most_recent.shape[0])
    #     marker = cycle(['o'])
    # else:

    # Sort most_recent
    most_recent = most_recent.sort_values(by=['argo', 'time'])

    custom_cmap = categorical_cmap(10, 5, cmap="tab10")
    marker_cycle = cycle(['o', 'h', 'p'])

    handles = {}
    n = 0
    for argo_id, group in most_recent.groupby('argo', sort=False):
        m = next(marker_cycle)
        h = ax.plot(group.lon.values, group.lat.values,
                marker=m, linestyle=linestyle,
                markersize=7, markeredgecolor='black',
                color=custom_cmap.colors[n % len(custom_cmap.colors)],
                label=argo_id,
                transform=transform,
                zorder=10000)
        handles[argo_id] = h[0]
        n = n + 1
    return handles

def map_add_argo_single_color(ax, df, transform=proj['data'], linestyle='None'):
    tdf = df.reset_index()
    # most_recent = tdf.loc[tdf.groupby('argo')['time'].idxmax()]
    most_recent = tdf


    # Limit the dataframe to the most recent 50 floats
    # most_recent = most_recent[most_recent['time'] == most_recent['time'].max()]

    # if most_recent.shape[0] > 50:
    #     most_recent = tdf.sample(n=50, random_state=1)
    # #     custom_cmap = matplotlib.colors.ListedColormap('red', N=most_recent.shape[0])
    # #     marker = cycle(['o'])
    # # else:

    # Sort most_recent
    most_recent = most_recent.sort_values(by=['argo', 'time'])

    n = 0
    for argo_id, group in most_recent.groupby('argo', sort=False):
        h = ax.plot(group.lon.values, group.lat.values,
                marker='o', linestyle=linestyle,
                markersize=7, markeredgecolor='black',
                color='lime',
                label=argo_id,
                transform=transform,
                zorder=10000)
        n = n + 1

def map_add_all_argo(ax, df, transform=proj['data'], markersize=7):
    grouped = df.groupby(['lon', 'lat'])
    for i, x in grouped:
        ax.plot(i[0], i[1], marker='o', markersize=markersize, markeredgecolor='black', color='green', transform=transform)


def map_add_currents(ax, ds, coarsen=None, ptype="quiver",
                    scale=90, headwidth=2.75, headlength=2.75, headaxislength=2.5,
                    density=2, linewidth=.75, color='black',
                    transform=proj['data']):
    """
    Add currents to map

    Args:
        ax (ax): matplotlib.Axes
        ds (xarray.DataSet): xarray 
        coarsen (_type_, optional): Amount to downsample by. Defaults to None.
        ptype (str, optional): Plot type: "quiver" or "streamplot". Defaults to "quiver".
        scale (int, optional): _description_. Defaults to 90.
        headwidth (float, optional): _description_. Defaults to 2.75.
        headlength (float, optional): _description_. Defaults to 2.75.
        headaxislength (float, optional): _description_. Defaults to 2.5.
        transform (_type_, optional): _description_. Defaults to ccrs.PlateCarree().
        density (int, optional): _description_. Defaults to 3.
        linewidth (float, optional): Line width for streamplot. Defaults to .75.
        color (str, optional): Line color for streamplot. Defaults to 'black'.

    Returns:
        _type_: _description_
    """
    angle, speed = uv2spdir(ds['u'], ds['v'])  # convert u/v to angle and speed
    
    if ptype == "quiver":
        if coarsen:
            try:
                ds = ds.coarsen(lon=coarsen, boundary='pad').mean().coarsen(lat=coarsen, boundary='pad').mean()
                mesh = True
            except ValueError:
                ds = ds.coarsen(x=coarsen, boundary='pad').mean().coarsen(y=coarsen, boundary='pad').mean()
                mesh = False

        u, v = spdir2uv(  # convert angle and speed back to u/v, normalizing the arrow sizes
            np.ones_like(speed),
            angle,
            deg=True
        )

        qargs = {}
        qargs['scale'] = scale
        qargs['headwidth'] = headwidth
        qargs['headlength'] = headlength
        qargs['headaxislength'] = headaxislength
        qargs['transform'] = transform

        if mesh:
            lons, lats = np.meshgrid(ds['lon'], ds['lat'])
            q = ax.quiver(lons, lats, u, v, **qargs)
        else:
            q = ax.quiver(
                ds.lon.squeeze().data,
                ds.lat.squeeze().data, 
                u.squeeze(), 
                v.squeeze(), 
                **qargs)
    elif ptype == "streamplot":
        lons = ds.lon.squeeze().data
        lats = ds.lat.squeeze().data
        u = ds.u.squeeze().data
        v = ds.v.squeeze().data
        
        sargs = {}
        sargs["transform"] = transform
        sargs["density"] = density
        sargs["linewidth"] = linewidth
        if color:
            sargs["color"] = color
        else:
            sargs["color"] = speed
            sargs["cmap"] = cmocean.cm.speed
        sargs['zorder'] = 120
        q = ax.streamplot(lons, lats, u, v, **sargs)
    return q


def map_add_eez(ax, zorder=10, color='white', linewidth=0.75, linestyle='-'):
    # reader = Reader('').geometries()

    # filtered = []
    # for record in reader.records():
    #     if record.attributes['LINE_TYPE'] == 'Straight Baseline':
    #         continue
    #     else:
    #         filtered.append(record.geometry)
            
    shape_feature = cfeature.ShapelyFeature(
        Reader(conf.eez_path).geometries(),
        proj['data'],
        linestyle=linestyle,
        linewidth=linewidth,
        edgecolor=color, 
        facecolor='none'
        )
    h = ax.add_feature(shape_feature, zorder=zorder)
    return h


def map_add_gliders(ax, df, transform=proj['data'], color='white'):
    for g, new_df in df.groupby(level=0):
        # if 'ru29' in g:
        q = new_df.iloc[-1]
 # ax.plot(new_df['lon'], new_df['lat'], color=color,
        #         linewidth=2, transform=transform, zorder=10000)
        # ax.plot(q['lon'], q['lat'], marker='^', markeredgecolor='black',
        #         markersize=7, label=g, transform=transform, zorder=10000)
        ax.plot(new_df['lon'], new_df['lat'], color=color,
                linewidth=3, transform=transform, zorder=10000)
        # Strip the trailing deployment timestamp (e.g. "-20260907T0000") so
        # the legend just shows the glider id, not the full dataset name.
        label = re.sub(r'-\d{8}T\d{4}$', '', g)
        ax.plot(q['lon'], q['lat'], marker='^', markeredgecolor='black',
                markersize=9, label=label, transform=transform, zorder=10000)
        # map_add_legend(ax)

def map_add_gliders_single_color(ax, df, transform=proj['data'], color='white', size=8):
    for g, new_df in df.groupby(level=0):
        # if 'ru29' in g:
        q = new_df.iloc[-1]
        # ax.plot(new_df['lon'], new_df['lat'], color=color,
        #         linewidth=2, transform=transform, zorder=10000)
        # ax.plot(q['lon'], q['lat'], marker='^', markeredgecolor='black',
        #         markersize=7, label=g, transform=transform, zorder=10000)
        ax.plot(new_df['lon'], new_df['lat'], color=color,
                linewidth=3, transform=transform, zorder=10000)
        ax.plot(q['lon'], q['lat'], color='lime', marker='^', markeredgecolor='black',
                markersize=size, transform=transform, zorder=10000)

def map_add_inset(ax, x=.8, y=.3, size=.5, extent=None, zoom_extent=None):
    """_summary_

    Args:
        ax (_type_): _description_
        x (float, optional): inset x location relative to main plot (ax) in normalized units. Defaults to .8.
        y (float, optional): inset y location relative to main plot (ax) in normalized units. Defaults to .3.
        size (float, optional): _description_. Defaults to 0.5.

    Returns:
        _type_: _description_
    """
    import cartopy
    # Inset Axis
    # axin = plt.axes([0, 0, 1, 1], projection=ccrs.Mercator())
    # position = [x - size / 2, y - size / 2, size, size]
    # ip = InsetPosition(ax, position)
    # axin.set_axes_locator(ip)
    axins = inset_axes(ax, width="40%", height="40%", loc="lower left", 
                       axes_class=cartopy.mpl.geoaxes.GeoAxes, 
                       axes_kwargs=dict(map_projection=ccrs.Mercator()))
    axins.set_extent(extent)

    if zoom_extent:
        lonmin, lonmax, latmin, latmax = zoom_extent

        nvert = 100
        lons = np.r_[np.linspace(lonmin, lonmin, nvert),
                    np.linspace(lonmin, lonmax, nvert),
                    np.linspace(lonmax, lonmax, nvert)].tolist()
        lats = np.r_[np.linspace(latmin, latmax, nvert),
                    np.linspace(latmax, latmax, nvert),
                    np.linspace(latmax, latmin, nvert)].tolist()
        
        ring = LinearRing(list(zip(lons, lats)))
        axins.add_geometries([ring], ccrs.PlateCarree(), facecolor='none', edgecolor='red', linewidth=1, zorder=1000)
    return axins


def map_add_legend(ax):
    # Shrink current axis by 20%
    box = ax.get_position()
    ax.set_position([box.x0, box.y0, box.width * 0.8, box.height])
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))


def map_add_transects(ax, transects, transform=proj['data']):
    ax.plot(transects['lon'], transects['lat'], 'r-', transform=transform)


def add_colorbar(ax, h, location="bottom", constrain=True):

    if isinstance(ax, list):
        # Multiple axes are being passed
        multi = True
    elif isinstance(ax, GeoAxesSubplot):
        multi = False

    # We want to minimize input parameters to functions. We need the fig
    # so we can use the .get_figure() method on the axes 
    if multi:
        fig = ax[0].get_figure()
    else:
        fig = ax.get_figure()

    if constrain:
        # Constrain the colorbar to the size of the plot
        if location == "bottom" or location == "top":
            if multi:
                # length = len(ax)
                widths = 250 + sum([a.bbox.width for a in ax])
                ax_ratio = 0.047*(widths/ax[0].bbox.height)
            else:
                ax_ratio = 0.047*(ax.bbox.width/ax.bbox.height)
        elif location == "left" or location == "right":
            if multi:
                ax_ratio = 0.047*(sum([a.bbox.height for a in ax])/ax[0].bbox.width)
            else:
                ax_ratio = 0.047*(ax.bbox.height/ax.bbox.width)
    else:
        ax_ratio = 0.15 # This is the default in matplotlib.
        
    # Add colorbar to axes
    cb = fig.colorbar(h, ax=ax, location=location, fraction=ax_ratio)
    return cb


def plot_model_region(ds, region,
                      bathy=None,
                      argo=None,
                      gliders=None,
                      currents=dict(bool=False),
                      transform=dict(
                          map=proj['map'],
                          data=proj['data']
                          ),
                      legend=True,
                      model='rtofs',
                      path_save=os.getcwd(),
                      dpi=150,
                      t0=None):
    """

    :param lon: longitude
    :param lat: latitude
    :param variable: data variable you want to plot
    :param kwargs:
    :return:
    """
    region_name = region["name"]
    extent = region["extent"]
    time = pd.to_datetime(ds.time.values)

    # Create subdirectory for region
    region_file_str = '_'.join(region_name.lower().split(' '))
    path_save_region = path_save / 'regions' / region_file_str

    if not isinstance(gliders, pd.DataFrame):
        gliders = pd.DataFrame()
    
    if not isinstance(argo, pd.DataFrame):
        argo = pd.DataFrame()

    # Iterate through the region dictionary. This dict contains information
    # on what variables and depths to plot. 
    for key, values in region["variables"].items():
        # Create subdirectory for variable under region directory
        var_str = ' '.join(key.split('_')).title()

        # Iterate through values of the key
        for item in values:
            print(f"Plotting {key} at {item['depth']} m")
            depth = item['depth']

            # Select variable and depth to plot
            # print(ds[k].name)
            try:
                da = ds[key].sel(depth=depth)
            except KeyError:
                da = ds[key]

            # Create subdirectory for depth under variable subdirectory
            save_dir_final = path_save_region / f"{key}_{depth}m" / time.strftime('%Y/%m')
            os.makedirs(save_dir_final, exist_ok=True)

            # Create a string for the title of the plot
            title_time = time.strftime("%Y-%m-%d %H:%M:%S")
            title = f"{model.upper()} - {var_str} ({depth} m) - {title_time}\n"

            # if not gliders.empty or not argo.empty:
            #         title += f'Assets ({str(t0)} to {str(time)})'

            # Create a file name to save the plot as
            sname = f'{model}-{key}-{time.strftime("%Y-%m-%dT%H%M%SZ")}'
            save_file = save_dir_final / f"{sname}.png"

            # Create a map figure and serialize it if one doesn't already exist
            region_name = "_".join(region["name"].split(' ')).lower()
            path_maps = path_save / "mapfigs"
            os.makedirs(path_maps, exist_ok=True)
            sfig = (path_maps / f"{region_name}_fig.pkl")

            # if not sfig.exists():
                # Create an empty projection within set extent
            fig, ax = create(extent, proj=transform['map'])

            # Add bathymetry
            if bathy:
                add_bathymetry(ax,
                                bathy.longitude.values, 
                                bathy.latitude.values, 
                                bathy.z.values,
                                levels=(-1000, -100),
                                zorder=1.5)

            #     save_fig(fig, path_maps, f"{region_name}_fig.pkl")       
            # else:
            #     fig = load_fig(sfig)
            #     ax = fig.axes[0]
                               
            rargs = {}
            rargs['argo'] = argo
            rargs['gliders'] = gliders
            rargs['transform'] = transform['data']  
            plot_regional_assets(ax, **rargs)

            cargs = {}
            cargs['vmin'] = item['limits'][0]
            cargs['vmax'] = item['limits'][1]
            cargs['transform'] = transform['data']
            cargs['cmap'] = cmaps(da.name)
            cargs['levels'] = np.arange(cargs['vmin'], cargs['vmax'], item['limits'][2])
            cargs['extend'] = 'both'

            try:
                cargs.pop('vmin'), cargs.pop('vmax')
            except KeyError:
                pass
            
            # If the xarray DataArray contains data, let's contour the data.
            if da is not None:
                h = ax.contourf(da['lon'], da['lat'], da.squeeze(), **cargs)

                # Create the colorbar
                axins = inset_axes(ax,  # here using axis of the lowest plot
                    width="2.5%",  # width = 5% of parent_bbox width
                    height="100%",  # height : 340% good for a (4x4) Grid
                    loc='lower left',
                    bbox_to_anchor=(1.05, 0., 1, 1),
                    bbox_transform=ax.transAxes,
                    borderpad=0
                    )
                cb = plt.colorbar(h, cax=axins)
                cb.ax.tick_params(labelsize=12)
                cb.set_label(f'{da.name.title()} ({da.units})', fontsize=13)

            ax.set_title(title, fontsize=16, fontweight='bold')

            if legend:
                h, l = ax.get_legend_handles_labels()  # get labels and handles from ax1

                if (len(h) > 0) & (len(l) > 0):
                    # Shrink current axis's height by 10% on the bottom
                    box = ax.get_position()
                    ax.set_position([box.x0, box.y0 + box.height * 0.1,
                                    box.width, box.height * 0.9])

                    # Put a legend below current axis
                    ax.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, -0.05),
                            fancybox=True, shadow=True, ncol=5)
                    legstr = f'Glider/Argo Search Window: {str(t0)} to {str(time)}'
                    plt.figtext(0.5, -0.07, legstr, ha="center", fontsize=10, fontweight='bold')

            # fig.savefig(save_file, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
            
            # # Add currents
            if currents['bool']:
                quiver_dir = save_dir_final / "currents"
                os.makedirs(quiver_dir, exist_ok=True)
                
                save_file_q = quiver_dir / f"{sname}.png"
                coarsen = currents['coarsen']
                map_add_currents(ax, da, coarsen=coarsen[model], **currents['kwargs'])
                fig.savefig(save_file_q, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
                _register(save_file_q)
            
            plt.close()

def plot_model_region_currents(
    tds,
    region,
    transform=dict(
        map=proj['map'],
        data=proj['data']
        ),
    legend=True,
    path_save=Path(os.getcwd()),
    dpi=150,
    t0=None,
    currents=None
    ):
    """

    :param lon: longitude
    :param lat: latitude
    :param variable: data variable you want to plot
    :param kwargs:
    :return:
    """
    # region_name = region["name"]
    # extent = region["extent"]
    region_name = 'yucatan'
    # extent = [-88, -84, 18, 22]
    extent = [-90, -78, 18, 28]

    # Create subdirectory for region
    region_file_str = '_'.join(region_name.lower().split(' '))
    path_save_region = path_save / 'regions' / region_file_str
    
    # Create subdirectory for depth under variable subdirectory
    save_dir_final = path_save_region 
    os.makedirs(save_dir_final, exist_ok=True)

    # Create a string for the title of the plot
 
    # Create a file name to save the plot as
    save_file = save_dir_final / f"passengers.png"

    fig, ax = create(extent, proj=ccrs.Mercator(), bathymetry=False, figsize=(16,9))
                               
    url = 'https://encdirect.noaa.gov/arcgis/services/encdirect/enc_overview/MapServer/WMSServer?request=GetCapabilities&service=WMS'
    url2 = 'https://encdirect.noaa.gov/arcgis/services/encdirect/enc_general/MapServer/WMSServer?request=GetCapabilities&service=WMS'
    # url = 'https://encdirect.noaa.gov/arcgis/services/encdirect/enc_coastal/MapServer/WMSServer?request=GetCapabilities&service=WMS'

    layers2 = [
        '1',
        '2',
        '3',
        '4',
        '5',
        #  '6',
        '7',
        '8',
        # '9',
        '10',
        '11',
        '12',
        '13',
        # '14',
        '15',
        '16',
        '17',
        '18',
        '19',
        # '20',
        '21',
        # '22',
        '23',
        '24',
        '25',
        '26',
        '27',
        '28',
        '29',
        '30',
        '31',
        # '32',
        '33',
        '34',
        # '35',
        '36',
        '37',
        # '38',
        '39',
        # '40',
        '41',
        '42',
        '43',
        # '44',
        '45',
        '46',
        '47',
        '48',
        # '49',
        '50',
        '51',
        '52',
        # '53',
        '54',
        # '55',
        '56',
        # '57',
        '58',
        '59',
        # '60',
        '61',
        # '62',
        # '63',
        '64',
        # '65',
        '66',
        '67',
        # '68',
        '69',
        # '70',
        '71',
        '72',
        '73',
        # '74',
        '75',
        # '76',
        '77',
        '78',
        # '79',
        '80',
        '81',
        # '82',
        '83',
        '84',
        '85',
        '86',
        # '87',
        '88',
        # '89',
        '90',
        '91',
        '92',
        '93',
        '94',
        # '95',
        '96',
        '97',
        '98',
        '99',
        '100',
        # '101',
        '102',
        '103',
        '104',
        '105',
        '106',
        '107',
        '108',
        # '109',
        '110',
        # '111',
        '112',
        '113',
        '114',
        '115',
        '116',
        '117',
        '118',
        '119',
        '120',
        '121',
        '122',
        '123',
        '124']

    layers = [
        '1',
        '2',
        '3',
        '4',
        '5',
        # '6',
        '7',
        '8',
        # '9',
        '10',
        '11',
        '12',
        '13',
        '14',
        '15',
        # '16',
        '17',
        # '18',
        '19',
        # '20',
        '21',
        # '22',
        '23',
        '24',
        # '25',
        '26',
        # '27',
        '28',
        '29',
        # '30',
        '31',
        # '32',
        '33',
        # '34',
        '35',
        '36',
        # '37',
        '38',
        '39',
        # '40',
        '41',
        '42',
        # '43',
        '44',
        # '45',
        '46',
        # '47',
        '48',
        '49',
        # '50',
        '51',
        '52',
        # '53',
        '54',
        # '55',
        '56',
        # '57',
        '58',
        '59',
        # '60',
        '61',
        '62',
        '63',
        # '64',
        '65',
        # '66',
        '67',
        '68',
        '69',
        '70',
        '71',
        # '72',
        '73',
        '74',
        '75',
        # '76',
        '77',
        # '78',
        '79',
        '80',
        '81',
        '82',
        '83',
        '84',
        # '85',
        '86',
        '87',
        '88',
        '89',
        '90',
        '91',
        '92',
        '93',
        '94',
        '95',
        '96',]


    
    # ax.add_wms(wms=url2, layers=layers2)
    
    # map_add_eez(ax, color='red')

        # # Create the colorbar
        # axins = inset_axes(ax,  # here using axis of the lowest plot
        #     width="2.5%",  # width = 5% of parent_bbox width
        #     height="100%",  # height : 340% good for a (4x4) Grid
        #     loc='lower left',
        #     bbox_to_anchor=(1.05, 0., 1, 1),
        #     bbox_transform=ax.transAxes,
        #     borderpad=0
        #     )
        # cb = plt.colorbar(h, cax=axins)
        # cb.ax.tick_params(labelsize=12)
        # cb.set_label(f'{da.name.title()} ({da.units})', fontsize=13)

    # ax.set_title(title, fontsize=16, fontweight='bold')

    if legend:
        h, l = ax.get_legend_handles_labels()  # get labels and handles from ax1

        if (len(h) > 0) & (len(l) > 0):
            # Shrink current axis's height by 10% on the bottom
            box = ax.get_position()
            ax.set_position([box.x0, box.y0 + box.height * 0.1,
                            box.width, box.height * 0.9])

            # Put a legend below current axis
            ax.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, -0.05),
                    fancybox=True, shadow=True, ncol=5)
            legstr = f'Glider/Argo Search Window: {str(t0)} to {str(time)}'
            plt.figtext(0.5, -0.07, legstr, ha="center", fontsize=10, fontweight='bold')

    # fig.savefig(save_file, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
    
    # Add currents
    coarsen = currents['coarsen']
    map_add_currents(ax, tds, coarsen=coarsen['rtofs'], **currents['kwargs'])

    # Initialize qargs dictionary for input into contour plot of magnitude
    qargs = {}
    qargs['transform'] = transform['data']
    qargs['cmap'] = cmocean.cm.speed
    qargs['extend'] = "max"
    
    _, mag_r = uv2spdir(tds['u'], tds['v'])

    m1 = ax.contourf(tds["lon"], tds["lat"], mag_r, **qargs)
    cb = fig.colorbar(m1, ax=ax, orientation="vertical", shrink=.95, aspect=80)#, shrink=0.7, aspect=20*0.7)
    # cb = add_colorbar(axs[:2], m1, location="bottom")
    cb.ax.tick_params(labelsize=12)
    cb.set_label(f'Magnitude (m/s)', fontsize=12, fontweight="bold")

    field_lon = [-86.6021, -85.5144,-84.97, -84.9102, -85.1849, -85.5144, -86.6076]
    field_lat = [21.2004, 22.5968, 21.8544, 21.0056, 20.1880, 19.7544, 21.1901]
    ax.fill(field_lon, field_lat, color='coral', edgecolor='black', transform=ccrs.PlateCarree(), alpha=0.6, zorder=3000)

    style = "Simple, tail_width=0.5, head_width=8, head_length=8"
    style1 = "Simple, tail_width=0.5, head_width=8, head_length=8"

    import matplotlib.patches as patches

    # Triangle
    kw = dict(arrowstyle=style1, color="red", alpha=.5, linewidth=2, transform=ccrs.PlateCarree(), zorder=3000, label='Fixed')
    a1 = patches.FancyArrowPatch((-85.700000, 20.300000), (-84.5, 21.5), **kw)
    # a2 = patches.FancyArrowPatch((-84.5, 21.5), (-85.25, 19.25), **kw)
    a3 = patches.FancyArrowPatch((-84.5, 21.5),(-85.700000, 18.850000), **kw)

    plt.gca().add_patch(a1)
    # plt.gca().add_patch(a2)
    plt.gca().add_patch(a3)

    # # Triangle 2
    kw = dict(arrowstyle=style, color="limegreen", linewidth=4, transform=ccrs.PlateCarree(), zorder=3000)
    a4 = patches.FancyArrowPatch((-87.051600, 18.819800), (-85.700000, 20.300000), **kw)
    a5 = patches.FancyArrowPatch((-85.700000, 20.300000), (-85.700000, 18.850000), **kw)
    a6 = patches.FancyArrowPatch((-85.700000, 18.850000), ( -87.051600, 18.819800), **kw)
    # 18.819800, -87.051600
    # 20.300000, -85.700000
    # 18.850000, -85.700000
    # 18.946810, -87.272580 - Deployment location

    d1 = ax.plot(-87.272580, 18.946810, markersize=8, marker='o', color='limegreen', linestyle='None', markeredgecolor='black', transform=ccrs.PlateCarree(), zorder=4000)
    
    plt.gca().add_patch(a4)
    plt.gca().add_patch(a5)
    plt.gca().add_patch(a6)

    # Curvy area
    kw = dict(arrowstyle=style, color="magenta", linewidth=4, transform=ccrs.PlateCarree(), zorder=3000, label='Expected')
    a4 = patches.FancyArrowPatch((-86.5, 20.5), (-86, 21.25), **kw)
    # a2 = patches.FancyArrowPatch((-85.75, 21.5), (-88, 25), connectionstyle="angle3, angleA=90, angleB=20", **kw)
    a5 = patches.FancyArrowPatch((-85.75, 21.5), (-88, 25), connectionstyle="angle3, angleA=70, angleB=15", **kw)
    a6 = patches.FancyArrowPatch((-85.75, 21.5), (-84, 23.5), connectionstyle="angle3, angleA=75, angleB=-20", **kw)
    a7 = patches.FancyArrowPatch((-85.75, 21.5), (-84, 24.5), connectionstyle="angle3, angleA=75, angleB=-40", **kw)
    a8 = patches.FancyArrowPatch((-84, 24), (-82.25, 24), **kw)
    # a6 = patches.FancyArrowPatch((-82, 24), (-81.25, 23.5), **kw)
    # a7 = patches.FancyArrowPatch((-80.75, 24), (-80, 25), **kw)
    # a3 = patches.FancyArrowPatch((-0.4, -0.6), (0.4, -0.6), connectionstyle="arc3,rad=.5", **kw)

    # for a in [a1, a2, a3]:
        # plt.gca().add_patch(a)
    plt.gca().add_patch(a4)
    plt.gca().add_patch(a5)
    plt.gca().add_patch(a6)
    plt.gca().add_patch(a7)
    plt.gca().add_patch(a8)
    # plt.gca().add_patch(a6)
    # plt.gca().add_patch(a7)

    # Area 1
    field_lon = [-86.5, -86.5, -87.3, -87.3, -86.5]
    field_lat = [19, 20, 20, 19, 19]
    ax.fill(field_lon, field_lat, color='coral', edgecolor='black', transform=ccrs.PlateCarree(), alpha=0.6, zorder=3000)
    l1 = ax.plot(field_lon, field_lat, color='maroon', linewidth=4, zorder=3000, transform=ccrs.PlateCarree(), label='Fixed')
    
    # Area 2
    field_lon = [-86.75, -86, -85.5, -86.25, -86.75]
    field_lat = [20.75, 20.75, 21.5, 21.5, 20.75]
    ax.fill(field_lon, field_lat, color='coral', edgecolor='black', transform=ccrs.PlateCarree(), alpha=0.6, zorder=3000)
    ax.plot(field_lon, field_lat, color='maroon', linewidth=4, zorder=3000, transform=ccrs.PlateCarree())

    # # Florida
    ax.text(-82, 27.5, 'Florida', fontsize=14, transform=ccrs.PlateCarree(), zorder=3000)
    
    # # Cuba
    ax.text(-81, 22.4, 'Cuba', fontsize=14, transform=ccrs.PlateCarree(), zorder=3000)
    
    # # Mexico
    ax.text(-89.5, 19, 'Mexico', fontsize=14, transform=ccrs.PlateCarree(), zorder=3000)
    
    # # Yucatan/Quintana Roo
    ax.text(-89.9, 21, 'Yucatan/Quintana Roo', fontsize=13, transform=ccrs.PlateCarree(), zorder=3000)


    # Add loop current contour from WHO Group
    fname = '/Users/mikesmith/Downloads/2023-11-11_fronts.mat'
    data = loadmat(fname)
 
    fronts = []
    for item in data['BZ_all'][0]:
        loop_y = item['y'].T
        loop_x = item['x'].T

        hf = ax.plot(loop_x, loop_y,
                     linestyle=item['LineStyle'][0],
                     color='black',
                     linewidth=3, 
                     transform=ccrs.PlateCarree(), 
                     zorder=120
                     )
        fronts.append(hf)

        # Add arrows
        start_lon = item['bx'].T
        start_lat = item['by'].T
        end_lon = item['tx'].T
        end_lat = item['ty'].T

        for count, _ in enumerate(start_lon):
            ax.arrow(
                start_lon[count][0],
                start_lat[count][0],
                end_lon[count][0]-start_lon[count][0],
                end_lat[count][0]-start_lat[count][0],
                linewidth=0, 
                head_width=0.1,
                shape='full', 
                fc='black', 
                ec='black',
                transform=ccrs.PlateCarree(),
                zorder=130,
                )
    fronts.reverse()
    url = 'https://gis.charttools.noaa.gov/arcgis/rest/services/MarineChart_Services/NOAACharts/MapServer/WMTS'
    w = ax.add_wmts(wmts=url, layer_name='MarineChart_Services_NOAACharts')
    # ax.legend([a1, l1[0], a6], ['Fixed', 'Fixed', 'Expected'], loc='upper left', title='Glider Tracks')
    legend_h = []
    import matplotlib.lines as mlines
    # legend_h.append(mlines.Line2D([], [], linestyle='-', color='red', linewidth=6))
    legend_h.append(mlines.Line2D([], [], linestyle='-', color='maroon', linewidth=6))
    legend_h.append(mlines.Line2D([], [], linestyle='-', color='limegreen', linewidth=6))
    legend_h.append(mlines.Line2D([], [], linestyle='-', color='magenta', linewidth=6))
    legend_h.append(d1[0])

    ax.legend(legend_h, ['HFR/ROCIS Area', 'Yucatan Inflow', 'Yucatan Outflow', "Deployment Location"], loc='lower right', title='Glider Tracks', title_fontproperties={'weight':'bold'}).set_zorder(10000)
    # plt.figtext(0.25, 0.01, 'Fixed tracks will be followed as shown.\nExpected tracks will approximately follow tracks as shown but may be affected by currents in unpredictable way.', ha="left", fontsize=9, fontstyle='italic')

    fig.savefig(save_file, dpi=150, bbox_inches='tight', pad_inches=0.1)
    _register(save_file)

    plt.close()


def plot_grase(
    region,
    transform=dict(
        map=proj['map'],
        data=proj['data']
        ),
    legend=True,
    path_save=Path(os.getcwd()),
    dpi=150,
    t0=None,
    currents=None
    ):
    """

    :param lon: longitude
    :param lat: latitude
    :param variable: data variable you want to plot
    :param kwargs:
    :return:
    """
    # region_name = region["name"]
    # extent = region["extent"]
    region_name = 'yucatan'
    # extent = [-88, -84, 18, 22]
    extent = [-90, -78, 18, 28]

    # Create subdirectory for region
    region_file_str = '_'.join(region_name.lower().split(' '))
    path_save_region = path_save / 'regions' / region_file_str
    
    # Create subdirectory for depth under variable subdirectory
    save_dir_final = path_save_region 
    os.makedirs(save_dir_final, exist_ok=True)

    # Create a string for the title of the plot
 
    # Create a file name to save the plot as
    save_file = save_dir_final / f"passengers.png"

    fig, ax = create(extent, proj=ccrs.PlateCarree(), bathymetry=False, figsize=(16,9))
                               
    url = 'https://encdirect.noaa.gov/arcgis/services/encdirect/enc_overview/MapServer/WMSServer?request=GetCapabilities&service=WMS'
    url2 = 'https://encdirect.noaa.gov/arcgis/services/encdirect/enc_general/MapServer/WMSServer?request=GetCapabilities&service=WMS'
    # url = 'https://encdirect.noaa.gov/arcgis/services/encdirect/enc_coastal/MapServer/WMSServer?request=GetCapabilities&service=WMS'

    layers2 = [
        '1',
        '2',
        '3',
        '4',
        '5',
        #  '6',
        '7',
        '8',
        # '9',
        '10',
        '11',
        '12',
        '13',
        # '14',
        '15',
        '16',
        '17',
        '18',
        '19',
        # '20',
        '21',
        # '22',
        '23',
        '24',
        '25',
        '26',
        '27',
        '28',
        '29',
        '30',
        '31',
        # '32',
        '33',
        '34',
        # '35',
        '36',
        '37',
        # '38',
        '39',
        # '40',
        '41',
        '42',
        '43',
        # '44',
        '45',
        '46',
        '47',
        '48',
        # '49',
        '50',
        '51',
        '52',
        # '53',
        '54',
        # '55',
        '56',
        # '57',
        '58',
        '59',
        # '60',
        '61',
        # '62',
        # '63',
        '64',
        # '65',
        '66',
        '67',
        # '68',
        '69',
        # '70',
        '71',
        '72',
        '73',
        # '74',
        '75',
        # '76',
        '77',
        '78',
        # '79',
        '80',
        '81',
        # '82',
        '83',
        '84',
        '85',
        '86',
        # '87',
        '88',
        # '89',
        '90',
        '91',
        '92',
        '93',
        '94',
        # '95',
        '96',
        '97',
        '98',
        '99',
        '100',
        # '101',
        '102',
        '103',
        '104',
        '105',
        '106',
        '107',
        '108',
        # '109',
        '110',
        # '111',
        '112',
        '113',
        '114',
        '115',
        '116',
        '117',
        '118',
        '119',
        '120',
        '121',
        '122',
        '123',
        '124']

    layers = [
        '1',
        '2',
        '3',
        '4',
        '5',
        # '6',
        '7',
        '8',
        # '9',
        '10',
        '11',
        '12',
        '13',
        '14',
        '15',
        # '16',
        '17',
        # '18',
        '19',
        # '20',
        '21',
        # '22',
        '23',
        '24',
        # '25',
        '26',
        # '27',
        '28',
        '29',
        # '30',
        '31',
        # '32',
        '33',
        # '34',
        '35',
        '36',
        # '37',
        '38',
        '39',
        # '40',
        '41',
        '42',
        # '43',
        '44',
        # '45',
        '46',
        # '47',
        '48',
        '49',
        # '50',
        '51',
        '52',
        # '53',
        '54',
        # '55',
        '56',
        # '57',
        '58',
        '59',
        # '60',
        '61',
        '62',
        '63',
        # '64',
        '65',
        # '66',
        '67',
        '68',
        '69',
        '70',
        '71',
        # '72',
        '73',
        '74',
        '75',
        # '76',
        '77',
        # '78',
        '79',
        '80',
        '81',
        '82',
        '83',
        '84',
        # '85',
        '86',
        '87',
        '88',
        '89',
        '90',
        '91',
        '92',
        '93',
        '94',
        '95',
        '96',]


    
    # ax.add_wms(wms=url2, layers=layers2)
    
    # map_add_eez(ax, color='red')

        # # Create the colorbar
        # axins = inset_axes(ax,  # here using axis of the lowest plot
        #     width="2.5%",  # width = 5% of parent_bbox width
        #     height="100%",  # height : 340% good for a (4x4) Grid
        #     loc='lower left',
        #     bbox_to_anchor=(1.05, 0., 1, 1),
        #     bbox_transform=ax.transAxes,
        #     borderpad=0
        #     )
        # cb = plt.colorbar(h, cax=axins)
        # cb.ax.tick_params(labelsize=12)
        # cb.set_label(f'{da.name.title()} ({da.units})', fontsize=13)

    # ax.set_title(title, fontsize=16, fontweight='bold')

    # if legend:
    #     h, l = ax.get_legend_handles_labels()  # get labels and handles from ax1

    #     if (len(h) > 0) & (len(l) > 0):
    #         # Shrink current axis's height by 10% on the bottom
    #         box = ax.get_position()
    #         ax.set_position([box.x0, box.y0 + box.height * 0.1,
    #                         box.width, box.height * 0.9])

    #         # Put a legend below current axis
    #         ax.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, -0.05),
    #                 fancybox=True, shadow=True, ncol=5)
    #         legstr = f'Glider/Argo Search Window: {str(t0)} to {str(time)}'
    #         plt.figtext(0.5, -0.07, legstr, ha="center", fontsize=10, fontweight='bold')

    # fig.savefig(save_file, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
    
    # # Add currents
    # coarsen = currents['coarsen']
    # map_add_currents(ax, tds, coarsen=coarsen['rtofs'], **currents['kwargs'])

    # # Initialize qargs dictionary for input into contour plot of magnitude
    # qargs = {}
    # qargs['transform'] = transform['data']
    # qargs['cmap'] = cmocean.cm.speed
    # qargs['extend'] = "max"
    
    # _, mag_r = uv2spdir(tds['u'], tds['v'])

    # m1 = ax.contourf(tds["lon"], tds["lat"], mag_r, **qargs)
    # cb = fig.colorbar(m1, ax=ax, orientation="vertical", shrink=.95, aspect=80)#, shrink=0.7, aspect=20*0.7)
    # # cb = add_colorbar(axs[:2], m1, location="bottom")
    # cb.ax.tick_params(labelsize=12)
    # cb.set_label(f'Magnitude (m/s)', fontsize=12, fontweight="bold")

    # field_lon = [-86.6021, -85.5144,-84.97, -84.9102, -85.1849, -85.5144, -86.6076]
    # field_lat = [21.2004, 22.5968, 21.8544, 21.0056, 20.1880, 19.7544, 21.1901]
    # ax.fill(field_lon, field_lat, color='coral', edgecolor='black', transform=ccrs.PlateCarree(), alpha=0.6, zorder=3000)

    style = "Simple, tail_width=0.5, head_width=8, head_length=8"
    style1 = "Simple, tail_width=0.5, head_width=8, head_length=8"

    import matplotlib.patches as patches

    # # Curvy area
    # kw = dict(arrowstyle=style, color="magenta", linewidth=4, transform=ccrs.PlateCarree(), zorder=3000, label='Expected')
    # a4 = patches.FancyArrowPatch((-86.5, 20.5), (-86, 21.25), **kw)
    # a5 = patches.FancyArrowPatch((-85.75, 21.5), (-88, 25), connectionstyle="angle3, angleA=70, angleB=15", **kw)
    # a6 = patches.FancyArrowPatch((-85.75, 21.5), (-84, 23.5), connectionstyle="angle3, angleA=75, angleB=-20", **kw)
    # a7 = patches.FancyArrowPatch((-85.75, 21.5), (-84, 24.5), connectionstyle="angle3, angleA=75, angleB=-40", **kw)
    # a8 = patches.FancyArrowPatch((-84, 24), (-82.25, 24), **kw)


    # plt.gca().add_patch(a4)
    # plt.gca().add_patch(a5)
    # plt.gca().add_patch(a6)
    # plt.gca().add_patch(a7)
    # plt.gca().add_patch(a8)

    # Mexico coverage area.
    # Selected points: [(-87.03751803751804, 20.53968253968254), (-86.61904761904762, 21.181818181818183), (-88.17748917748918, 24.22655122655123), (-86.85714285714286, 25.366522366522368), (-84.72871572871573, 22.87734487734488)]
    # field_lon = [-87.03751803751804, -86.61904761904762, -88.17748917748918, -86.85714285714286, -84.72871572871573,-86.43867243867244, -87.37662337662337, -87.39105339105339, -87.05916305916305]
    # field_lat = [20.53968253968254, 21.181818181818183, 24.22655122655123, 25.366522366522368, 22.87734487734488, 18.952380952380953, 18.959595959595962, 19.998556998557, 20.503607503607505]

    # # Selected points: [(-87.40548340548341, 25.84992784992785), (-88.97835497835497, 25.546897546897547), (-86.64069264069263, 21.181818181818183), (-87.3982683982684, 19.911976911976915), (-87.39105339105339, 18.873015873015873), (-86.32323232323232, 18.865800865800868), (-85.03896103896103, 23.18759018759019)]
    # field_lon = [-87.41, -88.98, -86.64, -87.40, -87.39, -86.32, -85.50, -85.50, -85.04, -87.41, -87.41]
    # field_lat = [25.85, 25.55, 21.18, 20, 18.87, 18.87, 18.87, 21.5, 23.19, 25.85, 25.85]

    # Selected points: [(-87.39105339105339, 18.851370851370852), (-85.25541125541125, 18.865800865800868), (-85.35642135642135, 21.924963924963926), (-85.03896103896103, 23.151515151515152), (-87.40548340548341, 25.80663780663781), (-88.96392496392497, 25.51803751803752), (-86.66955266955267, 21.145743145743147), (-87.39105339105339, 19.962481962481963), (-87.40548340548341, 18.851370851370852)]
    field_lon = [-87.39, -85.36, -85.24, -84.74, -84, -85.35, -85.04, -87.40, -88.96, -86.66, -87.39, -87.40, -87.39]
    field_lat = [18.85, 18.87, 19.18, 19.57, 20, 21.92, 23.15, 25.80, 25.52, 21.14, 19.96, 18.85, 18.85]
    ax.plot(field_lon, field_lat, color='purple', linewidth=4, zorder=3000, transform=ccrs.PlateCarree())

    # # Area 1  (Mexico deployment 1)
    field_lon = [-86.44, -86.44, -87.3, -87.3, -86.44]
    field_lat = [19, 20, 20, 19, 19]
    ax.fill(field_lon, field_lat, color='purple', edgecolor='black', transform=ccrs.PlateCarree(), alpha=0.6, zorder=3000)
    l1 = ax.plot(field_lon, field_lat, color='purple',  linestyle='-', linewidth=4, zorder=3000, transform=ccrs.PlateCarree(), label='Fixed')
    
    # # Area 2 (Mexico deployment 2)
    field_lon = [-86.75, -86, -85.55, -86.25, -86.75]
    field_lat = [20.75, 20.75, 21.5, 21.5, 20.75]
    ax.fill(field_lon, field_lat, color='purple', edgecolor='black', transform=ccrs.PlateCarree(), alpha=0.6, zorder=3000)
    ax.plot(field_lon, field_lat, color='purple',  linestyle='-', linewidth=4, zorder=3000, transform=ccrs.PlateCarree())

    # Selected points: [(-86.95815295815295, 19.558441558441558), (-86.32323232323232, 19.8975468975469), (-86.66955266955267, 20.53968253968254), (-86.09235209235209, 20.734487734487736), (-86.4098124098124, 21.152958152958156), (-85.91919191919192, 21.34054834054834), (-86.87878787878788, 21.7950937950938), (-86.33766233766234, 22.581529581529583), (-87.34776334776335, 22.776334776334778), (-86.83549783549783, 23.5988455988456), (-87.93939393939394, 23.83694083694084), (-87.57142857142857, 24.883116883116884), (-89.78643578643579, 25.00577200577201)]
    track_lons = [-86.96, -86.32, -86.67, -86.09, -86.41, -85.92, -85.46, -85.92, -86.88, -86.34, -87.35, -86.84, -87.94, -87.57, -89.79]
    track_lats = [19.56, 19.90, 20.54, 20.73, 21.15, 21.34, 21.37, 21.34, 21.80, 22.58, 22.78, 23.60, 23.84, 24.88, 25.01]
    ax.plot(track_lons, track_lats, color='orange', linestyle='-', linewidth=4, zorder=3000, transform=ccrs.PlateCarree())

    kw = dict(arrowstyle=style, color="orange", linewidth=4, transform=ccrs.PlateCarree(), zorder=3000)
    a4 = patches.FancyArrowPatch((-87.57, 24.88), (-89.79, 25.01), **kw)
    plt.gca().add_patch(a4)
    
    # Selected points: [(-85.29, 21.53), (-86.30, 19.75)] #arrow back to start
    # -85.457431, 21.376623
    a = (-85.46, 21.37)
    b = (-86.30, 19.75)
    a9 = patches.FancyArrowPatch(a, b, connectionstyle="angle3, angleA=70, angleB=15", **kw)
    # a9 = patches.FancyArrowPatch(a, b, connectionstyle="angle3, angleA=75, angleB=-20", **kw)
    # tail_width=0.5, head_width=8, head_length=8
    # a9 = patches.FancyArrowPatch(a, b, connectionstyle="angle3, angleA=75, angleB=-40", **kw)
    kw = dict(arrowstyle="->", color="orange", lw=4, transform=ccrs.PlateCarree(), zorder=3000, mutation_scale=20)
    a9 = patches.FancyArrowPatch(a, b, connectionstyle="arc3, rad=-0.5", **kw)
    
    # )
    plt.gca().add_patch(a9)

    # Area hfr
    # field_lon = [-86.75, -86, -85.5, -86.25, -86.75]
    # field_lat = [20.75, 20.75, 21.5, 21.5, 20.75]
    # ax.fill(field_lon, field_lat, color='red', edgecolor='black', transform=ccrs.PlateCarree(), alpha=0.6, zorder=3000)
    # ax.plot(field_lon, field_lat, color='red', linewidth=4, zorder=3000, transform=ccrs.PlateCarree())

    # US Deployment area
    field_lon = [-84.5, -84.5, -83.50, -83.50, -84.5] # -83.08369408369408, 
    field_lat = [27, 25.96, 25.96, 27, 27] # 25.958152958152958
    ax.fill(field_lon, field_lat, color='blue', edgecolor='black', transform=ccrs.PlateCarree(), alpha=0.6, zorder=3000)
    ax.plot(field_lon, field_lat, color='blue', linewidth=4, zorder=3000, transform=ccrs.PlateCarree())

    # US Coverage area
    field_lon = [-82.87, -82.89, -87.49, -88.10, -84.92, -83.5, -82.87]
    field_lat = [24.96, 27, 27.93, 26.81, 23.24, 23.5, 24.96]
    ax.plot(field_lon, field_lat, color='blue', linestyle='-', linewidth=4, zorder=3000, transform=ccrs.PlateCarree())

    # # Selected points: [(-84.08658008658008, 26.42712842712843), (-85.65945165945166, 25.424242424242426), (-84.16594516594516, 25.034632034632036), (-85.22655122655122, 24.183261183261184), (-83.98556998556998, 24.183261183261184), (-84.05050505050505, 23.468975468975472), (-83.3001443001443, 24.204906204906205), (-84.07936507936508, 26.40548340548341)]
    # track_lons = [-84.09, -85.66, -84.17, -85.23, -83.99, -84.05, -83.30, -84.08, -84.09]
    # track_lats = [26.43, 25.42, 25.03, 24.18, 24.18, 23.47, 24.20, 26.41, 26.43]
    # ax.plot(track_lons, track_lats, color='orange', linestyle='-', linewidth=4, zorder=3000, transform=ccrs.PlateCarree())

    # a5 = patches.FancyArrowPatch((-83.68, 25.27), (-84.08, 26.41),  **kw)
    # plt.gca().add_patch(a5)
    track_lons = [-84.08, -85.62, -84.08, -85.22, -83.30, -84.06, -84.07, -84.08]
    track_lats = [26.40, 25.41, 25.08, 24.16, 24.19, 23.49, 25.06, 26.40]
    ax.plot(track_lons, track_lats, color='orange', linestyle='-', linewidth=4, zorder=3000, transform=ccrs.PlateCarree())

    a5 = patches.FancyArrowPatch((-84.07, 25.06), (-84.08, 26.40),  **kw)
    plt.gca().add_patch(a5)

    # Selected points: [(-84.20202020202021, 26.513708513708515), (-86.82828282828282, 27.494949494949495), (-86.65512265512265, 26.167388167388168), (-85.77489177489177, 26.58585858585859), (-85.7027417027417, 25.575757575757578), (-84.17316017316017, 26.470418470418473)]
    track_lons = [-84.20, -86.83, -86.66, -85.77, -85.70, -84.17, -84.20]
    track_lats = [26.51, 27.49, 26.17, 26.59, 25.58, 26.47, 26.51]
    ax.plot(track_lons, track_lats, color='orange', linestyle='-', linewidth=4, zorder=3000, transform=ccrs.PlateCarree())

    a8 = patches.FancyArrowPatch((-84.20, 26.51), (-86.83, 27.49),  **kw)
    plt.gca().add_patch(a8)
    
    # # Florida
    ax.text(-82, 27.5, 'Florida', fontsize=14, transform=ccrs.PlateCarree(), zorder=3000)
    
    # # Cuba
    ax.text(-81, 22.4, 'Cuba', fontsize=14, transform=ccrs.PlateCarree(), zorder=3000)
    
    # # Mexico
    ax.text(-89.5, 19, 'Mexico', fontsize=14, transform=ccrs.PlateCarree(), zorder=3000)
    
    ax.text(-89.9, 21, 'Yucatan/Quintana Roo', fontsize=13, transform=ccrs.PlateCarree(), zorder=3000)


    # Add loop current contour from WHO Group
    fname = '/Users/mikesmith/Downloads/fronts/2023-06-12_fronts.mat'
    data = loadmat(fname)
 
    fronts = []
    for item in data['BZ_all'][0]:
        loop_y = item['y'].T
        loop_x = item['x'].T

        hf = ax.plot(loop_x, loop_y,
                    #  linestyle=item['LineStyle'][0],
                    linestyle = '--',
                     color='black',
                     linewidth=3, 
                     transform=ccrs.PlateCarree(), 
                     zorder=120
                     )
        fronts.append(hf)

        # Add arrows
        start_lon = item['bx'].T
        start_lat = item['by'].T
        end_lon = item['tx'].T
        end_lat = item['ty'].T

        for count, _ in enumerate(start_lon):
            ax.arrow(
                start_lon[count][0],
                start_lat[count][0],
                end_lon[count][0]-start_lon[count][0],
                end_lat[count][0]-start_lat[count][0],
                linewidth=0, 
                head_width=0.1,
                shape='full', 
                fc='black', 
                ec='black',
                transform=ccrs.PlateCarree(),
                zorder=130,
                )
    fronts.reverse()
    url = 'https://gis.charttools.noaa.gov/arcgis/rest/services/MarineChart_Services/NOAACharts/MapServer/WMTS'
    w = ax.add_wmts(wmts=url, layer_name='MarineChart_Services_NOAACharts')
    # ax.legend([a1, l1[0], a6], ['Fixed', 'Fixed', 'Expected'], loc='upper left', title='Glider Tracks')
    legend_h = []
    import matplotlib.lines as mlines
    # legend_h.append(mlines.Line2D([], [], linestyle='-', color='red', linewidth=6))
    # legend_h.append(mlines.Line2D([], [], linestyle='-', color='maroon', linewidth=6))
    # legend_h.append(mlines.Line2D([], [], linestyle='-', color='limegreen', linewidth=6))
    # legend_h.append(mlines.Line2D([], [], linestyle='-', color='magenta', linewidth=6))

    # ax.legend(legend_h, ['HFR/ROCIS Area', 'Yucatan Inflow', 'Yucatan Outflow', "Deployment Location"], loc='lower right', title='Glider Tracks', title_fontproperties={'weight':'bold'}).set_zorder(10000)
    # plt.figtext(0.25, 0.01, 'Fixed tracks will be followed as shown.\nExpected tracks will approximately follow tracks as shown but may be affected by currents in unpredictable way.', ha="left", fontsize=9, fontstyle='italic')

    # Use ginput to select points (2 in this case)
    # points = plt.ginput(n=20, timeout=0)  # You can change n to the number of points you want to select

    # Print the selected points
    # print("Selected points:", points)
    
    fig.savefig(save_file, dpi=150, bbox_inches='tight', pad_inches=0.1)
    _register(save_file)

    plt.close()
 
def remove_quiver_handles(ax):
    for art in ax.get_children():
        if isinstance(art, matplotlib.patches.FancyArrowPatch):
            art.remove()


def _load_gulf_stream_wall_lines(day):
    """Digitized Gulf Stream north wall lines for a calendar day ('YYYY-MM-DD'),
    or None if nothing is available. MongoDB (the store of record) is tried
    first, falling back to the digitizer's on-disk GeoJSON working copies —
    see ioos_model_comparisons/fronts/store.py."""
    try:
        from ioos_model_comparisons.fronts.store import fetch_wall_lines_for_day
        lines, _stamp = fetch_wall_lines_for_day(day)
        if lines:
            return lines
    except Exception as e:
        print(f"WARNING: Gulf Stream wall lookup (MongoDB) failed for {day}: {e}")
    try:
        from ioos_model_comparisons.fronts import DEFAULT_OUTPUT_DIR
        from ioos_model_comparisons.fronts.digitizer import read_front
        matches = sorted(DEFAULT_OUTPUT_DIR.glob(
            f"gulf_stream_north_wall_{day.replace('-', '')}T*.geojson"))
        if matches:
            parts, _props = read_front(matches[-1])
            return parts.get('wall') or None
    except Exception as e:
        print(f"WARNING: Gulf Stream wall lookup (file) failed for {day}: {e}")
    return None


def _save_isotherm_lines(region, valid_time, model_name, contour_set, level=15, ref_depth=200):
    """Persist a model's isotherm contour to MongoDB, using the same
    versioned line storage as the digitized Gulf Stream wall (see
    ioos_model_comparisons/fronts/store.py) so both live in one place.

    One region tag per (map region, model) pair -- e.g.
    "mid_atlantic_bight_cmems_isotherm15c_200m" -- so different models'
    isotherms for the same timestamp are separate documents rather than
    colliding as competing "versions" of one document."""
    try:
        segs = contour_set.allsegs[0]  # only one level was ever requested
        lines = [np.asarray(s, float) for s in segs if len(s) >= 2]
        if not lines:
            return

        from ioos_model_comparisons.fronts import store
        geometry = store.lines_to_geometry(lines)
        if geometry is None:
            return

        stamp = pd.Timestamp(valid_time).strftime('%Y%m%dT%H%M')
        model_slug = str(model_name).lower().replace(' ', '_')
        region_tag = f"{region['folder']}_{model_slug}_isotherm{level}c_{ref_depth}m"
        store.save_wall_version(
            stamp, geometry,
            {"model": model_name, "level_c": level, "ref_depth_m": ref_depth,
             "region_name": region['name']},
            region=region_tag, origin="auto", resolution="full", source=model_name,
        )
    except Exception as e:
        print(f"WARNING: could not save {model_name} isotherm to MongoDB: {e}")


def plot_model_region_comparison(ds1, ds2, region,
                                       bathy=None,
                                       argo=None,
                                       gliders=None,
                                       currents=None,
                                       eez=False,
                                       cols=6,
                                       transform=dict(map=proj['map'],
                                                      data=proj['data']
                                                      ),
                                       path_save=os.getcwd(),
                                       figsize=(14,8),
                                       dpi=150,
                                       colorbar=True,
                                       overwrite=False,
                                       legend=True,
                                       hurricanes=False,
                                       highlight=None,
                                       fixed_layout=False,
                                       ):
    """
    highlight: optional list of dicts, each {'depth', 'lon', 'lat', 'color',
    'radius_pt', 'label'} — draws a hollow circle at (lon, lat) on both panels
    for every entry whose 'depth' matches the depth being plotted. Used to
    call out a specific platform/feature (e.g. a glider sampling a cold
    patch) without affecting the other depths in the same region.

    fixed_layout: when True, pin the two map axes, the colorbar and the
    legend to hardcoded position fractions instead of letting matplotlib's
    "constrained" layout engine reflow them. By default the engine resizes
    everything based on that call's own content (mainly how many Argo/glider
    entries are in the legend), so the same region/depth/comparison can
    render the map panels at a visibly different size from one timestamp to
    the next — fine for one-off plots, but distracting when several
    timestamps are flipped through back-to-back (e.g. in a slide deck).
    The fixed fractions below were captured from a representative render
    (mexico_pacific, figsize (12, 8)) and are figsize-relative, so they hold
    up across regions that share that figsize; a region with a very
    differently shaped figsize may need its own set.
    """

    # Convert ds.time value to a normal datetime
    time = pd.to_datetime(ds1.time.data)
    time1 = time
    time2 = pd.to_datetime(ds2.time.data)
    extent = region['extent']

    # Formatter for time
    tstr_title = time.strftime('%Y-%m-%d %H:%M:%S')
    tstr_folder = time.strftime('%Y-%m-%dT%H%M%SZ')
    year = time.strftime("%Y")
    month = time.strftime("%m")

    # Create subdirectory for region
    # region_file_str = ('_').join(region_name.lower().split(' '))
    # path_save_region = path_save / region['folder']
    
    # # Create a map figure and serialize it if one doesn't already exist
    # region_name = "_".join(region["name"].split(' ')).lower()
    # mdir = path_save / "mapfigs"
    # os.makedirs(mdir, exist_ok=True)
    # sfig = mdir / f"{region_name}_fig.pkl"

    # if not sfig.exists():
    # Create figure

    grid = """
    RG
    LL
    """

    fig, _ = plt.subplot_mosaic(
        grid,
        figsize=figsize,
        layout="constrained",
        subplot_kw={
            'projection': transform['map']
            },
        gridspec_kw={
            "height_ratios": [4, 1],
            },
        )
    axs = fig.axes
    ax1 = axs[0] # Model 1
    ax2 = axs[1] # Model 2
    ax3 = axs[2] # Legend for argo/gliders

    # See fixed_layout's docstring note above for why this exists. Disabling
    # the layout engine and pinning positions up front (before any
    # content-dependent sizing happens) means every call renders identically
    # regardless of that day's Argo/glider count. The colorbar normally
    # steals space from ax1/ax2 via fig.colorbar(ax=axs[:2], ...)'s own
    # auto-layout, which would undo this, so it gets its own fixed cax here
    # instead — see the two fixed_layout branches below.
    cb_ax = None
    if fixed_layout:
        fig.set_layout_engine('none')
        ax1.set_position([0.0513, 0.3549, 0.4338, 0.4989])
        ax2.set_position([0.5148, 0.3549, 0.4338, 0.4989])
        ax3.set_position([0.4491, 0.0052, 0.1019, 0.1307])
        cb_ax = fig.add_axes([0.1125, 0.2249, 0.7750, 0.0160])

    # Plot transect line on each map
    point1 = (-87, 23)
    point2 = (-83, 25)
    # ax1.plot([point1[0], point2[0]], [point1[1], point2[1]], color='red', linewidth=2, transform=ccrs.PlateCarree(), zorder=100)
    # ax2.plot([point1[0], point2[0]], [point1[1], point2[1]], color='red', linewidth=2, transform=ccrs.PlateCarree(), zorder=100)

    # Set map extent
    ax1.set_extent(extent)
    ax2.set_extent(extent)

    # Make the map pretty
    add_features(ax1)# zorder=0)
    add_features(ax2)# zorder=0)

    # Add bathymetry lines
    if bathy:
        try:
            add_bathymetry(ax1,
                            bathy.longitude.values,
                            bathy.latitude.values,
                            bathy.z.values,
                            levels=(-1000, -100),
                            zorder=1.5)
            add_bathymetry(ax2,
                            bathy.longitude.values, 
                            bathy.latitude.values, 
                            bathy.z.values,
                            levels=(-1000, -100),
                            zorder=1.5)
        except ValueError:
            print("Bathymetry deeper than specified levels.")

    # Add ticks
    add_ticks(ax1, extent, label_left=True)
    add_ticks(ax2, extent, label_left=False, label_right=True)

    # If 'mexico_pacific' or 'hawaii' in region['name']
    if 'Eastern Pacific - Mexico' in region['name'] or 'Hawaii' in region['name']:
        for ax in [ax1, ax2]:
            for label in ax.get_xticklabels():
                label.set_rotation(45)   # or whatever angle you want

    #             with open(sfig, 'wb') as file:
    #                 pickle.dump(fig, file)
    # else:
    #     with open(sfig, "rb") as file:
    #         fig = pickle.load(file)
    #         axs = fig.axes
    #         ax1 = axs[0]
    #         ax2 = axs[1]
    #         ax3 = axs[2]

    # Plot gliders and argo floats
    rargs = {}
    rargs['argo'] = argo
    rargs['gliders'] = gliders
    rargs['transform'] = transform['data']  
    plot_regional_assets(ax1, **rargs)
    plot_regional_assets(ax2, **rargs)

    # Add Guam/Palau markers
    if region['name'] == 'Guam':
        add_location_markers([ax1, ax2])

    # Label the subplots
    ax1.set_title(f"{ds1.model} - {time1}", fontsize=16, fontweight="bold")
    ax2.set_title(f"{ds2.model} - {time2}", fontsize=16, fontweight="bold")
    txt = fig.suptitle("", fontsize=22, fontweight="bold")

    # Deal with the third axes
    h, l = ax1.get_legend_handles_labels()  # get labels and handles from ax1
    if (len(h) > 0) & (len(l) > 0):

        # Add handles to legend
        legend = ax3.legend(h, l, ncol=cols, loc='center', fontsize=8)

        # Add title to legend
        t0 = []
        if isinstance(argo, pd.DataFrame):
            if not argo.empty:
                t0.append(argo.index.min()[1])

        if isinstance(gliders, pd.DataFrame):
            if not gliders.empty:
                t0.append(gliders.index.min()[1])

        if len(t0) > 0:
            t0 = min(t0).strftime('%Y-%m-%d %H:00:00')
        else:
            t0 = None
        legstr = f'Glider/Argo Search Window: {t0} to {str(time)}'
        ax3.set_title(legstr, loc="center", fontsize=9, fontweight="bold", style='italic')
        legend._legend_box.sep = 1
        # plt.figtext(0.5, 0.001, legstr, ha="center", fontsize=10, fontweight='bold')
    ax3.set_axis_off()

    # if hurricanes:
    #     if type(hurricanes) == bool:
    #         # Realtime hurricane plotting
    #         plot_hurricane_track(ax1, time, basin, storm_id="AL142024")
    #         plot_hurricane_track(ax2, time, basin, storm_id="AL142024")
    #     else:
    #         # Single hurricane plotting
    #         plot_hurricane_track(ax1, time, basin, storm_id=hurricanes)
    #         plot_hurricane_track(ax2, time, basin, storm_id=hurricanes)
    # plot_hurricane_track(ax1, time, basin, storm_id="AL092024")
    # plot_hurricane_track(ax2, time, basin, storm_id="AL092024")
    # plot_hurricane_track(ax1, time, basin, storm_id="AL142024", linecolor='lime')
    # plot_hurricane_track(ax2, time, basin, storm_id="AL142024", linecolor='lime')

    # Iterate through the variables to be plotted for each region. 
    # This dict contains information on what variables and depths to plot. 
    for k, v in region["variables"].items():
        # Create subdirectory for variable under region directory
        var_str = ' '.join(k.split('_')).title()

        for item in v:
            print(f"Plotting {k} @ {item['depth']}")
            depth = item['depth']

            try:
                rsub = ds1[k].sel(depth=depth, method='nearest')
                rsub200 = ds1[k].sel(depth=200, method='nearest')
                gsub = ds2[k].sel(depth=depth, method='nearest')
                # FMRC datasets (e.g. ESPC) sometimes expose a secondary time
                # dimension (time1, time2, …) even after the primary time has
                # been selected.  Collapse any remaining time-like dimensions
                # so that squeeze() produces a 2-D (lat × lon) array.
                for _tdim in [d for d in gsub.dims if 'time' in d.lower()]:
                    gsub = gsub.isel({_tdim: 0})
            except Exception as _e:
                print(f"ERROR: Could not select {k} @ {depth}m: {_e}")
                continue

            # Create subdirectory for depth under variable subdirectory
            save_dir_final = path_save / f"{k}_{depth}m" / time.strftime('%Y/%m')
            os.makedirs(save_dir_final, exist_ok=True)

            # Create a file name to save the plot as
            # sname = f'{ds1.model}_vs_{ds2.model}_{k}-{time.strftime("%Y-%m-%dT%H%M%SZ")}'
            sname = f'{"-".join(region["folder"].split("_"))}_{time.strftime("%Y-%m-%dT%H%M%SZ")}_{k}-{depth}m_{ds1.model.lower()}-vs-{ds2.model.lower()}'
            save_file = save_dir_final / f"{sname}.png"

            if save_file.is_file():
                if not overwrite:
                    print(f"{save_file} exists. Overwrite: False. Skipping.")
                    continue
                else:
                    print(f"{save_file} exists. Overwrite: True. Replotting.")
                    
            # Add the super title (title for both subplots)
            txt.set_text(f"{var_str} ({depth} m)\n")

            # Create dictionary for variable argument inputs for contourf
            vargs = {}
            vargs['transform'] = transform['data']
            vargs['transform_first'] = True
            vargs['cmap'] = cmaps(ds1[k].name)
            vargs['extend'] = "both"

            if 'limits' in item:
                vargs['vmin'] = item['limits'][0]
                vargs['vmax'] = item['limits'][1]
                vargs['levels'] = np.arange(vargs['vmin'], vargs['vmax'], item['limits'][2])
        
            # Filled contour for each model variable
            if (rsub['lon'].ndim == 1) & rsub['lat'].ndim == 1:
                rlons, rlats = np.meshgrid(rsub['lon'], rsub['lat'])
            else:
                rlons = rsub['lon']
                rlats = rsub['lat']
            h1 = ax1.contourf(rlons, rlats, rsub.squeeze(), **vargs)

            # Check if ndims are 1, transform_first requires 2d array
            if (gsub['lon'].ndim == 1) & gsub['lat'].ndim == 1:
                glons, glats = np.meshgrid(gsub['lon'], gsub['lat'])
            else:
                glons = gsub['lon']
                glats = gsub['lat']
            h2 = ax2.contourf(glons, glats, gsub.squeeze(), **vargs)

            # Call out a specific platform/feature (e.g. a glider sampling a
            # cold patch) with a hollow circle on both panels, only at the
            # depth(s) it's registered for.
            if highlight:
                for hl in highlight:
                    if hl.get('depth') != depth:
                        continue
                    for _ax in (ax1, ax2):
                        _ax.plot(hl['lon'], hl['lat'], 'o',
                                 ms=hl.get('radius_pt', 28),
                                 mfc='none',
                                 mec=hl.get('color', 'yellow'),
                                 mew=3,
                                 transform=transform['data'],
                                 zorder=10000)
                    if hl.get('label'):
                        _x1, _y1 = ax1.projection.transform_point(hl['lon'], hl['lat'], transform['data'])
                        _x2, _y2 = ax1.transData.transform((_x1, _y1))
                        _x3, _y3 = ax1.transAxes.inverted().transform((_x2, _y2))
                        ax1.text(_x3, _y3 - 0.05, hl['label'], transform=ax1.transAxes,
                                 ha='center', va='top', fontsize=11, fontweight='bold',
                                 color=hl.get('color', 'yellow'),
                                 path_effects=[patheffects.Stroke(linewidth=2, foreground='black'), patheffects.Normal()],
                                 zorder=10001, clip_on=True)

            # At the surface in MAB, overlay each model's own 15°C isotherm at
            # 200m (a proxy for the Gulf Stream north wall) plus the
            # hand-digitized wall (from the GOES-19 SST digitizer).
            _iso_leg = None
            if region['name'] == 'Mid Atlantic Bight' and k == 'temperature' and depth == 0:
                _legend_h = list(h)
                _legend_l = list(l)

                # One legend entry covers both panels -- which model it is is
                # already implied by that panel's title (ds1.model/ds2.model).
                _cs1 = ax1.contour(rlons, rlats, rsub200.squeeze(), levels=[15], colors='red', transform=transform['data'], zorder=10000)
                _legend_h.append(mlines.Line2D([], [], color='red', linewidth=1.5))
                _legend_l.append('15°C Isotherm (200m)')
                _save_isotherm_lines(region, time, ds1.model, _cs1)

                try:
                    gsub200 = ds2[k].sel(depth=200, method='nearest')
                    for _tdim in [d for d in gsub200.dims if 'time' in d.lower()]:
                        gsub200 = gsub200.isel({_tdim: 0})
                    _cs2 = ax2.contour(glons, glats, gsub200.squeeze(), levels=[15], colors='red', transform=transform['data'], zorder=10000)
                    _save_isotherm_lines(region, time, ds2.model, _cs2)
                except Exception as _e:
                    print(f"WARNING: Could not compute {ds2.model} 200m isotherm: {_e}")

                _wall_lines = _load_gulf_stream_wall_lines(time.strftime('%Y-%m-%d'))
                if _wall_lines:
                    for _wl in _wall_lines:
                        ax1.plot(_wl[:, 0], _wl[:, 1], color='black', linewidth=2, transform=transform['data'], zorder=10001)
                        ax2.plot(_wl[:, 0], _wl[:, 1], color='black', linewidth=2, transform=transform['data'], zorder=10001)
                    _legend_h.append(mlines.Line2D([], [], color='black', linewidth=2))
                    _legend_l.append('Digitized Gulf Stream N. Wall (GOES SST)')

                _iso_leg = ax3.legend(_legend_h, _legend_l, ncol=cols, loc='center', fontsize=8)
                _iso_leg._legend_box.sep = 1

            if colorbar:
                if fixed_layout:
                    cb_ax.clear()
                    cb = fig.colorbar(h1, cax=cb_ax, orientation="horizontal")
                else:
                    cb = fig.colorbar(h1, ax=axs[:2], orientation="horizontal", shrink=.95, aspect=80)#, shrink=0.7, aspect=20*0.7)
                cb.ax.tick_params(labelsize=12)
                cb.set_label(f'{k.title()} ({rsub.units})', fontsize=12, fontweight="bold")

            # Add EEZ
            if eez:
                eez1 = map_add_eez(ax1, zorder=10)
                eez2 = map_add_eez(ax2, zorder=10)

            # points = [(-75.22321918204588, 35.06592247775561), (-74.45437209443314, 35.612148199326924), (-74.35516601861214, 35.81056035096893), (-74.13195234801489, 35.95936946470042), (-73.83433412055189, 36.083377059476675), (-73.56151741204414, 36.157781616342426), (-72.7926703244314, 36.75301807126843), (-72.71826576756564, 37.025834779776176), (-72.84227336234188, 37.29865148828392), (-72.5942581727894, 37.472262120970676), (-72.32144146428163, 37.64587275365743), (-72.17263235055013, 37.819483386344174), (-71.8998156420424, 38.04269705694143), (-71.47818981980313, 38.16670465171768), (-71.18057159234013, 38.19150617067293), (-70.9077548838324, 38.19150617067293), (-70.53573209950363, 38.09230009485193), (-70.16370931517488, 37.96829250007568), (-69.84128956875665, 37.844284905299425), (-69.41966374651739, 37.79468186738893), (-69.02283944323338, 37.79468186738893), (-68.72522121577039, 37.869086424254675), (-68.27879387457588, 37.918689462165176), (-67.78276349547087, 37.893887943209926), (-67.26193159741064, 37.918689462165176), (-66.81550425621612, 37.96829250007568), (-66.29467235815588, 38.09230009485193), (-65.94745109278239, 38.19150617067293), (-65.69943590322987, 38.38991832231493), (-65.57542830845362, 38.53872743604643), (-65.27781008099063, 38.61313199291218), (-65.10419944830386, 38.73713958768843), (-64.98019185352763, 38.811544144554176), (-64.73217666397514, 38.93555173933043), (-63.83932198158612, 40.27483376291393), (-63.41769615934688, 40.250032243958685), (-62.97126881815237, 40.00201705440618), (-62.50003995800262, 39.62999427007743), (-62.10321565471863, 39.233169966793426), (-61.68158983247937, 38.93555173933043), (-61.35917008606111, 38.761941106643675), (-61.03675033964288, 38.712338068733175), (-60.78873515009036, 38.73713958768843), (-60.639926036358865, 38.78674262559893), (-60.59032299844838, 39.00995629619618), (-60.639926036358865, 39.08436085306193), (-61.061551858598115, 39.33237604261443), (-61.45837616188213, 39.48118515634593), (-61.904803503076614, 39.50598667530118), (-62.351230844271115, 39.70439882694318), (-62.54964299591313, 39.87800945962993), (-62.67365059068936, 40.02681857336143), (-62.822459704420865, 40.250032243958685), (-62.82245970442088, 40.32443680082443), (-62.92166578024187, 40.49804743351118), (-62.822459704420865, 40.74606262306368), (-62.62404755277888, 41.01887933157143), (-62.326429325315864, 41.24209300216869), (-62.028811097852866, 41.31649755903443), (-61.63198679456888, 41.465306672765934), (-61.33436856710586, 41.465306672765934), (-61.086353377553365, 41.26689452112393), (-60.813536669045625, 41.01887933157143), (-60.44151388471686, 40.57245199037693), (-60.06949110038811, 40.10122313022718), (-59.72226983501463, 39.75400186485368), (-59.15183489904386, 39.62999427007743), (-58.755010595759856, 39.53078819425643), (-58.234178697699626, 39.60519275112218), (-58.23417869769961, 39.60519275112218), (-57.71334679963936, 39.60519275112218), (-57.34132401531062, 39.60519275112218), (-57.018904268892356, 39.729200345898434), (-56.994102749937106, 40.10122313022718), (-57.06850730680287, 40.34923831977968), (-57.49013312904211, 40.52284895246643), (-57.93656047023661, 40.721261104108436), (-58.085369583968124, 40.89487173679518), (-58.283781735610106, 41.21729148321343), (-58.35818629247586, 41.490108191721184), (-58.35818629247587, 41.63891730545268), (-58.333384773520606, 41.86213097604993), (-58.13497262187861, 41.961337051870935), (-57.83735439441562, 41.961337051870935), (-57.46533161008686, 42.010940089781435), (-57.06850730680286, 41.83732945709468), (-56.795690598295124, 41.614115786497436), (-56.448469332921604, 41.39090211590018), (-56.101248067548106, 41.192489964258186), (-55.828431359040366, 40.99407781261618)]
            # lons = [point[0] for point in points]
            # lats = [point[1] for point in points]
            
            # ax1.plot(lons, lats, color='red', transform=transform['data'], zorder=1000)
            # ax2.plot(lons, lats, color='red', transform=transform['data'], zorder=1000)
    
            fig.savefig(save_dir_final / sname, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
            _register(save_dir_final / sname)

            # Restore ax3 legend after MAB isotherm legend was added
            if _iso_leg is not None:
                try:
                    _iso_leg.remove()
                except Exception:
                    pass
                if (len(h) > 0) & (len(l) > 0):
                    _restored = ax3.legend(h, l, ncol=cols, loc='center', fontsize=8)
                    _restored._legend_box.sep = 1
                else:
                    ax3.legend_ = None

            # Add currents as overlays over variable plots
            # if currents['bool']:
            #     quiver_dir = save_dir_final / "currents_overlay"
            #     os.makedirs(quiver_dir, exist_ok=True)

            #     coarsen = currents['coarsen']
            #     q1 = map_add_currents(ax1, rsub, coarsen=coarsen['rtofs'], **currents['kwargs'])
            #     q2 = map_add_currents(ax2, gsub, coarsen=coarsen["gofs"], **currents['kwargs'])

            #     if eez:
            #         eez1._kwargs['edgecolor']= 'white'
            #         eez2._kwargs['edgecolor']= 'white'

            #     fig.savefig(quiver_dir / sname, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
            #     # export_fig(quiver_dir, f"{sname}.png", dpi=dpy)

            #     # Remove quiver handles from each axes
            #     q1.lines.remove(), q2.lines.remove()
            #     remove_quiver_handles(ax1), remove_quiver_handles(ax2)

            # Remove handles so we can reuse figure
            # Delete contour handles
            try:
                h1.remove() # axes 1
                h2.remove() # axes 2
            except Exception:
                pass

            if colorbar:
                if fixed_layout:
                    cb_ax.clear()
                else:
                    try:
                        cb.remove()
                    except Exception:
                        pass

            if eez:
                try:
                    eez1.remove()
                    eez2.remove()
                except Exception:
                    pass

    plt.close()

def plot_model_region_comparison_wmo(ds1, ds2, region,
                                       bathy=None,
                                       argo=None,
                                       gliders=None,
                                       currents=None,
                                       eez=False,
                                       cols=6,
                                       transform=dict(map=proj['map'], 
                                                      data=proj['data']
                                                      ),
                                       path_save=os.getcwd(),
                                       figsize=(14,8),
                                       dpi=150,
                                       colorbar=True,
                                       overwrite=False,
                                       legend=True,
                                       hurricanes=False,
                                       ):

    # Convert ds.time value to a normal datetime
    time = pd.to_datetime(ds1.time.data)
    time1 = time
    time2 = pd.to_datetime(ds2.time.data)
    extent = region['extent']

    # Formatter for time
    tstr_title = time.strftime('%Y-%m-%d %H:%M:%S')
    tstr_folder = time.strftime('%Y-%m-%dT%H%M%SZ')
    year = time.strftime("%Y")
    month = time.strftime("%m")

    # Create subdirectory for region
    # region_file_str = ('_').join(region_name.lower().split(' '))
    # path_save_region = path_save / region['folder']
    
    # # Create a map figure and serialize it if one doesn't already exist
    # region_name = "_".join(region["name"].split(' ')).lower()
    # mdir = path_save / "mapfigs"
    # os.makedirs(mdir, exist_ok=True)
    # sfig = mdir / f"{region_name}_fig.pkl"

    # if not sfig.exists():
    # Create figure

    grid = """
    RG
    LL
    """

    fig, _ = plt.subplot_mosaic(
        grid,
        figsize=figsize,
        layout="constrained",
        subplot_kw={
            'projection': ccrs.Mercator(central_longitude=180)
            },
        gridspec_kw={
            # set the height ratios between the rows
            "height_ratios": [4, 1],
            # set the width ratios between the columns
            # # "width_ratios": [1],
            },
        )
    axs = fig.axes
    ax1 = axs[0] # Model 1
    ax2 = axs[1] # Model 2
    ax3 = axs[2] # Legend for argo/gliders

    # Plot transect line on each map
    point1 = (-87, 23)
    point2 = (-83, 25)
    # ax1.plot([point1[0], point2[0]], [point1[1], point2[1]], color='red', linewidth=2, transform=ccrs.PlateCarree(), zorder=100)
    # ax2.plot([point1[0], point2[0]], [point1[1], point2[1]], color='red', linewidth=2, transform=ccrs.PlateCarree(), zorder=100)

    # Set map extent
    ax1.set_extent(extent)
    ax2.set_extent(extent)
          
    # Make the map pretty
    add_features(ax1)# zorder=0)
    add_features(ax2)# zorder=0)

    # Add bathymetry lines
    if bathy:
        try:
            add_bathymetry(ax1,
                            bathy.longitude.values, 
                            bathy.latitude.values, 
                            bathy.z.values,
                            levels=(-1000, -100),
                            zorder=1.5)
            add_bathymetry(ax2,
                            bathy.longitude.values, 
                            bathy.latitude.values, 
                            bathy.z.values,
                            levels=(-1000, -100),
                            zorder=1.5)
        except ValueError:
            print("Bathymetry deeper than specified levels.")

    # Add ticks
    add_ticks(ax1, extent, label_left=True)
    add_ticks(ax2, extent, label_left=False, label_right=True)

    # If 'mexico_pacific' or 'hawaii' in region['name']
    if 'Eastern Pacific - Mexico' in region['name'] or 'Hawaii' in region['name']:
        for ax in [ax1, ax2]:
            for label in ax.get_xticklabels():
                label.set_rotation(45)   # or whatever angle you want

    #             with open(sfig, 'wb') as file:
    #                 pickle.dump(fig, file)
    # else:
    #     with open(sfig, "rb") as file:
    #         fig = pickle.load(file)
    #         axs = fig.axes
    #         ax1 = axs[0]
    #         ax2 = axs[1]
    #         ax3 = axs[2]

    # Plot gliders and argo floats
    rargs = {}
    rargs['argo'] = argo
    rargs['gliders'] = gliders
    rargs['transform'] = transform['data']  
    plot_regional_assets(ax1, **rargs)
    plot_regional_assets(ax2, **rargs)

    # Label the subplots
    ax1.set_title(f"{ds1.model} - {time1}", fontsize=16, fontweight="bold")
    ax2.set_title(f"{ds2.model} - {time2}", fontsize=16, fontweight="bold")
    txt = fig.suptitle("", fontsize=22, fontweight="bold")

    # Deal with the third axes
    h, l = ax1.get_legend_handles_labels()  # get labels and handles from ax1
    if (len(h) > 0) & (len(l) > 0):

        # Add handles to legend
        legend = ax3.legend(h, l, ncol=cols, loc='center', fontsize=8)

        # Add title to legend
        t0 = []
        if isinstance(argo, pd.DataFrame):
            if not argo.empty:
                t0.append(argo.index.min()[1])

        if isinstance(gliders, pd.DataFrame):
            if not gliders.empty:
                t0.append(gliders.index.min()[1])

        if len(t0) > 0:
            t0 = min(t0).strftime('%Y-%m-%d %H:00:00')
        else:
            t0 = None
        legstr = f'Glider/Argo Search Window: {t0} to {str(time)}'
        ax3.set_title(legstr, loc="center", fontsize=9, fontweight="bold", style='italic')
        legend._legend_box.sep = 1
        # plt.figtext(0.5, 0.001, legstr, ha="center", fontsize=10, fontweight='bold')
    ax3.set_axis_off()

    # Iterate through the variables to be plotted for each region. 
    # This dict contains information on what variables and depths to plot. 
    for k, v in region["variables"].items():
        # Create subdirectory for variable under region directory
        var_str = ' '.join(k.split('_')).title()

        for item in v:
            print(f"Plotting {k} @ {item['depth']}")
            depth = item['depth']
            rsub = ds1[k].sel(depth=depth, method='nearest')
            rsub200 = ds1[k].sel(depth=200, method='nearest')
            gsub = ds2[k].sel(depth=depth, method='nearest')
            
            # Create subdirectory for depth under variable subdirectory
            save_dir_final = path_save / f"{k}_{depth}m" / time.strftime('%Y/%m')
            os.makedirs(save_dir_final, exist_ok=True)

            # Create a file name to save the plot as
            # sname = f'{ds1.model}_vs_{ds2.model}_{k}-{time.strftime("%Y-%m-%dT%H%M%SZ")}'
            sname = f'{"-".join(region["folder"].split("_"))}_{time.strftime("%Y-%m-%dT%H%M%SZ")}_{k}-{depth}m_{ds1.model.lower()}-vs-{ds2.model.lower()}'
            save_file = save_dir_final / f"{sname}.png"

            if save_file.is_file():
                if not overwrite:
                    print(f"{save_file} exists. Overwrite: False. Skipping.")
                    continue
                else:
                    print(f"{save_file} exists. Overwrite: True. Replotting.")
                    
            # Add the super title (title for both subplots)
            txt.set_text(f"{var_str} ({depth} m)\n")

            # Create dictionary for variable argument inputs for contourf
            vargs = {}
            vargs['transform'] = transform['data']
            vargs['transform_first'] = True
            vargs['cmap'] = cmaps(ds1[k].name)
            vargs['extend'] = "both"

            if 'limits' in item:
                vargs['vmin'] = item['limits'][0]
                vargs['vmax'] = item['limits'][1]
                vargs['levels'] = np.arange(vargs['vmin'], vargs['vmax'], item['limits'][2])
        
            # Filled contour for each model variable
            if (rsub['lon'].ndim == 1) & rsub['lat'].ndim == 1:
                rlons, rlats = np.meshgrid(rsub['lon'], rsub['lat'])
            else:
                rlons = rsub['lon']
                rlats = rsub['lat']
            h1 = ax1.contourf(rlons, rlats, rsub.squeeze(), **vargs)

            # Check if ndims are 1, transform_first requires 2d array
            if (gsub['lon'].ndim == 1) & gsub['lat'].ndim == 1:
                glons, glats = np.meshgrid(gsub['lon'], gsub['lat'])
            else:
                glons = gsub['lon']
                glats = gsub['lat']
            h2 = ax2.contourf(glons, glats, gsub.squeeze(), **vargs)

            if colorbar:
                cb = fig.colorbar(h1, ax=axs[:2], orientation="horizontal", shrink=.95, aspect=80)#, shrink=0.7, aspect=20*0.7)
                cb.ax.tick_params(labelsize=12)
                cb.set_label(f'{k.title()} ({rsub.units})', fontsize=12, fontweight="bold")

            # Add EEZ
            if eez:
                eez1 = map_add_eez(ax1, zorder=10)
                eez2 = map_add_eez(ax2, zorder=10)

            # points = [(-75.22321918204588, 35.06592247775561), (-74.45437209443314, 35.612148199326924), (-74.35516601861214, 35.81056035096893), (-74.13195234801489, 35.95936946470042), (-73.83433412055189, 36.083377059476675), (-73.56151741204414, 36.157781616342426), (-72.7926703244314, 36.75301807126843), (-72.71826576756564, 37.025834779776176), (-72.84227336234188, 37.29865148828392), (-72.5942581727894, 37.472262120970676), (-72.32144146428163, 37.64587275365743), (-72.17263235055013, 37.819483386344174), (-71.8998156420424, 38.04269705694143), (-71.47818981980313, 38.16670465171768), (-71.18057159234013, 38.19150617067293), (-70.9077548838324, 38.19150617067293), (-70.53573209950363, 38.09230009485193), (-70.16370931517488, 37.96829250007568), (-69.84128956875665, 37.844284905299425), (-69.41966374651739, 37.79468186738893), (-69.02283944323338, 37.79468186738893), (-68.72522121577039, 37.869086424254675), (-68.27879387457588, 37.918689462165176), (-67.78276349547087, 37.893887943209926), (-67.26193159741064, 37.918689462165176), (-66.81550425621612, 37.96829250007568), (-66.29467235815588, 38.09230009485193), (-65.94745109278239, 38.19150617067293), (-65.69943590322987, 38.38991832231493), (-65.57542830845362, 38.53872743604643), (-65.27781008099063, 38.61313199291218), (-65.10419944830386, 38.73713958768843), (-64.98019185352763, 38.811544144554176), (-64.73217666397514, 38.93555173933043), (-63.83932198158612, 40.27483376291393), (-63.41769615934688, 40.250032243958685), (-62.97126881815237, 40.00201705440618), (-62.50003995800262, 39.62999427007743), (-62.10321565471863, 39.233169966793426), (-61.68158983247937, 38.93555173933043), (-61.35917008606111, 38.761941106643675), (-61.03675033964288, 38.712338068733175), (-60.78873515009036, 38.73713958768843), (-60.639926036358865, 38.78674262559893), (-60.59032299844838, 39.00995629619618), (-60.639926036358865, 39.08436085306193), (-61.061551858598115, 39.33237604261443), (-61.45837616188213, 39.48118515634593), (-61.904803503076614, 39.50598667530118), (-62.351230844271115, 39.70439882694318), (-62.54964299591313, 39.87800945962993), (-62.67365059068936, 40.02681857336143), (-62.822459704420865, 40.250032243958685), (-62.82245970442088, 40.32443680082443), (-62.92166578024187, 40.49804743351118), (-62.822459704420865, 40.74606262306368), (-62.62404755277888, 41.01887933157143), (-62.326429325315864, 41.24209300216869), (-62.028811097852866, 41.31649755903443), (-61.63198679456888, 41.465306672765934), (-61.33436856710586, 41.465306672765934), (-61.086353377553365, 41.26689452112393), (-60.813536669045625, 41.01887933157143), (-60.44151388471686, 40.57245199037693), (-60.06949110038811, 40.10122313022718), (-59.72226983501463, 39.75400186485368), (-59.15183489904386, 39.62999427007743), (-58.755010595759856, 39.53078819425643), (-58.234178697699626, 39.60519275112218), (-58.23417869769961, 39.60519275112218), (-57.71334679963936, 39.60519275112218), (-57.34132401531062, 39.60519275112218), (-57.018904268892356, 39.729200345898434), (-56.994102749937106, 40.10122313022718), (-57.06850730680287, 40.34923831977968), (-57.49013312904211, 40.52284895246643), (-57.93656047023661, 40.721261104108436), (-58.085369583968124, 40.89487173679518), (-58.283781735610106, 41.21729148321343), (-58.35818629247586, 41.490108191721184), (-58.35818629247587, 41.63891730545268), (-58.333384773520606, 41.86213097604993), (-58.13497262187861, 41.961337051870935), (-57.83735439441562, 41.961337051870935), (-57.46533161008686, 42.010940089781435), (-57.06850730680286, 41.83732945709468), (-56.795690598295124, 41.614115786497436), (-56.448469332921604, 41.39090211590018), (-56.101248067548106, 41.192489964258186), (-55.828431359040366, 40.99407781261618)]
            # lons = [point[0] for point in points]
            # lats = [point[1] for point in points]
            
            # ax1.plot(lons, lats, color='red', transform=transform['data'], zorder=1000)
            # ax2.plot(lons, lats, color='red', transform=transform['data'], zorder=1000)
    
            fig.savefig(save_dir_final / sname, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
            _register(save_dir_final / sname)

            # Add currents as overlays over variable plots
            # if currents['bool']:
            #     quiver_dir = save_dir_final / "currents_overlay"
            #     os.makedirs(quiver_dir, exist_ok=True)
                
            #     coarsen = currents['coarsen']
            #     q1 = map_add_currents(ax1, rsub, coarsen=coarsen['rtofs'], **currents['kwargs'])
            #     q2 = map_add_currents(ax2, gsub, coarsen=coarsen["gofs"], **currents['kwargs'])

            #     if eez:
            #         eez1._kwargs['edgecolor']= 'white'                
            #         eez2._kwargs['edgecolor']= 'white'
                
            #     fig.savefig(quiver_dir / sname, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
            #     # export_fig(quiver_dir, f"{sname}.png", dpi=dpi)

            #     # Remove quiver handles from each axes
            #     q1.lines.remove(), q2.lines.remove()
            #     remove_quiver_handles(ax1), remove_quiver_handles(ax2)

            # Remove handles so we can reuse figure
            # Delete contour handles 
            h1.remove() # axes 1
            h2.remove() # axes 2

            if colorbar: 
                cb.remove()
                
            if eez:
                eez1.remove()
                eez2.remove()            

    plt.close()

def plot_model_region_comparison_idalia(ds1, ds2, region,
                                       bathy=None,
                                       argo=None,
                                       gliders=None,
                                       currents=None,
                                       eez=False,
                                       cols=6,
                                       transform=dict(map=proj['map'], 
                                                      data=proj['data']
                                                      ),
                                       path_save=os.getcwd(),
                                       figsize=(14,8),
                                       dpi=150,
                                       colorbar=True,
                                       overwrite=False,
                                       legend=True,
                                       ):

    # Convert ds.time value to a normal datetime
    time = pd.to_datetime(ds1.time.data)
    extent = region['extent']

    # Formatter for time
    tstr_title = time.strftime('%Y-%m-%d %H:%M:%S')
    tstr_folder = time.strftime('%Y-%m-%dT%H%M%SZ')
    year = time.strftime("%Y")
    month = time.strftime("%m")

    # Create subdirectory for region
    # region_file_str = ('_').join(region_name.lower().split(' '))
    # path_save_region = path_save / region['folder']
    
    # # Create a map figure and serialize it if one doesn't already exist
    # region_name = "_".join(region["name"].split(' ')).lower()
    # mdir = path_save / "mapfigs"
    # os.makedirs(mdir, exist_ok=True)
    # sfig = mdir / f"{region_name}_fig.pkl"

    # if not sfig.exists():
    # Create figure

    grid = """
    RG
    LL
    """

    fig, _ = plt.subplot_mosaic(
        grid,
        figsize=figsize,
        layout="constrained",
        subplot_kw={
            'projection': transform['map']
            },
        gridspec_kw={
            # set the height ratios between the rows
            "height_ratios": [4, 1],
            # set the width ratios between the columns
            # # "width_ratios": [1],
            },
        )
    axs = fig.axes
    ax1 = axs[0] # Model 1
    ax2 = axs[1] # Model 2
    ax3 = axs[2] # Legend for argo/gliders

    # Set map extent
    ax1.set_extent(extent)
    ax2.set_extent(extent)
          
    # Make the map pretty
    add_features(ax1)# zorder=0)
    add_features(ax2)# zorder=0)

    # Add bathymetry lines
    if bathy:
        try:
            add_bathymetry(ax1,
                            bathy.longitude.values, 
                            bathy.latitude.values, 
                            bathy.z.values,
                            levels=(-1000, -100),
                            zorder=1.5)
            add_bathymetry(ax2,
                            bathy.longitude.values, 
                            bathy.latitude.values, 
                            bathy.z.values,
                            levels=(-1000, -100),
                            zorder=1.5)
        except ValueError:
            print("Bathymetry deeper than specified levels.")

    # Add ticks
    add_ticks(ax1, extent, label_left=True)
    add_ticks(ax2, extent, label_left=False, label_right=True)


    #             with open(sfig, 'wb') as file:
    #                 pickle.dump(fig, file)
    # else:
    #     with open(sfig, "rb") as file:
    #         fig = pickle.load(file)
    #         axs = fig.axes
    #         ax1 = axs[0]
    #         ax2 = axs[1]
    #         ax3 = axs[2]

    # Plot gliders and argo floats
    rargs = {}
    rargs['argo'] = argo
    rargs['gliders'] = gliders
    rargs['transform'] = transform['data']  
    plot_regional_assets(ax1, **rargs)
    plot_regional_assets(ax2, **rargs)

    # Label the subplots
    ax1.set_title(ds1.model, fontsize=16, fontweight="bold")
    ax2.set_title(ds2.model, fontsize=16, fontweight="bold")
    txt = fig.suptitle("", fontsize=22, fontweight="bold")

    # Deal with the third axes
    h, l = ax1.get_legend_handles_labels()  # get labels and handles from ax1
    if (len(h) > 0) & (len(l) > 0):

        # Add handles to legend
        legend = ax3.legend(h, l, ncol=cols, loc='center', fontsize=8)

        # Add title to legend
        t0 = []
        if isinstance(argo, pd.DataFrame):
            if not argo.empty:
                t0.append(argo.index.min()[1])

        if isinstance(gliders, pd.DataFrame):
            if not gliders.empty:
                t0.append(gliders.index.min()[1])

        if len(t0) > 0:
            t0 = min(t0).strftime('%Y-%m-%d %H:00:00')
        else:
            t0 = None
        legstr = f'Glider/Argo Search Window: {t0} to {str(time)}'
        ax3.set_title(legstr, loc="center", fontsize=9, fontweight="bold", style='italic')
        legend._legend_box.sep = 1
        # plt.figtext(0.5, 0.001, legstr, ha="center", fontsize=10, fontweight='bold')
    ax3.set_axis_off()

    # plot_hurricane_track(ax1, time, basin, storm_id="AL102023")
    # plot_hurricane_track(ax2, time, basin, storm_id="AL102023")
    # AL102023 Idalia
    # AL092024 Helene
    # AL142024 Milton
    

    # Iterate through the variables to be plotted for each region. 
    # This dict contains information on what variables and depths to plot. 
    for k, v in region["variables"].items():
        # Create subdirectory for variable under region directory
        var_str = ' '.join(k.split('_')).title()

        for item in v:
            print(f"Plotting {k} @ {item['depth']}")
            depth = item['depth']
            rsub = ds1[k].sel(depth=depth)
            gsub = ds2[k].sel(depth=depth, method='nearest')
            
            # Create subdirectory for depth under variable subdirectory
            save_dir_final = path_save / f"{k}_{depth}m" / time.strftime('%Y/%m')
            os.makedirs(save_dir_final, exist_ok=True)

            # Create a file name to save the plot as
            # sname = f'{ds1.model}_vs_{ds2.model}_{k}-{time.strftime("%Y-%m-%dT%H%M%SZ")}'
            sname = f'{"-".join(region["folder"].split("_"))}_{time.strftime("%Y-%m-%dT%H%M%SZ")}_{k}-{depth}m_{ds1.model.lower()}-vs-{ds2.model.lower()}'
            save_file = save_dir_final / f"{sname}.png"

            if save_file.is_file():
                if not overwrite:
                    print(f"{save_file} exists. Overwrite: False. Skipping.")
                    continue
                else:
                    print(f"{save_file} exists. Overwrite: True. Replotting.")
                    
            # Add the super title (title for both subplots)
            txt.set_text(f"{var_str} ({depth} m) - {tstr_title}\n")

            # Create dictionary for variable argument inputs for contourf
            vargs = {}
            vargs['transform'] = transform['data']
            vargs['transform_first'] = True
            vargs['cmap'] = cmaps(ds1[k].name)
            vargs['extend'] = "both"

            if 'limits' in item:
                vargs['vmin'] = item['limits'][0]
                vargs['vmax'] = item['limits'][1]
                vargs['levels'] = np.arange(vargs['vmin'], vargs['vmax'], item['limits'][2])
        
            # Filled contour for each model variable
            if (rsub['lon'].ndim == 1) & rsub['lat'].ndim == 1:
                rlons, rlats = np.meshgrid(rsub['lon'], rsub['lat'])
            else:
                rlons = rsub['lon']
                rlats = rsub['lat']
            h1 = ax1.contourf(rlons, rlats, rsub.squeeze(), **vargs)

            # Check if ndims are 1, transform_first requires 2d array
            if (gsub['lon'].ndim == 1) & gsub['lat'].ndim == 1:
                glons, glats = np.meshgrid(gsub['lon'], gsub['lat'])
            else:
                glons = gsub['lon']
                glats = gsub['lat']
            h2 = ax2.contourf(glons, glats, gsub.squeeze(), **vargs)

            # Add contour lines for 15°C isotherm in MAB. This identifies the north wall of the Gulf Stream
            if region['name'] == 'Mid Atlantic Bight' and k == 'temperature' and depth == 200:
                ax1.contour(rlons, rlats, rsub.squeeze(), levels=[15], colors='red', transform=transform['data'], zorder=10000)
                ax2.contour(rlons, rlats, rsub.squeeze(), levels=[15], colors='red', transform=transform['data'], zorder=10000)

            if colorbar:
                cb = fig.colorbar(h1, ax=axs[:2], orientation="horizontal", shrink=.95, aspect=80)#, shrink=0.7, aspect=20*0.7)
                cb.ax.tick_params(labelsize=12)
                cb.set_label(f'{k.title()} ({rsub.units})', fontsize=12, fontweight="bold")

            # Add EEZ
            if eez:
                eez1 = map_add_eez(ax1, zorder=10)
                eez2 = map_add_eez(ax2, zorder=10)

            # Save the figure. Using fig to savefig allows us to delete any
            # figure handles so that we can reuse the figure.
            # export_fig(save_dir_final, sname, dpi=dpi)
            fig.savefig(save_dir_final / sname, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
            _register(save_dir_final / sname)

            # Add currents as overlays over variable plots
            # if currents['bool']:
            #     quiver_dir = save_dir_final / "currents_overlay"
            #     os.makedirs(quiver_dir, exist_ok=True)
                
            #     coarsen = currents['coarsen']
            #     q1 = map_add_currents(ax1, rsub, coarsen=coarsen['rtofs'], **currents['kwargs'])
            #     q2 = map_add_currents(ax2, gsub, coarsen=coarsen["gofs"], **currents['kwargs'])

            #     if eez:
            #         eez1._kwargs['edgecolor']= 'white'                
            #         eez2._kwargs['edgecolor']= 'white'
                
            #     fig.savefig(quiver_dir / sname, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
            #     # export_fig(quiver_dir, f"{sname}.png", dpi=dpi)

            #     # Remove quiver handles from each axes
            #     q1.lines.remove(), q2.lines.remove()
            #     remove_quiver_handles(ax1), remove_quiver_handles(ax2)

            # Remove handles so we can reuse figure
            # Delete contour handles 
            h1.remove() # axes 1
            h2.remove() # axes 2

            if colorbar: 
                cb.remove()
                
            if eez:
                eez1.remove()
                eez2.remove()            

    plt.close()
    

def plot_hurricane_track(ax, basin, center_time=None, hurricane_name=None, storm_id=None, year=None,
                        linecolor='red', markersize=None, plot_datetime=False, lookback_days=None,
                        boost_categories=None, boost_factor=1.5, only_categories=None):
    """
    Plot a hurricane track on a cartopy axes.

    Parameters:
    -----------
    ax : matplotlib axes with cartopy projection
    basin : tropycal TrackDataset object
    center_time : datetime, optional
        Time to center the visualization on (highlights closest point)
    hurricane_name : str, optional
        Hurricane name (requires year parameter too)
    storm_id : str, optional
        Storm ID (e.g., 'AL132025')
    year : int, optional
        Year of the hurricane (required if using hurricane_name)
    linecolor : str
        Color for the track line
    markersize : int, optional
        Override marker size
    plot_datetime : bool
        Whether to plot datetime labels
    lookback_days : int, optional
        Number of days to look back from center_time
    boost_categories : iterable of str, optional
        Storm categories (e.g. ["C4", "C5"]) whose markers should be drawn
        larger than `markersize` by `boost_factor`. Only has an effect when
        `markersize` is set.
    boost_factor : float
        Multiplier applied to `markersize` for categories in `boost_categories`
    only_categories : iterable of str, optional
        If given, restrict the plotted intensity markers to these storm
        categories (e.g. ["C4", "C5"]). The connecting track line still
        spans the full track; only the per-point markers are filtered.
    """
    
    # Fetch storm data by ID or name
    storm = None
    if storm_id:
        storm = basin.get_storm(storm_id)
    elif hurricane_name and year:
        storm = basin.get_storm((hurricane_name, year))
    
    if storm is None:
        print("Storm data not found in the dataset.")
        return
    
    # Create pandas dataframe for easier manipulation
    track_df = pd.DataFrame({
            'latitude': storm.dict['lat'],
            'longitude': storm.dict['lon'],
            'vmax': storm.dict['vmax'],
            'storm_type': storm.dict['type']},
            index=pd.Index(storm.dict['time'], name='time')
            )
    
    # Remove any data after center_time
    if center_time:
        track_df = track_df[track_df.index <= center_time]
    
    # Filter by lookback_days if specified
    if lookback_days and center_time:
        start_time = center_time - datetime.timedelta(days=lookback_days)
        track_df = track_df[start_time:]

    # Map wind speed to category size and color
    def get_category_and_size(wind_speed):
        if wind_speed < 34:
            return "TD", 50  # Tropical Depression
        elif 34 <= wind_speed < 64:
            return "TS", 75  # Tropical Storm
        elif 64 <= wind_speed < 83:
            return "C1", 100  # Category 1 Hurricane
        elif 83 <= wind_speed < 96:
            return "C2", 120  # Category 2 Hurricane
        elif 96 <= wind_speed < 113:
            return "C3", 140  # Category 3 Hurricane
        elif 113 <= wind_speed < 137:
            return "C4", 160  # Category 4 Hurricane
        else:
            return "C5", 180  # Category 5 Hurricane

    # NOAA color mapping for each storm type/category
    # From: 
    type_colors = {
        "TD": '#808080',  # Dark Gray for Tropical Depression
        "TS": '#FFCC00',  # Yellow for Tropical Storm
        "C1": '#FF9900',  # Light Orange for Category 1
        "C2": '#FF6600',  # Dark Orange for Category 2
        "C3": '#FF0000',  # Red for Category 3
        "C4": '#990000',  # Dark Red for Category 4
        "C5": '#660066'   # Purple for Category 5
    }

    # Find the closest point to center_time
    closest_idx = None
    if center_time:
        time_diffs = abs((track_df.index - center_time).total_seconds())
        closest_idx = track_df.index[time_diffs.argmin()]

    # Plot each point along the hurricane track
    only_categories_set = {c.upper() for c in only_categories} if only_categories else None
    for idx, row in track_df.iterrows():
        storm_type, size = get_category_and_size(row['vmax'])

        if only_categories_set and storm_type not in only_categories_set:
            continue

        if markersize:
            size = markersize
            if boost_categories and storm_type in boost_categories:
                size = markersize * boost_factor

        color = type_colors.get(storm_type, 'gray')
        
        # Highlight ONLY the closest point to center_time
        if center_time and idx == closest_idx:
            ax.scatter(
                row['longitude'], row['latitude'],
                color=color,
                s=size*1.5,
                linewidths=0.5,
                edgecolor='black',
                transform=ccrs.PlateCarree(),
                zorder=30000,
                marker=tcmarkers.tc_marker(row['vmax'])
            )
        else:
            ax.scatter(
                row['longitude'], row['latitude'],
                color=color,
                s=size*.75,
                edgecolor='black',
                linewidths=0.5,
                transform=ccrs.PlateCarree(), 
                zorder=30000,
                marker=tcmarkers.tc_marker(row['vmax'])
            )

    # Connect the points with a line
    ln = ax.plot(track_df['longitude'], track_df['latitude'], 
                 color=linecolor, transform=ccrs.PlateCarree(), 
                 zorder=29999, linewidth=2)


def plot_model_region_difference(ds1, ds2, region,
                                 bathy=None,
                                 argo=None,
                                 gliders=None,
                                 currents=None,
                                 eez=False,
                                 cols=6,
                                 transform=dict(map=proj['map'], 
                                                data=proj['data']
                                                ),
                                 path_save=os.getcwd(),
                                 figsize=(14,8),
                                 dpi=150,
                                 colorbar=True,
                                 overwrite=False
                                 ):
    
    # Convert ds.time value to a normal datetime
    time = pd.to_datetime(ds1.time.data)
    extent = region['extent']

    # Formatter for time
    tstr_title = time.strftime('%Y-%m-%d %H:%M:%S')
    tstr_folder = time.strftime('%Y-%m-%dT%H%M%SZ')
    year = time.strftime("%Y")
    month = time.strftime("%m")

    # Create subdirectory for region
    # region_file_str = ('_').join(region_name.lower().split(' '))
    # path_save_region = path_save / region['folder']
    
    # # Create a map figure and serialize it if one doesn't already exist
    # region_name = "_".join(region["name"].split(' ')).lower()
    # mdir = path_save / "mapfigs"
    # os.makedirs(mdir, exist_ok=True)
    # sfig = mdir / f"{region_name}_fig.pkl"

    # if not sfig.exists():
    # Create figure

    grid = """
    RR
    LL
    """

    fig, _ = plt.subplot_mosaic(
        grid,
        figsize=figsize,
        layout="constrained",
        subplot_kw={
            'projection': transform['map']
            },
        gridspec_kw={
            # set the height ratios between the rows
            "height_ratios": [4, 1],
            # set the width ratios between the columns
            # # "width_ratios": [1],
            },
        )
    axs = fig.axes
    ax1 = axs[0] # Model 1
    ax2 = axs[1] # Legend for argo/gliders

    # Set map extent
    ax1.set_extent(extent)
          
    # Make the map pretty
    add_features(ax1)# zorder=0)

    # Add bathymetry lines
    if bathy:
        try:
            add_bathymetry(ax1,
                            bathy.longitude.values, 
                            bathy.latitude.values, 
                            bathy.elevation.values,
                            levels=(-1000, -100),
                            zorder=1.5)
        except ValueError:
            print("Bathymetry deeper than specified levels.")

    # Add ticks
    add_ticks(ax1, extent, label_left=True)
    add_ticks(ax2, extent, label_left=False, label_right=True)


    #             with open(sfig, 'wb') as file:
    #                 pickle.dump(fig, file)
    # else:
    #     with open(sfig, "rb") as file:
    #         fig = pickle.load(file)
    #         axs = fig.axes
    #         ax1 = axs[0]
    #         ax2 = axs[1]
    #         ax3 = axs[2]

    # Plot gliders and argo floats
    rargs = {}
    rargs['argo'] = argo
    rargs['gliders'] = gliders
    rargs['transform'] = transform['data']  
    plot_regional_assets(ax1, **rargs)

    # Label the subplots
    ax1.set_title(ds1.model, fontsize=16, fontweight="bold")
    txt = fig.suptitle("", fontsize=22, fontweight="bold")

    # Deal with the third axes
    h, l = ax1.get_legend_handles_labels()  # get labels and handles from ax1
    if (len(h) > 0) & (len(l) > 0):
        
        # Add handles to legend
        legend = ax2.legend(h, l, ncol=cols, loc='center', fontsize=8)

        # Add title to legend
        t0 = []
        if isinstance(argo, pd.DataFrame):
            if not argo.empty:
                t0.append(argo.index.min()[1])

        if isinstance(gliders, pd.DataFrame):
            if not gliders.empty:
                t0.append(gliders.index.min()[1])

        if len(t0) > 0:
            t0 = min(t0).strftime('%Y-%m-%d %H:00:00')
        else:
            t0 = None
        legstr = f'Glider/Argo Search Window: {t0} to {str(time)}'
        ax2.set_title(legstr, loc="center", fontsize=9, fontweight="bold", style='italic')
        legend._legend_box.sep = 1
        # plt.figtext(0.5, 0.001, legstr, ha="center", fontsize=10, fontweight='bold')
    ax2.set_axis_off()

    # Iterate through the variables to be plotted for each region. 
    # This dict contains information on what variables and depths to plot. 
    for k, v in region["variables"].items():
        # Create subdirectory for variable under region directory
        var_str = ' '.join(k.split('_')).title()

        for item in v:
            print(f"Plotting {k} @ {item['depth']}")
            depth = item['depth']
            rsub = ds1[k].sel(depth=depth)
            gsub = ds2[k].sel(depth=depth, method='nearest')

            if ds2.model == 'ROTFS':
                diff = rsub - gsub
            else:
                # Setup regridder
                grid_out = xr.Dataset({
                    'lat': rsub['lat'],
                    'lon': rsub['lon']
                    })

                regridder = xe.Regridder(gsub, grid_out,
                                         'bilinear',
                                         periodic=False,
                                         extrap_method="nearest_s2d")
                diff = rsub - regridder(gsub)
            
            # Create subdirectory for depth under variable subdirectory
            save_dir_final = path_save / f"{k}_{depth}m" / 'diff' / time.strftime('%Y/%m')
            os.makedirs(save_dir_final, exist_ok=True)

            # Create a file name to save the plot as
            # sname = f'{ds1.model}_vs_{ds2.model}_{k}-{time.strftime("%Y-%m-%dT%H%M%SZ")}'
            sname = f'{"-".join(region["folder"].split("_"))}_{time.strftime("%Y-%m-%dT%H%M%SZ")}_{k}-{depth}m_{ds1.model.lower()}-{ds2.model.lower()}'
            save_file = save_dir_final / f"{sname}.png"

            if save_file.is_file():
                if not overwrite:
                    print(f"{save_file} exists. Overwrite: False. Skipping.")
                    continue
                else:
                    print(f"{save_file} exists. Overwrite: True. Replotting.")
                    
            # Add the super title (title for both subplots)
            txt.set_text(f"{var_str} ({depth} m) - {tstr_title}\n")

            # Create dictionary for variable argument inputs for contourf
            vargs = {}
            vargs['transform'] = transform['data']
            vargs['transform_first'] = True
            vargs['cmap'] = cmaps(ds1[k].name)
            vargs['extend'] = "both"

            # if 'limits' in item:
            #     vargs['vmin'] = item['limits'][0]
            #     vargs['vmax'] = item['limits'][1]
            #     vargs['levels'] = np.arange(vargs['vmin'], vargs['vmax'], item['limits'][2])
            if k == 'temperature':
                vargs['vmin'] = -5
                vargs['vmax'] = 5
                vargs['levels'] = np.arange(vargs['vmin'], vargs['vmax']+1, 1)
                vargs['cmap'] = cmocean.cm.balance
            elif k == 'salinity':
                vargs['vmin'] = -1
                vargs['vmax'] = 1
                vargs['levels'] = np.arange(vargs['vmin'], vargs['vmax']+0.1, 0.1)
                vargs['cmap'] = cmocean.cm.balance

        
            # Filled contour for each model variable
            if (rsub['lon'].ndim == 1) & rsub['lat'].ndim == 1:
                rlons, rlats = np.meshgrid(rsub['lon'], rsub['lat'])
            else:
                rlons = rsub['lon']
                rlats = rsub['lat']
                
            h1 = ax1.contourf(rlons, rlats, diff.squeeze(), **vargs)

            # Add contour lines for 15°C isotherm in MAB. This identifies the north wall of the Gulf Stream
            if region['name'] == 'Mid Atlantic Bight' and k == 'temperature' and depth == 200:
                ax1.contour(rlons, rlats, rsub.squeeze(), levels=[15], colors='red', transform=transform['data'], zorder=10000)

            if colorbar:
                cb = fig.colorbar(h1, ax=axs[:2], orientation="horizontal", shrink=.95, aspect=80)#, shrink=0.7, aspect=20*0.7)
                cb.ax.tick_params(labelsize=12)
                cb.set_label(f'{k.title()} ({rsub.units})', fontsize=12, fontweight="bold")

            # Add EEZ
            if eez:
                eez1 = map_add_eez(ax1, zorder=10)

            # Save the figure. Using fig to savefig allows us to delete any
            # figure handles so that we can reuse the figure.
            # export_fig(save_dir_final, sname, dpi=dpi)
            fig.savefig(save_dir_final / sname, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
            _register(save_dir_final / sname)

            # # Add currents as overlays over variable plots
            # if currents['bool']:
            #     quiver_dir = save_dir_final / "currents_overlay"
            #     os.makedirs(quiver_dir, exist_ok=True)
                
            #     coarsen = currents['coarsen']
            #     q1 = map_add_currents(ax1, rsub, coarsen=coarsen['rtofs'], **currents['kwargs'])
            #     q2 = map_add_currents(ax2, gsub, coarsen=coarsen["gofs"], **currents['kwargs'])

            #     if eez:
            #         eez1._kwargs['edgecolor']= 'white'                
            #         eez2._kwargs['edgecolor']= 'white'
                
            #     fig.savefig(quiver_dir / sname, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
            #     # export_fig(quiver_dir, f"{sname}.png", dpi=dpi)

            #     # Remove quiver handles from each axes
            #     q1.lines.remove(), q2.lines.remove()
            #     remove_quiver_handles(ax1), remove_quiver_handles(ax2)

            # Remove handles so we can reuse figure
            # Delete contour handles 
            h1.remove() # axes 1

            if colorbar: 
                cb.remove()
                
            if eez:
                eez1.remove()

    plt.close()


def plot_regional_assets(ax, argo=None, gliders=None, 
                         transects=None,
                         transform=None):
    if argo is None:
        argo = pd.DataFrame()

    if gliders is None:
        gliders = pd.DataFrame()

    if transects is None:
        transects = pd.DataFrame()

    if not argo.empty:
        map_add_argo(ax, argo, transform)
        # map_add_argo_single_color(ax, argo, transform)

    if not gliders.empty:
        map_add_gliders(ax, gliders, transform)

    if not transects.empty:
        map_add_transects(ax, transects, transform)


def map_add_argo_single_color_history(ax, df, ref_time, transform=proj['data'], size=7):
    """
    Plot Argo floats with a two-tone color scheme:
    - deeppink  if the observation is within 24 h of ref_time
    - white     if older
    """
    tdf = df.reset_index().copy()
    tdf['time'] = pd.to_datetime(tdf['time'])
    ref_time = pd.Timestamp(ref_time)

    # Strip timezone so comparisons work regardless of tz-awareness
    if tdf['time'].dt.tz is not None:
        tdf['time'] = tdf['time'].dt.tz_convert(None)
    if ref_time.tz is not None:
        ref_time = ref_time.tz_localize(None)

    colors = np.where(tdf['time'] >= ref_time - pd.Timedelta(hours=24), 'deeppink', 'white')

    for row, color in zip(tdf.itertuples(index=False), colors):
        ax.plot(
            row.lon, row.lat,
            marker='o', linestyle='None',
            markersize=size,
            markeredgecolor='black',
            color=color,
            transform=transform,
            zorder=10000,
        )



def plot_regional_assets_single_color(ax, argo=None, gliders=None, 
                         transects=None,
                         transform=proj['data'],
                         time=None,
                         argo_size=7,
                         glider_size=7
                         ):
    if argo is None:
        argo = pd.DataFrame()

    if gliders is None:
        gliders = pd.DataFrame()

    if transects is None:
        transects = pd.DataFrame()

    if not argo.empty:
        if time is None:
            map_add_argo_single_color(ax, argo, transform)
        else:
            map_add_argo_single_color_history(ax, argo, time, transform, size=argo_size)

    if not gliders.empty:
        map_add_gliders_single_color(ax, gliders, transform, size=glider_size)

    # if not transects.empty:
        # map_add_transects(ax, transects, transform)


def transect(fig, ax, x, y, z, c, cmap=None, levels=None, isobath=None, flip_y=None):
    cmap = cmap or 'parula'
    levels = levels or dict(deep=np.arange(0, 28), shallow=np.arange(14, 28))
    flip_y = flip_y or True
    isobath = isobath or None
    levels = levels or [26]

    if not isinstance(isobath, list):
        isobath = [isobath]

    offset = TwoSlopeNorm(vcenter=0)

    ax1 = ax.contourf(x, y, c, cmap=cmap, levels=levels['deep'], extend='both', norm=offset)

    if isobath:
        for line in isobath:
            ax.contour(x, y, c, [line], colors='k')  # add contour at 26m

    if flip_y:
        ax.set_ylim(z, 0)

    cb = fig.colorbar(ax1, ax=ax, orientation='vertical')
    cb.set_label('m/s', fontweight='bold')
    return ax


def plot_transect(x, y, c, xlabel, cmap, title=None, save_file=None, flip_y=None, levels=None, isobath=None):
    title = title or 'Transect Plot'
    save_file = save_file or 'transect.png'

    # Initiate transect plot
    fig, ax = plt.subplots(figsize=(12, 6))

    ax = transect(fig, ax, x, y, 1000, c, cmap, levels, isobath, flip_y)

    # Add titles and labels
    plt.suptitle(title, size=16, fontweight='bold')
    ax.set_ylabel('Depth (m)', size=12, fontweight='bold')
    ax.set_xlabel(xlabel, size=12, fontweight='bold')

    plt.savefig(save_file, bbox_inches='tight', pad_inches=0.1, dpi=300)
    _register(save_file)
    plt.close()


def plot_transects(x, y, c, xlabel, cmap=None, title=None, save_file=None, flip_y=None, levels=None, isobath=None):
    title = title or 'Transect Plot'
    save_file = save_file or 'transect.png'

    fig, (ax1, ax2) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(11, 8)
        )

    # 1000m subplot
    ax1 = transect(fig, ax1, x, y, 1000, c, cmap, levels, isobath, flip_y)

    # 300m subplot
    ax2 = transect(fig, ax2, x, y, 100, c, cmap, levels, isobath, flip_y)

    # Add titles and labels
    plt.suptitle(title, size=16, fontweight='bold')
    ax1.set_ylabel('Depth (m)', size=12, fontweight='bold')
    ax2.set_ylabel('Depth (m)', size=12, fontweight='bold')
    ax2.set_xlabel(xlabel, size=12, fontweight='bold')

    plt.tight_layout()

    plt.savefig(save_file, bbox_inches='tight', pad_inches=0.1, dpi=300)
    _register(save_file)
    plt.close()


def currents_colorbar_levels(cdict, depth):
    """Return contourf levels for a currents magnitude plot at *depth*, or None.

    Looks up a per-depth override in cdict['limits_by_depth'] (keyed by depth
    in metres) first, falling back to the region-wide cdict['limits']. Returns
    None if neither is present, in which case the caller should leave levels
    unset (matplotlib will auto-scale).

    A "<min>-<max>" string depth (see regions.currents_plot_depths) is the
    depth-averaged map, which uses cdict['depth_average']['limits'].
    """
    if isinstance(depth, str):
        lims = (cdict.get('depth_average') or {}).get('limits') or cdict.get('limits')
    else:
        by_depth = cdict.get('limits_by_depth') or {}
        lims = by_depth.get(depth, cdict.get('limits'))
    if lims is None:
        return None
    return np.arange(lims[0], lims[1] + lims[2], lims[2])


def plot_model_region_comparison_streamplot(ds1, ds2, region,
                                                bathy=None,
                                                argo=None,
                                                gliders=None,
                                                currents=None,
                                                eez=False,
                                                cols=6,
                                                transform=dict(map=proj['map'], 
                                                                data=proj['data']
                                                                ),
                                                path_save=os.getcwd(),
                                                figsize=(14,8),
                                                dpi=150,
                                                colorbar=True,
                                                overwrite=False, 
                                                legend=True,
                                                hurricanes=False
                                                ):

    time = pd.to_datetime(ds1.time.data)
    time1 = time
    time2 = pd.to_datetime(ds2.time.data)

    # Formatter for time
    formatter ='%Y-%m-%dT%H:%MZ'
    time1_str = time1.strftime(formatter)
    time2_str = time2.strftime(formatter)

    extent = region['extent']
    cdict = region['currents']
    
    grid = """
    RG
    LL
    """
    
    # Add loop current contour from WHO Group
    # fname = '/Users/mikesmith/Downloads/2025-02-03_fronts.mat'
    # data = loadmat(fname)

    # One map per configured depth, plus the depth-averaged map when the
    # region sets currents.depth_average (its token is a "<min>-<max>" string).
    for depth in currents_plot_depths(cdict):

        # Plot currents with magnitude and direction
        quiver_dir = path_save / f"currents_{depth}m" / time.strftime('%Y/%m')
        os.makedirs(quiver_dir, exist_ok=True)

        # Generate descriptive filename
        sname = f'{region["folder"]}_{time.strftime("%Y-%m-%dT%H%M%SZ")}_currents-{depth}m_{ds1.model.lower()}-vs-{ds2.model.lower()}'
        save_file_q = quiver_dir / f"{sname}.png"

        # Check if filename already exists
        if save_file_q.is_file():
            if not overwrite:
                print(f"{sname} exists. Overwrite: False. Skipping.")
                continue
            else:
                print(f"{sname} exists. Overwrite: True. Replotting.")

        if isinstance(depth, str):
            dmin, dmax = currents_depth_average(cdict)
            print(f"Plotting depth-averaged currents {dmin}-{dmax} m")
            ds1_depth = depth_average_uv(ds1, dmin, dmax)
            ds2_depth = depth_average_uv(ds2, dmin, dmax)
            if ds1_depth is None or ds2_depth is None:
                print(f"{sname}: no depth range to average over. Skipping.")
                continue
            title = f"Depth-Averaged Currents ({dmin}-{dmax} m)\n"
            # depth_average_uv skips depths below the seafloor, so shallow
            # columns are averaged over less than the full range; say so.
            footnote = (f"Currents are averaged from {dmin} m to {dmax} m, "
                        f"or to the seafloor where the water is shallower.")
        else:
            print(f"Plotting currents @ {depth}m")
            # Nearest level: RTOFS has the exact depth, but CMEMS (on the
            # left in CMEMS vs ESPC) only has levels like 0.49 m.
            ds1_depth = ds1.sel(depth=depth, method='nearest')

            try:
                ds2_depth = ds2.sel(depth=depth, method='nearest')
            except:
                ds2_depth = ds2
            title = f"Currents ({depth} m)\n"
            footnote = None

        # Convert u and v radial velocities to magnitude
        _, mag_r = uv2spdir(ds1_depth['u'], ds1_depth['v'])
        _, mag_g = uv2spdir(ds2_depth['u'], ds2_depth['v'])

        # Initialize qargs dictionary for input into contour plot of magnitude
        qargs = {}
        qargs['transform'] = transform['data']
        qargs['transform_first'] = True
        qargs['cmap'] = cmocean.cm.speed
        qargs['extend'] = "max"

        levels = currents_colorbar_levels(cdict, depth)
        if levels is not None:
            qargs['levels'] = levels

        # Initialize figure
        fig, _ = plt.subplot_mosaic(
            grid,
            figsize=figsize,
            layout="constrained",
            subplot_kw={
                'projection': transform['map']
                },
            gridspec_kw={
                "height_ratios": [4, 1],
                },
            )
        axs = fig.axes
        ax1 = axs[0] # rtofs
        ax2 = axs[1] # gofs
        ax3 = axs[2] # legend for argo/gliders

        #  # Plot transect line on each map
        # point1 = (-87, 23)
        # point2 = (-83, 24.75)
        # ax1.plot([point1[0], point2[0]], [point1[1], point2[1]], color='red', linewidth=2, transform=ccrs.PlateCarree(), zorder=100)
        # ax2.plot([point1[0], point2[0]], [point1[1], point2[1]], color='red', linewidth=2, transform=ccrs.PlateCarree(), zorder=100)

        # Set map extents
        ax1.set_extent(extent)
        ax2.set_extent(extent)

        # Make the map pretty  
        add_features(ax1)# zorder=0)
        add_features(ax2)# zorder=0)
        if bathy:       
            try:
                add_bathymetry(ax1,
                            bathy.longitude.values, 
                            bathy.latitude.values, 
                            bathy.z.values,
                            levels=(-1000, -100),
                            zorder=1.5
                            )

                add_bathymetry(ax2,
                            bathy.longitude.values, 
                            bathy.latitude.values, 
                            bathy.z.values,
                            levels=(-1000, -100),
                            zorder=1.5
                            )
            except ValueError:
                print("Bathymetry deeper than specified levels.")
        add_ticks(ax1, extent)
        add_ticks(ax2, extent, label_left=False, label_right=True)

        # If 'mexico_pacific' or 'hawaii' in region['name']
        if 'Eastern Pacific - Mexico' in region['name'] or 'Hawaii' in region['name']:
            for ax in [ax1, ax2]:
                for label in ax.get_xticklabels():
                    label.set_rotation(45)   # or whatever angle you want

        # Plot gliders and argo floats
        rargs = {}
        rargs['argo'] = argo
        rargs['gliders'] = gliders
        rargs['transform'] = transform['data']  

        # for ax in [ax1, ax2]:
        #         if argo is None:
        #             argo = pd.DataFrame()

        #         if gliders is None:
        #             gliders = pd.DataFrame()

        #         if transects is None:
        #             transects = pd.DataFrame()

        #         if not argo.empty:
        #             if depth == 1500:
        #                 map_add_argo(ax, argo, transform['data'])
        #             else:
        #                 print()

        #         if not gliders.empty:
        #             if depth == 1500:
        #                 continue
        #             else:
        #                 map_add_gliders(ax, gliders, transform['data'])

        #         if not transects.empty:
        #             map_add_transects(ax, transects, transform['data'])


        plot_regional_assets(ax1, **rargs)
        plot_regional_assets(ax2, **rargs)

        # Add Guam/Palau markers
        if region['name'] == 'Guam':
            add_location_markers([ax1, ax2], legend_markersize=8, legend_zorder=20000)

        # Label the subplots
        ax1.set_title(f"{ds1.model.upper()} - {time1_str}", fontsize=16, fontweight="bold")
        ax2.set_title(f"{ds2.model.upper()} - {time2_str}", fontsize=16, fontweight="bold")

        # plot_hurricane_track(ax1, time, basin, storm_id="AL092024", markersize=30)
        # plot_hurricane_track(ax1, time, basin, storm_id="AL142024", linecolor='green', markersize=30)

        # plot_hurricane_track(ax2, time, basin, storm_id="AL092024", markersize=30)
        # plot_hurricane_track(ax2, time, basin, storm_id="AL142024", linecolor='green', markersize=30)
        # if hurricanes:
        #     if type(hurricanes) == bool:
        #         # Realtime hurricane plotting
        #         plot_hurricane_track(ax1, time, basin, storm_id="AL142024")
        #         plot_hurricane_track(ax2, time, basin, storm_id="AL142024")
        #     else:
        #         # Single hurricane plotting
        #         plot_hurricane_track(ax1, time, basin, storm_id=hurricanes)
        #         plot_hurricane_track(ax2, time, basin, storm_id=hurricanes)

        

        # plot_hurricane_track(ax1, time, basin, storm_id="AL092024")
        # plot_hurricane_track(ax2, time, basin, storm_id="AL092024")
        # plot_hurricane_track(ax1, time, basin, storm_id="AL142024", linecolor='lime')
        # plot_hurricane_track(ax2, time, basin, storm_id="AL142024", linecolor='lime')

        # # Add EddyWatch Fronts
        # for ax in [ax1, ax2]:
        #     fronts = []
        #     for item in data['BZ_all'][0]:
        #         loop_y = item['y'].T
        #         loop_x = item['x'].T

        #         hf = ax.plot(loop_x, loop_y,
        #                     linestyle=item['LineStyle'][0],
        #                     color='black',
        #                     linewidth=3, 
        #                     transform=ccrs.PlateCarree(), 
        #                     zorder=120
        #                     )
        #         fronts.append(hf)

        #         # Add arrows
        #         start_lon = item['bx'].T
        #         start_lat = item['by'].T
        #         end_lon = item['tx'].T
        #         end_lat = item['ty'].T

        #         for count, _ in enumerate(start_lon):
        #             ax.arrow(
        #                 start_lon[count][0],
        #                 start_lat[count][0],
        #                 end_lon[count][0]-start_lon[count][0],
        #                 end_lat[count][0]-start_lat[count][0],
        #                 linewidth=0, 
        #                 head_width=0.2,
        #                 shape='full', 
        #                 fc='black', 
        #                 ec='black',
        #                 transform=ccrs.PlateCarree(),
        #                 zorder=130,
        #                 )
        # fronts.reverse()

        # # Deal with the third axes
        h, l = ax2.get_legend_handles_labels()  # get labels and handles from ax1

        h_n = h #+ fronts
        l_n = l #+ ["EddyWatch - 1.5 knots (Active)", "EddyWatch - Eddy Remnants"]
        
        if (len(h) > 0) & (len(l) > 0):
            ax3.legend(h_n, l_n, ncol=cols, loc='center', fontsize=8)

            # Add title to legend
            t0 = []
            if isinstance(argo, pd.DataFrame):
                if not argo.empty:
                    t0.append(argo.index.min()[1])

            if isinstance(gliders, pd.DataFrame):
                if not gliders.empty:
                    t0.append(gliders.index.min()[1])

            if len(t0) > 0:
                t0 = min(t0).strftime('%Y-%m-%d %H:00:00')
            else:
                t0 = None
            legstr = f'Glider/Argo Search Window: {str(t0)} to {str(time)}'
            ax3.set_title(legstr, loc="center", fontsize=9, fontweight="bold", style="italic")
            # plt.figtext(0.5, 0.001, legstr, ha="center", fontsize=10, fontweight='bold')
        ax3.set_axis_off()

        # Filled contour for each model variable
        if ds1_depth["lon"].ndim == 1 and ds1_depth["lat"].ndim == 1:
            r_lons, r_lats = np.meshgrid(ds1_depth["lon"], ds1_depth["lat"])
        else:
            r_lons, r_lats = ds1_depth["lon"], ds1_depth["lat"]
        if ds2_depth["lon"].ndim == 1 and ds2_depth["lat"].ndim == 1:
            g_lons, g_lats = np.meshgrid(ds2_depth["lon"], ds2_depth["lat"])
        else:
            g_lons, g_lats = ds2_depth["lon"], ds2_depth["lat"]
        m1 = ax1.contourf(r_lons, r_lats, mag_r, **qargs)
        m2 = ax2.contourf(g_lons, g_lats, mag_g, **qargs)

        # Set coarsening configs to a variable
        if 'coarsen' in cdict:
            coarsen = region['currents']['coarsen']
        else:
            coarsen['rtofs'] = 1
            coarsen['espc'] = 1

        # Add streamlines
        s1 = map_add_currents(ax1, ds1_depth, coarsen=coarsen["rtofs"], **currents["kwargs"])
        s2 = map_add_currents(ax2, ds2_depth, coarsen=coarsen["espc"], **currents["kwargs"])

        # Add EEZ
        if eez:
            eez1 = map_add_eez(ax1, zorder=10, color='red')
            eez2 = map_add_eez(ax2, zorder=10, color='red')

        if colorbar:
            cb = fig.colorbar(m1, ax=axs[:2], orientation="horizontal", shrink=.95, aspect=80)#, shrink=0.7, aspect=20*0.7)
            # cb = add_colorbar(axs[:2], m1, location="bottom")
            cb.ax.tick_params(labelsize=12)
            cb.set_label(f'Magnitude (m/s)', fontsize=12, fontweight="bold")

        # Create a string for the title of the plot
        fig.suptitle(title, fontsize=22, fontweight="bold")

        # Small footnote under everything (savefig's tight bbox takes it in,
        # so it can't overlap the maps, colorbar or legend).
        if footnote:
            fig.text(0.01, 0, footnote, ha="left", va="top", fontsize=9,
                     style="italic", color="0.3")

        # points = [(-75.22321918204588, 35.06592247775561), (-74.45437209443314, 35.612148199326924), (-74.35516601861214, 35.81056035096893), (-74.13195234801489, 35.95936946470042), (-73.83433412055189, 36.083377059476675), (-73.56151741204414, 36.157781616342426), (-72.7926703244314, 36.75301807126843), (-72.71826576756564, 37.025834779776176), (-72.84227336234188, 37.29865148828392), (-72.5942581727894, 37.472262120970676), (-72.32144146428163, 37.64587275365743), (-72.17263235055013, 37.819483386344174), (-71.8998156420424, 38.04269705694143), (-71.47818981980313, 38.16670465171768), (-71.18057159234013, 38.19150617067293), (-70.9077548838324, 38.19150617067293), (-70.53573209950363, 38.09230009485193), (-70.16370931517488, 37.96829250007568), (-69.84128956875665, 37.844284905299425), (-69.41966374651739, 37.79468186738893), (-69.02283944323338, 37.79468186738893), (-68.72522121577039, 37.869086424254675), (-68.27879387457588, 37.918689462165176), (-67.78276349547087, 37.893887943209926), (-67.26193159741064, 37.918689462165176), (-66.81550425621612, 37.96829250007568), (-66.29467235815588, 38.09230009485193), (-65.94745109278239, 38.19150617067293), (-65.69943590322987, 38.38991832231493), (-65.57542830845362, 38.53872743604643), (-65.27781008099063, 38.61313199291218), (-65.10419944830386, 38.73713958768843), (-64.98019185352763, 38.811544144554176), (-64.73217666397514, 38.93555173933043), (-63.83932198158612, 40.27483376291393), (-63.41769615934688, 40.250032243958685), (-62.97126881815237, 40.00201705440618), (-62.50003995800262, 39.62999427007743), (-62.10321565471863, 39.233169966793426), (-61.68158983247937, 38.93555173933043), (-61.35917008606111, 38.761941106643675), (-61.03675033964288, 38.712338068733175), (-60.78873515009036, 38.73713958768843), (-60.639926036358865, 38.78674262559893), (-60.59032299844838, 39.00995629619618), (-60.639926036358865, 39.08436085306193), (-61.061551858598115, 39.33237604261443), (-61.45837616188213, 39.48118515634593), (-61.904803503076614, 39.50598667530118), (-62.351230844271115, 39.70439882694318), (-62.54964299591313, 39.87800945962993), (-62.67365059068936, 40.02681857336143), (-62.822459704420865, 40.250032243958685), (-62.82245970442088, 40.32443680082443), (-62.92166578024187, 40.49804743351118), (-62.822459704420865, 40.74606262306368), (-62.62404755277888, 41.01887933157143), (-62.326429325315864, 41.24209300216869), (-62.028811097852866, 41.31649755903443), (-61.63198679456888, 41.465306672765934), (-61.33436856710586, 41.465306672765934), (-61.086353377553365, 41.26689452112393), (-60.813536669045625, 41.01887933157143), (-60.44151388471686, 40.57245199037693), (-60.06949110038811, 40.10122313022718), (-59.72226983501463, 39.75400186485368), (-59.15183489904386, 39.62999427007743), (-58.755010595759856, 39.53078819425643), (-58.234178697699626, 39.60519275112218), (-58.23417869769961, 39.60519275112218), (-57.71334679963936, 39.60519275112218), (-57.34132401531062, 39.60519275112218), (-57.018904268892356, 39.729200345898434), (-56.994102749937106, 40.10122313022718), (-57.06850730680287, 40.34923831977968), (-57.49013312904211, 40.52284895246643), (-57.93656047023661, 40.721261104108436), (-58.085369583968124, 40.89487173679518), (-58.283781735610106, 41.21729148321343), (-58.35818629247586, 41.490108191721184), (-58.35818629247587, 41.63891730545268), (-58.333384773520606, 41.86213097604993), (-58.13497262187861, 41.961337051870935), (-57.83735439441562, 41.961337051870935), (-57.46533161008686, 42.010940089781435), (-57.06850730680286, 41.83732945709468), (-56.795690598295124, 41.614115786497436), (-56.448469332921604, 41.39090211590018), (-56.101248067548106, 41.192489964258186), (-55.828431359040366, 40.99407781261618)]
        # lons = [point[0] for point in points]
        # lats = [point[1] for point in points]
        
        # ax1.plot(lons, lats, color='red', transform=transform['data'], zorder=1000)
        # ax2.plot(lons, lats, color='red', transform=transform['data'], zorder=1000)

        # subplot 1
        # if depth == 0:
        # ax1.contour(ds1_depth['lon'], ds1_depth['lat'], mag_r, [0.771667], colors='k', linewidths=3, transform=ccrs.PlateCarree(), zorder=100)
        # ax2.contour(ds2_depth['lon'], ds2_depth['lat'], mag_g, [0.771667], colors='k', linewidths=3, transform=ccrs.PlateCarree(), zorder=100)    

        # Save figure
        fig.savefig(save_file_q, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
        _register(save_file_q)
        if colorbar:
            cb.remove()
            
        # Delete contour handles and remove colorbar axes to use figure
        s1.lines.remove(), s2.lines.remove()
        remove_quiver_handles(ax1), remove_quiver_handles(ax2)
        m1.remove()
        m2.remove()

def plot_model_region_comparison_streamplot_idalia(ds1, ds2, region,
                                                bathy=None,
                                                argo=None,
                                                gliders=None,
                                                currents=None,
                                                eez=False,
                                                cols=6,
                                                transform=dict(map=proj['map'], 
                                                                data=proj['data']
                                                                ),
                                                path_save=os.getcwd(),
                                                figsize=(14,8),
                                                dpi=150,
                                                colorbar=True,
                                                overwrite=False, 
                                                legend=True,
                                                ):

    # basin = tracks.TrackDataset(basin='north_atlantic', include_btk=True)

    time = pd.to_datetime(ds1.time.data)
    extent = region['extent']
    cdict = region['currents']
    
    grid = """
    RG
    """
    # Add loop current contour from WHO Group
    # fname = '/Users/mikesmith/Downloads/GOM22 Fronts/2022-09-04_fronts.mat'
    # data = loadmat(fname)

    # Iterate through the variables to be plotted for each region. 
    # This dict contains information on what variables and depths to plot. 
    for depth in cdict['depths']:
        print(f"Plotting currents @ {depth}m")
        ds1_depth = ds1.sel(depth=depth)

        try:
            ds2_depth = ds2.sel(depth=depth, method='nearest')
        except:
            ds2_depth = ds2
        
        # Plot currents with magnitude and direction
        quiver_dir = path_save / f"currents_{depth}m" / time.strftime('%Y/%m')
        os.makedirs(quiver_dir, exist_ok=True)

        # Generate descriptive filename
        sname = f'{region["folder"]}_{time.strftime("%Y-%m-%dT%H%M%SZ")}_currents-{depth}m_{ds1.model.lower()}-vs-{ds2.model.lower()}'
        save_file_q = quiver_dir / f"{sname}.png"

        # Check if filename already exists
        if save_file_q.is_file():
            if not overwrite:
                print(f"{sname} exists. Overwrite: False. Skipping.")
                continue
            else:
                print(f"{sname} exists. Overwrite: True. Replotting.")

        # Convert u and v radial velocities to magnitude
        _, mag_r = uv2spdir(ds1_depth['u'], ds1_depth['v'])
        _, mag_g = uv2spdir(ds2_depth['u'], ds2_depth['v'])

        # Initialize qargs dictionary for input into contour plot of magnitude
        qargs = {}
        qargs['transform'] = transform['data']
        qargs['cmap'] = cmocean.cm.speed
        qargs['extend'] = "max"

        levels = currents_colorbar_levels(cdict, depth)
        if levels is not None:
            qargs['levels'] = levels

        # Initialize figure
        fig, _ = plt.subplot_mosaic(
            grid,
            figsize=figsize,
            layout="constrained",
            subplot_kw={
                'projection': proj['map']
                },
            gridspec_kw={
                # set the height ratios between the rows
                # "height_ratios": [4, 1],
                # set the width ratios between the columns
                # # "width_ratios": [1],
                },
            )
        axs = fig.axes
        ax1 = axs[0] # rtofs
        ax2 = axs[1] # gofs
        # ax3 = axs[2] # legend for argo/gliders

        # Set map extents
        ax1.set_extent(extent)
        ax2.set_extent(extent)

        # Make the map pretty  
        add_features(ax1)# zorder=0)
        add_features(ax2)# zorder=0)
        if bathy:       
            try:
                add_bathymetry(ax1,
                            bathy.longitude.values, 
                            bathy.latitude.values, 
                            bathy.z.values,
                            levels=(-1000, -100),
                            zorder=1.5
                            )

                add_bathymetry(ax2,
                            bathy.longitude.values, 
                            bathy.latitude.values, 
                            bathy.z.values,
                            levels=(-1000, -100),
                            zorder=1.5
                            )
            except ValueError:
                print("Bathymetry deeper than specified levels.")
        add_ticks(ax1, extent)
        add_ticks(ax2, extent, label_left=False, label_right=True)

        # Plot gliders and argo floats
        rargs = {}
        rargs['argo'] = argo
        rargs['gliders'] = gliders
        rargs['transform'] = transform['data']  
        plot_regional_assets(ax1, **rargs)
        plot_regional_assets(ax2, **rargs)

        # Label the subplots
        ax1.set_title(ds1.model.upper(), fontsize=16, fontweight="bold")
        ax2.set_title(ds2.model.upper(), fontsize=16, fontweight="bold")

        # plot_hurricane_track(ax1, time, basin, storm_id="AL102023")
        # plot_hurricane_track(ax2, time, basin, storm_id="AL102023")
        # AL102023 Idalia
        # AL092024 Helene
        # AL142024 Milton

        # # Add EddyWatch Fronts
        # for ax in [ax1, ax2]:
        #     fronts = []
        #     for item in data['BZ_all'][0]:
        #         loop_y = item['y'].T
        #         loop_x = item['x'].T

        #         hf = ax.plot(loop_x, loop_y,
        #                     linestyle=item['LineStyle'][0],
        #                     color='black',
        #                     linewidth=3, 
        #                     transform=ccrs.PlateCarree(), 
        #                     zorder=120
        #                     )
        #         fronts.append(hf)

        #         # Add arrows
        #         start_lon = item['bx'].T
        #         start_lat = item['by'].T
        #         end_lon = item['tx'].T
        #         end_lat = item['ty'].T

        #         for count, _ in enumerate(start_lon):
        #             ax.arrow(
        #                 start_lon[count][0],
        #                 start_lat[count][0],
        #                 end_lon[count][0]-start_lon[count][0],
        #                 end_lat[count][0]-start_lat[count][0],
        #                 linewidth=0, 
        #                 head_width=0.2,
        #                 shape='full', 
        #                 fc='black', 
        #                 ec='black',
        #                 transform=ccrs.PlateCarree(),
        #                 zorder=130,
        #                 )
        # fronts.reverse()

        # Deal with the third axes
        h, l = ax2.get_legend_handles_labels()  # get labels and handles from ax1

        h_n = h #+ fronts
        l_n = l #+ ["EddyWatch - 1.5 knots (Active)", "EddyWatch - Eddy Remnants"]
        
        # if (len(h) > 0) & (len(l) > 0):
        #     ax3.legend(h_n, l_n, ncol=cols, loc='center', fontsize=8)

        #     # Add title to legend
        #     t0 = []
        #     if isinstance(argo, pd.DataFrame):
        #         if not argo.empty:
        #             t0.append(argo.index.min()[1])

        #     if isinstance(gliders, pd.DataFrame):
        #         if not gliders.empty:
        #             t0.append(gliders.index.min()[1])

        #     if len(t0) > 0:
        #         t0 = min(t0).strftime('%Y-%m-%d %H:00:00')
        #     else:
        #         t0 = None
        #     legstr = f'Glider/Argo Search Window: {str(t0)} to {str(time)}'
        #     ax3.set_title(legstr, loc="center", fontsize=9, fontweight="bold", style="italic")
        #     # plt.figtext(0.5, 0.001, legstr, ha="center", fontsize=10, fontweight='bold')
        # ax3.set_axis_off()

        # fig.tight_layout()
        # fig.subplots_adjust(top=0.88, wspace=.001)
        
        # Filled contour for each model variable
        m1 = ax1.contourf(ds1_depth["lon"], ds1_depth["lat"], mag_r, **qargs)
        m2 = ax2.contourf(ds2_depth["lon"], ds2_depth["lat"], mag_g, **qargs)

        # Set coarsening configs to a variable
        if 'coarsen' in cdict:
            coarsen = region['currents']['coarsen']
        else:
            coarsen['rtofs'] = 1
            coarsen['gofs'] = 1

        # Add streamlines
        s1 = map_add_currents(ax1, ds1_depth, coarsen=coarsen["rtofs"], **currents["kwargs"])
        s2 = map_add_currents(ax2, ds2_depth, coarsen=coarsen["gofs"], **currents["kwargs"])

        # Add EEZ
        if eez:
            eez1 = map_add_eez(ax1, zorder=10)
            eez2 = map_add_eez(ax2, zorder=10)

        if colorbar:
            cb = fig.colorbar(m1, ax=axs[:2], orientation="horizontal", shrink=.95, aspect=80)#, shrink=0.7, aspect=20*0.7)
            # cb = add_colorbar(axs[:2], m1, location="bottom")
            cb.ax.tick_params(labelsize=12)
            cb.set_label(f'Magnitude (m/s)', fontsize=12, fontweight="bold")

        # Create a string for the title of the plot
        title_time = time.strftime("%Y-%m-%d %H:%M:%S")
        title = f"Currents ({depth} m) - {title_time}\n"
        plt.suptitle(title, fontsize=22, fontweight="bold")

        # subplot 1
        # if depth == 0:
        # ax1.contour(ds1_depth['lon'], ds1_depth['lat'], mag_r, [0.771667], colors='k', linewidths=3, transform=ccrs.PlateCarree(), zorder=100)
        # ax2.contour(ds2_depth['lon'], ds2_depth['lat'], mag_g, [0.771667], colors='k', linewidths=3, transform=ccrs.PlateCarree(), zorder=100)    

        # Save figure
        fig.savefig(save_file_q, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
        _register(save_file_q)
        if colorbar:
            cb.remove()
            
        # Delete contour handles and remove colorbar axes to use figure
        s1.lines.remove(), s2.lines.remove()
        remove_quiver_handles(ax1), remove_quiver_handles(ax2)
        m1.remove()
        m2.remove()


def salinity_max(ds, extent, region_name,
                 limits=None,
                 bathy=None,
                 argo=None,
                 gliders=None,
                 eez=False,
                 cols=6,
                 path_save=os.getcwd(), 
                 transform=dict(map=ccrs.Mercator(), 
                                data=ccrs.PlateCarree()
                                ), 
                 figsize=(14,8),
                 dpi=150,
                 overwrite=False):
    
    # Convert ds.time value to a normal datetime
    time = pd.to_datetime(ds.time.values)
    
    # Formatter for time
    tstr_title = time.strftime('%Y-%m-%d %H:%M:%S')
    tstr_folder = time.strftime('%Y-%m-%dT%H%M%SZ')
    year = time.strftime("%Y")
    month = time.strftime("%m")

    # Generate filename
    fname = f"{path_save.name}_{tstr_folder}_salinity_max_{ds.model.lower()}.png"

    # Append salinity_max, year, and month to path_save
    path_save = path_save / 'salinity_max' / year / month

    save_file = path_save / fname
    
    if save_file.is_file():
        if not overwrite:
            print(f"{save_file} exists. Overwrite: False. Skipping.")
            return
        else:
            print(f"{save_file} exists. Overwrite: True. Replotting.")
        
    # Make sure path_save exists
    os.makedirs(path_save, exist_ok=True)
    
    print(f"Plotting Salinity Max of {region_name} at {tstr_title}")
    
    # Get the maximum salinity over the dimension 'depth'
    smax = ds['salinity'].max("depth")

    # Get the depth that the maximum salinity occurs at.
    # We find the indexes of the salinity maximum using the .argmax() method.
    # We use the .isel() method to select the depths that the salinity max occured.
    smax_depth = ds['salinity'].idxmax("depth")

    # Initialize figure    
    fig, _ = plt.subplot_mosaic(
        """
        RG
        LL
        """,
        figsize=figsize,
        layout="constrained",
        subplot_kw={
            'projection': transform['map']
            },
        gridspec_kw={
            # set the height ratios between the rows
            "height_ratios": [4, 1],
            # set the width ratios between the columns
            # # "width_ratios": [1],
            },
        )
    axs = fig.axes
    ax1 = axs[0] # rtofs
    ax2 = axs[1] # gofs
    ax3 = axs[2] # legend for argo/gliders

    # Plot gliders and argo floats
    rargs = {}
    rargs['argo'] = argo
    rargs['gliders'] = gliders
    rargs['transform'] = transform['data']  
    
    for ax in [ax1, ax2]:
        ax.set_extent(extent)

        # Add features to both map axes. Land, water, coastlines, etc.
        add_features(ax)
        
        # Add bathymetry lines
        if bathy:
            add_bathymetry(ax,
                           bathy.longitude.values, 
                           bathy.latitude.values, 
                           bathy.elevation.values,
                           levels=(-1000, -100),
                           zorder=1.5
                           )
        # Add eez lines
        if eez:
            map_add_eez(ax, color='white', zorder=10)

        plot_regional_assets(ax, **rargs)

    # Add ticks
    add_ticks(ax1, extent, label_left=True)
    add_ticks(ax2, extent, label_left=False, label_right=True)

    # Deal with the third axes
    h, l = ax1.get_legend_handles_labels()  # get labels and handles from ax1
    if (len(h) > 0) & (len(l) > 0):
        
        # Add handles to legend
        ax3.legend(h, l, ncol=cols, loc='center', fontsize=8)

        # Add title to legend
        t0 = []
        if isinstance(argo, pd.DataFrame):
            if not argo.empty:
                t0.append(argo.index.min()[1])

        if isinstance(gliders, pd.DataFrame):
            if not gliders.empty:
                t0.append(gliders.index.min()[1])

        if len(t0) > 0:
            t0 = min(t0).strftime('%Y-%m-%d %H:00:00')
        else:
            t0 = None
        legstr = f'Glider/Argo Search Window: {t0} to {str(time)}'
        ax3.set_title(legstr, loc="center", fontsize=9, fontweight="bold", style='italic')
    ax3.set_axis_off()

    # Calculate contours
    if limits:
        salt_min = limits[0]
        salt_max = limits[1]
        salt_stride = limits[2]
    else:
        # Calculate the colorbar limits automatically
        percentiles = [.25, .75]
        salinity_quantile = smax.quantile(percentiles)
        salt_min = np.floor(salinity_quantile[0])
        salt_max = np.ceil(salinity_quantile[1])
        salt_stride = .1

    # Calculate salinity contours
    levels = np.arange(
        salt_min,
        salt_max+salt_stride,
        salt_stride
        )

    # Calculate depth contours
    depths = np.arange(40, 200, 20)

    # Salinity Max Plot
    h1 = ax1.contourf(smax['lon'], smax['lat'], smax,
                        levels=levels, 
                        extend="both",
                        cmap=cmocean.cm.haline,
                        transform=transform['data'])

    # Salinity Max Depth Plot
    h2 = ax2.contourf(smax_depth['lon'], smax_depth['lat'], smax_depth, 
                        levels=depths,
                        extend="both",
                        cmap=cmocean.cm.deep,
                        transform=transform['data'])
    
    # Add colorbar to first axes
    cb = add_colorbar(ax1, h1)
    cb.ax.tick_params(labelsize=10)
    cb.set_label(f'Salinity', fontsize=11, fontweight="bold")
    
    # Add colorbar to second axes
    cb = add_colorbar(ax2, h2)
    cb.ax.tick_params(labelsize=10)
    cb.set_label(f'Depth (m)', fontsize=11, fontweight="bold")

    # Set title for each axes
    ax1.set_title("Salinity Maximum", fontsize=16, fontweight='bold')
    ax2.set_title("Depth of Salinity Maximum", fontsize=16, fontweight='bold')
    fig.suptitle(f"{ds.model.upper()} - {time.strftime(tstr_title)}", fontweight="bold", fontsize=20)

    # # Hide x labels and tick labels for top plots and y ticks for right plots.
    # for axs in ax.flat:
    #     axs.label_inner()

    # fig.tight_layout()
    # fig.subplots_adjust(top=0.95)
    
    export_fig(path_save, fname, dpi=dpi)
    plt.close()

def plot_storm_track(ax, storm, time, zorder=90, proj=proj['data']):
    cone = storm['cone'][time]
    storm_lon = storm['track'].lon
    storm_lat = storm['track'].lat
    
    #Plot cone
    # cone_2d = cone
    cone_2d = ndimage.gaussian_filter(cone, sigma=0.5, order=0)

    # # # Cone shading
    # ax.contourf(cone_2d['lon2d'], cone_2d['lat2d'], cone_2d, [0.9,1.1], 
    #             colors=['#ffffff', '#ffffff'],
    #             alpha=.25,
    #             zorder=zorder+1,
    #             transform=proj)

    # Cone outline
    ax.contour(cone_2d['lon2d'], cone_2d['lat2d'], cone_2d, [0.9], 
                linewidths=1.5,
                colors=['k'],
                zorder=zorder+1,
                transform=proj)

    #Plot forecast center line & account for dateline crossing
    ax.plot(cone['center_lon'], cone['center_lat'],
            # color='g-o',
            'g-o',
            linewidth=8.0,
            zorder=1600,
            transform=proj
            )

    #Plot previous track
    ax.plot(storm_lon, storm_lat, color='red',
            # linestyle='dotted',
            linewidth=8,
            # zorder=zorder+1,
            zorder=1600,
            transform=proj)

def salinity_max_comparison(ds1, ds2, extent, region_name,
                            limits=None,
                            bathy=None,
                            argo=None,
                            gliders=None,
                            eez=False,
                            cols=6,
                            path_save=os.getcwd(), 
                            transform=dict(map=ccrs.Mercator(), 
                                           data=ccrs.PlateCarree()), 
                            figsize=(14,8),
                            dpi=150,
                            overwrite=False,
                            storms=None):
    
    # Convert ds.time value to a normal datetime
    time = pd.to_datetime(ds1.time.values)
    
    # Formatter for time
    tstr_title = time.strftime('%Y-%m-%d %H:%M:%S')
    tstr_folder = time.strftime('%Y-%m-%dT%H%M%SZ')
    year = time.strftime("%Y")
    month = time.strftime("%m")

    # Generate filename
    fname_max = f"{path_save.name}_{tstr_folder}_salinity_max_{ds1.model.lower()}-{ds2.model.lower()}.png"
    fname_depth = f"{path_save.name}_{tstr_folder}_salinity_max_{ds1.model.lower()}-{ds2.model.lower()}-depth.png"

    # Append salinity_max, year, and month to path_save
    path_save = path_save / 'salinity_max' / year / month

    save_file = path_save / fname_max
    
    if save_file.is_file():
        if not overwrite:
            print(f"{save_file} exists. Overwrite: False. Skipping.")
            return
        else:
            print(f"{save_file} exists. Overwrite: True. Replotting.")
        
    # Make sure path_save exists
    os.makedirs(path_save, exist_ok=True)
    
    print(f"Plotting Salinity Max of {region_name} at {tstr_title}")
    
    # Get the maximum salinity over the dimension 'depth'
    smax1 = ds1['salinity'].max("depth")
    smax2 = ds2['salinity'].max("depth")

    # Initialize figure    
    fig, _ = plt.subplot_mosaic(
        """
        RG
        LL
        """,
        figsize=figsize,
        layout="constrained",
        subplot_kw={
            'projection': transform['map']
            },
        gridspec_kw={
            # set the height ratios between the rows
            "height_ratios": [4, 1],
            # set the width ratios between the columns
            # # "width_ratios": [1],
            },
        )
    axs = fig.axes
    ax1 = axs[0] # rtofs
    ax2 = axs[1] # gofs
    ax3 = axs[2] # legend for argo/gliders

    ax1.set_extent(extent)
    ax2.set_extent(extent)

    # Argo/Glider Data Dicts
    rargs = {}
    rargs['argo'] = argo
    rargs['gliders'] = gliders
    rargs['transform'] = transform['data']
    

    for ax in [ax1, ax2]:
        # Make the map pretty  
        add_features(ax)# zorder=0)
        
        # Add features to both map axes. Land, water, coastlines, etc.
        add_features(ax)

        # Add bathymetry lines
        # if bathy:
        #     add_bathymetry(ax,
        #                    bathy.longitude.values, 
        #                    bathy.latitude.values, 
        #                    bathy.elevation.values,
        #                    levels=(-1000, -100),
        #                    zorder=1.5
        #                    )
            
        # Add eez lines
        # if eez:
            # map_add_eez(ax, color='white', zorder=10, linewidth=1)

        # Plot gliders and argo floats 
        plot_regional_assets(ax, **rargs)

        # if storms:
        #     for s in storms.keys():
        #         storms['track']
        #         plot_storm_track(ax, lon, lat, cone)
                
    # Add ticks
    add_ticks(ax1, extent, label_left=True)
    add_ticks(ax2, extent, label_left=False, label_right=True)

    # Deal with the third axes
    h, l = ax1.get_legend_handles_labels()  # get labels and handles from ax1
    if (len(h) > 0) & (len(l) > 0):
        
        # Add handles to legend
        ax3.legend(h, l, ncol=cols, loc='center', fontsize=8)

        # Add title to legend
        t0 = []
        if isinstance(argo, pd.DataFrame):
            if not argo.empty:
                t0.append(argo.index.min()[1])

        if isinstance(gliders, pd.DataFrame):
            if not gliders.empty:
                t0.append(gliders.index.min()[1])

        if len(t0) > 0:
            t0 = min(t0).strftime('%Y-%m-%d %H:00:00')
        else:
            t0 = None
        legstr = f'Glider/Argo Search Window: {t0} to {str(time)}'
        ax3.set_title(legstr, loc="center", fontsize=9, fontweight="bold", style='italic')
    ax3.set_axis_off()

    # Calculate contours
    if limits:
        salt_min = limits[0]
        salt_max = limits[1]
        salt_stride = limits[2]
    else:
        # Calculate the colorbar limits automatically
        percentiles = [.25, .75]
        salinity_quantile = smax1.quantile(percentiles)
        salt_min = np.floor(salinity_quantile[0])
        salt_max = np.ceil(salinity_quantile[1])
        salt_stride = .1

    # Calculate salinity contours
    levels = np.arange(
        salt_min,
        salt_max+salt_stride,
        salt_stride
        )

    # Salinity Max Plot
    h1 = ax1.contourf(smax1['lon'], smax1['lat'], smax1,
                      levels=levels, 
                      extend="both",
                      cmap=cmocean.cm.haline,
                      transform=transform['data'])

    h2 = ax2.contourf(smax2['lon'], smax2['lat'], smax2,
                      levels=levels, 
                      extend="both",
                      cmap=cmocean.cm.haline,
                      transform=transform['data'])

    # Add colorbar to first axes
    cb = fig.colorbar(h1, ax=axs[:2], orientation="horizontal", shrink=.95, aspect=80)#, shrink=0.7, aspect=20*0.7)
    cb.ax.tick_params(labelsize=10)
    cb.set_label('Salinity', fontsize=11, fontweight="bold")
    
    # Set title for each axes
    ax1.set_title(f"{ds1.model.upper()}", fontsize=16, fontweight='bold')
    ax2.set_title(f"{ds2.model.upper()}", fontsize=16, fontweight='bold')
    fig.suptitle(f"Salinity Maximum - {time.strftime(tstr_title)}", fontweight="bold", fontsize=20)
    
    export_fig(path_save, fname_max, dpi=dpi)

    # Remove handles so we can reuse figure
    # Delete contour handles 
    h1.remove() # axes 1
    h2.remove() # axes 2

    cb.remove()

    # Get the depth that the maximum salinity occurs at.
    # We find the indexes of the salinity maximum using the .argmax() method.
    # We use the .isel() method to select the depths that the salinity max occured.
    smax1_depth = ds1['salinity'].idxmax("depth")
    smax2_depth = ds2['salinity'].idxmax("depth")

    # Calculate depth contours
    depths = np.arange(40, 200, 20)
    
    # Salinity Max Depth Plot
    h1 = ax1.contourf(smax1_depth['lon'], smax1_depth['lat'], smax1_depth, 
                      levels=depths,
                      extend="both",
                      cmap=cmocean.cm.deep,
                      transform=transform['data'])
    h2 = ax2.contourf(smax2_depth['lon'], smax2_depth['lat'], smax2_depth, 
                      levels=depths,
                      extend="both",
                      cmap=cmocean.cm.deep,
                      transform=transform['data'])

    # Add colorbar to first axes
    cb = fig.colorbar(h1, ax=axs[:2], orientation="horizontal", shrink=.95, aspect=80)#, shrink=0.7, aspect=20*0.7)
    cb.ax.tick_params(labelsize=10)
    cb.set_label('Depth (m)', fontsize=11, fontweight="bold")
    
    # Set title for each axes
    ax1.set_title(f"{ds1.model.upper()}", fontsize=16, fontweight='bold')
    ax2.set_title(f"{ds2.model.upper()}", fontsize=16, fontweight='bold')
    fig.suptitle(f"Depth of Salinity Maximum - {time.strftime(tstr_title)}", fontweight="bold", fontsize=20)
    
    export_fig(path_save, fname_depth, dpi=dpi)
    
    plt.close()


def plot_ohc(ds1, ds2, extent, region_name,
             limits=None,
             bathy=None,
             argo=None,
             gliders=None,
             eez=False,
             cols=6,
             path_save=os.getcwd(),
             transform=dict(map=ccrs.Mercator(),
                            data=ccrs.PlateCarree()
                            ),
             figsize=(14,8),
             dpi=150,
             overwrite=False,
             storms=None,
             forecasts=None,
             ):

    # Convert ds.time value to a normal datetime
    time = pd.to_datetime(ds1.time.values)
    time2 = pd.to_datetime(ds2.time.values)
    
    # Formatter for time
    tstr_title = time.strftime('%Y-%m-%d %HZ')
    tstr_folder = time.strftime('%Y-%m-%dT%H%M%SZ')
    year = time.strftime("%Y")
    month = time.strftime("%m")

    # Generate filename
    fname = f"{path_save.name}_{tstr_folder}_heat_content_{ds1.model.lower()}-{ds2.model.lower()}.png"

    # Append salinity_max, year, and month to path_save
    path_save = path_save / 'ocean_heat_content' / year / month

    save_file = path_save / fname
    
    if save_file.is_file():
        if not overwrite:
            print(f"{save_file} exists. Overwrite: False. Skipping.")
            return
        else:
            print(f"{save_file} exists. Overwrite: True. Replotting.")    
    
    # Make sure path_save exists
    os.makedirs(path_save, exist_ok=True)
    
    tstr_title = time.strftime('%Y-%m-%d %H:%M:%S')

    print(f"Plotting Ocean Heat Content of {region_name} at {tstr_title}")

    # Initialize figure
    fig, _ = plt.subplot_mosaic(
        """
        RG
        LL
        """,
        figsize=figsize,
        layout="constrained",
        subplot_kw={
            'projection': transform['map']
            },
        gridspec_kw={
            # set the height ratios between the rows
            "height_ratios": [4, 1],
            # set the width ratios between the columns
            # # "width_ratios": [1],
            },
        )
    axs = fig.axes
    ax1 = axs[0] # rtofs
    ax2 = axs[1] # gofs
    ax3 = axs[2] # legend for argo/gliders

    # Set map extent
    ax1.set_extent(extent)
    ax2.set_extent(extent)

    # Add features to both map axes
    add_features(ax1)
    add_features(ax2)

    # Add bathymetry lines
    if bathy:
        try:
            add_bathymetry(ax1,
                           bathy.longitude.values,
                           bathy.latitude.values,
                           bathy.z.values,
                           levels=(-1000, -100),
                           zorder=1.5)
            add_bathymetry(ax2,
                           bathy.longitude.values,
                           bathy.latitude.values,
                           bathy.z.values,
                           levels=(-1000, -100),
                           zorder=1.5)
        except ValueError:
            print("Bathymetry deeper than specified levels.")

    # Add ticks
    add_ticks(ax1, extent, label_left=True)
    add_ticks(ax2, extent, label_left=False, label_right=True)

    # Setup keyword arguments dictionary for plot_regional_assets
    rargs = {}
    rargs['argo'] = argo
    rargs['gliders'] = gliders
    rargs['transform'] = transform['data']
    plot_regional_assets(ax1, **rargs)
    plot_regional_assets(ax2, **rargs)

    # Add Guam/Palau markers
    if region_name == 'Guam':
        add_location_markers([ax1, ax2])

    # Calculate contours
    if limits:
        ohc_min = limits[0]
        ohc_max = limits[1]
        ohc_stride = limits[2]
    else:
        # Calculate the colorbar limits automatically
        percentiles = [.25, .75]
        quantile = ds1['ohc'].quantile(percentiles)
        ohc_min = np.floor(quantile[0])
        ohc_max = np.ceil(quantile[1])
        ohc_stride = 10

    # Calculate salinity contours
    levels = np.arange(
        ohc_min,
        ohc_max+ohc_stride,
        ohc_stride
        )

    cmap = cmocean.cm.thermal

    # Ocean Heat Content Plot
    h1 = ax1.contourf(ds1['lon'], ds1['lat'], ds1['ohc'],
                      levels=levels, 
                      extend="max",
                      cmap=cmap,
                      transform=transform['data'])
    h3 = ax1.contour(ds1['lon'], 
                     ds1['lat'], 
                     ds1['ohc'], 
                     [60],
                     linestyles='-',
                     colors=['silver'],
                     linewidths=1,
                     alpha=1,
                     transform=ccrs.PlateCarree(),
                     zorder=101)


    # Ocean Heat Content Plot
    h2 = ax2.contourf(ds2['lon'], ds2['lat'], ds2['ohc'], 
                      levels=levels,
                      extend="max",
                      cmap=cmap,
                      transform=transform['data']
                      )
    ax2.contour(ds2['lon'], 
                ds2['lat'], 
                ds2['ohc'], 
                [60],
                linestyles='-',
                colors=['silver'],
                linewidths=1,
                alpha=1,
                transform=ccrs.PlateCarree(),
                zorder=101)
    h0 = []
    l0 = []
    
    h0.append(mlines.Line2D([], [], linestyle='-', color='silver', alpha=1, linewidth=1))
    l0.append('60 kJ cm-2')
    # h0.append(mlines.Line2D([], [], linestyle='-', color='white', alpha=1, linewidth=1))
    # l0.append('Past 5 days')
    leg1 = ax1.legend(h0, l0, loc='upper left', fontsize=9)
    leg2 = ax2.legend(h0, l0, loc='upper left', fontsize=9)

    # Deal with the third axes
    h, l = ax1.get_legend_handles_labels()  # get labels and handles from ax1
    if (len(h) > 0) & (len(l) > 0):
        # h.append(mlines.Line2D([], [], linestyle='-', color='silver', alpha=1, linewidth=1))
        # l.append('60 kJ cm-2')
        # h.append(mlines.Line2D([], [], linestyle='-', color='white', alpha=1, linewidth=1))
        # l.append('Tracks - Past 5 days')
        # h.append()
        
        # Add handles to legend
        ax3.legend(h, l, ncol=cols, loc='center', fontsize=8)

        # Add title to legend
        t0 = []
        if isinstance(argo, pd.DataFrame):
            if not argo.empty:
                t0.append(argo.index.min()[1])

        if isinstance(gliders, pd.DataFrame):
            if not gliders.empty:
                t0.append(gliders.index.min()[1])

        if len(t0) > 0:
            t0 = min(t0).strftime('%Y-%m-%d %H:00:00')
        else:
            t0 = None
        legstr = f'Glider/Argo Search Window: {t0} to {str(time)}'
        ax3.set_title(legstr, loc="center", fontsize=9, fontweight="bold", style='italic')
    ax3.set_axis_off()
    # plt.gca().add_artist(leg1)
    # plt.gca().add_artist(leg2)

    leg1.set_zorder(10001)
    leg2.set_zorder(10001)    
    
    # Add colorbar to first axes
    cb = fig.colorbar(h1, ax=axs[:2], orientation="horizontal", shrink=.95, aspect=80)#, shrink=0.7, aspect=20*0.7)
    cb.ax.tick_params(labelsize=12)
    cb.set_label('kJ/cm^2', fontsize=12, fontweight="bold")

    # Add EEZ
    if eez:
        map_add_eez(ax1, color='white', zorder=10)
        map_add_eez(ax2, color='white', zorder=10)

    # Set title for each axes
    # Each subtitle shows the true time of its own data (e.g. NESDIS may be a
    # day behind the requested time). Note tstr_title above is already a
    # formatted string, so it can't be reused as a strftime format.
    tfmt = '%Y-%m-%d %H:%M:%S'
    ax1.set_title(f"{ds1.model.upper()} - {time.strftime(tfmt)}", fontsize=16, fontweight='bold')
    ax2.set_title(f"{ds2.model.upper()} - {time2.strftime(tfmt)}", fontsize=16, fontweight='bold')
    fig.suptitle("Ocean Heat Content\n", fontweight="bold", fontsize=22)

    if storms and forecasts:
        from ioos_model_comparisons.plotting_hurricanes import plot_storms
        for ax in [ax1, ax2]:
            plot_storms(ax, storms, forecasts, zorder=80)


    # # Hide x labels and tick labels for top plots and y ticks for right plots.
    # for axs in ax.flat:
    #     axs.label_inner()

    # fig.tight_layout()
    # fig.subplots_adjust(top=0.95)
    print("Saving figure...")
    print(f"Figure saved to {save_file}")
    
    export_fig(path_save, fname, dpi=dpi)
    plt.close()

# import pandas as pd

def plot_ohc_single(ds1, extent, region_name,
             limits=None,
             bathy=None,
             argo=None,
             gliders=None,
             eez=False,
             cols=6,
             path_save=os.getcwd(), 
             transform=dict(map=ccrs.Mercator(), 
                            data=ccrs.PlateCarree()
                            ), 
             figsize=(14,8),
             dpi=150,
             overwrite=False,
             storms=None,
             basin=None,  # ADD THIS PARAMETER - pass your tropycal basin object
             plot_hurricanes=True,  # ADD THIS PARAMETER - toggle automatic hurricane plotting
             hurricane_lookback_days=5,  # ADD THIS PARAMETER - how far back to look for active storms
             xticks = [-85, -80, -75, -70, -65, -60],
             yticks = [10, 15, 20, 25]
             ):
    from pandas import to_datetime, DataFrame
    
    # Convert ds.time value to a normal datetime
    time = to_datetime(ds1.time.values)
    
    # Formatter for time
    tstr_title = time.strftime('%Y-%m-%d %HZ')
    tstr_folder = time.strftime('%Y-%m-%dT%H%M%SZ')
    year = time.strftime("%Y")
    month = time.strftime("%m")

    # Generate filename
    fname = f"{path_save.name}_{tstr_folder}_heat_content_{ds1.model.lower()}.png"

    # Append salinity_max, year, and month to path_save
    path_save = path_save / 'ocean_heat_content' / year / month

    save_file = path_save / fname
    
    if save_file.is_file():
        if not overwrite:
            print(f"{save_file} exists. Overwrite: False. Skipping.")
            return
        else:
            print(f"{save_file} exists. Overwrite: True. Replotting.")    
    
    # Make sure path_save exists
    os.makedirs(path_save, exist_ok=True)
    
    print(f"Plotting Ocean Heat Content of {region_name} at {tstr_title}")
 

    # Adjust the figure size to create more space at the bottom
    fig = plt.figure(figsize=figsize)  # Adjusted figure size

    # Create main plot axes
    ax1 = fig.add_subplot(1, 1, 1, projection=proj['map'])


    # Create an additional axes for the legend at the bottom
    # ax3 = fig.add_axes([0.1, 0.05, 0.8, 0.05])  # Adjust these values as needed

    # extent = [-90.1, -79.9, 18.99, 31.01]

    create(extent, ax=ax1, ticks=False)
        
    if bathy:       
        add_bathymetry(ax1,
                        bathy.longitude.values, 
                        bathy.latitude.values, 
                        bathy.z.values,
                        levels=(-1000, -100),
                        zorder=1.5
                        )
    # Add eez lines
    # if eez:
    # map_add_eez(ax1, color='black', zorder=10, linestyle='-', linewidth=2)

    # levels = [-8000, -1000, -100, 0]
    # colors = ['cornflowerblue', cfeature.COLORS['water'], 'lightsteelblue']
    # cs = ax1.contourf(bathy['longitude'], bathy['latitude'], bathy['z'], levels, colors=colors, transform=ccrs.PlateCarree(), ticks=False)

    # proxy = [plt.Rectangle((0, 0), 1, 1, fc=pc.get_facecolor()[0]) for pc in cs.collections]
    # proxy.reverse()
    # first_legend = ax1.legend(proxy, ["0-100m", "100-1000m", "1000+m"], loc='upper right', title='Depth')
    # first_legend.set_zorder(10000)
    # ax1.add_artist(first_legend)

    # Setup keyword arguments dictionary for plot_regional_assets
    rargs = {}
    rargs['argo'] = argo
    rargs['gliders'] = gliders
    rargs['transform'] = transform['data']
    rargs['argo_size'] = 5
    rargs['glider_size'] = 7.5
    
    # Plot gliders and argo floats
    # plot_regional_assets(ax1, **rargs)
    plot_regional_assets_single_color(ax1, time=time, **rargs)
    import cartopy.mpl.ticker as cticker

    # Calculate gridline locations based on xticks and yticks
    xmin, xmax = min(xticks), max(xticks)
    ymin, ymax = min(yticks), max(yticks)

    # Generate gridlines at 5-degree intervals
    xlocs = np.arange(xmin, xmax + 5, 5)
    ylocs = np.arange(ymin, ymax + 5, 5)

    # Add gridlines at every 5 degree without labels
    gl = ax1.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=False,
        linestyle="--",
        color="black",
        alpha=0.5,
        xlocs=xlocs,
        ylocs=ylocs,
        )
    
    # gl.xlocator = cticker.LongitudeLocator(nbins=5)  # Or specify base=5
    # gl.ylocator = cticker.LatitudeLocator(nbins=5)   # Or specify base=5
    gl.set_zorder(9.99)

    # Calculate minor tick positions in degrees
    lon_minor = np.arange(np.round(extent[0]), np.round(extent[1])+1, 1)
    lat_minor = np.arange(np.round(extent[2]), np.round(extent[3])+1, 1)

    # Remove positions that coincide with major ticks
    # lon_minor = [x for x in lon_minor if x not in xticks]
    # lat_minor = [y for y in lat_minor if y not in yticks]

    # Set major ticks using FixedLocator (avoids projection coordinate issues)
    ax1.set_xticks(xticks, crs=ccrs.PlateCarree())
    ax1.set_yticks(yticks, crs=ccrs.PlateCarree())

    # Set minor ticks using FixedLocator (avoids projection coordinate issues)
    ax1.set_xticks(lon_minor, minor=True, crs=ccrs.PlateCarree())
    ax1.set_yticks(lat_minor, minor=True, crs=ccrs.PlateCarree())

    ax1.xaxis.set_major_formatter(cticker.LongitudeFormatter())
    ax1.xaxis.set_minor_formatter(cticker.LongitudeFormatter())

    ax1.yaxis.set_major_formatter(cticker.LatitudeFormatter())
    ax1.yaxis.set_minor_formatter(cticker.LatitudeFormatter())

    # Add ticks to all 4 sides
    ax1.tick_params(axis='both', which='major', labelsize=12, direction='out', 
                    length=7, width=2, top=True, right=True, labeltop=False, labelright=False)
    ax1.tick_params(axis='both', which='minor', direction='out', 
                    length=3, width=1, top=True, right=True, labeltop=False, labelright=False, labelleft=False, labelbottom=False)
    

    # ax1.xaxis.set_minor_locator(MultipleLocator(1))
    # ax1.yaxis.set_minor_locator(MultipleLocator(1))
    
    for tick in ax1.xaxis.get_majorticklabels():
        tick.set_fontweight('bold')
    for tick in ax1.yaxis.get_majorticklabels():
        tick.set_fontweight('bold')

    # Calculate contours
    if limits:
        ohc_min = limits[0]
        ohc_max = limits[1]
        ohc_stride = limits[2]
    else:
        # Calculate the colorbar limits automatically
        percentiles = [.25, .75]
        quantile = ds1['ohc'].quantile(percentiles)
        ohc_min = np.floor(quantile[0])
        ohc_max = np.ceil(quantile[1])
        ohc_stride = 10
    # ohc_stride = 10

    # Calculate salinity contours
    levels = np.arange(
        ohc_min,
        ohc_max+ohc_stride,
        ohc_stride
        )

    cmap = cmocean.cm.thermal

    # # Ocean Heat Content Plot
    h1 = ax1.contourf(ds1['lon'], ds1['lat'], ds1['ohc'],
                      levels=levels, 
                      extend="max",
                      cmap=cmap,
                      transform=transform['data'])
    
    h3 = ax1.contour(ds1['lon'], 
                     ds1['lat'], 
                     ds1['ohc'], 
                     [60],
                     linestyles='-',
                     colors=['silver'],
                     linewidths=1,
                     alpha=1,
                     transform=ccrs.PlateCarree(),
                     zorder=101)
    
    # Add legend
    h0 = []
    l0 = []

    # Lime Green triangle for gliders
    h0.append(mlines.Line2D([], [], marker='^', color='limegreen', markeredgecolor='black', linestyle='None', markersize=7.5))
    l0.append('Glider (Latest Position)')

    # White track line for past 5 days
    h0.append(mlines.Line2D([], [], linestyle='-', color='white', linewidth=2))
    l0.append('Glider Track (Past 5 days)')

    # Dark pink circle for Argo floats
    h0.append(mlines.Line2D([], [], marker='o', color='deeppink', markeredgecolor='black', linestyle='None', markersize=5))
    l0.append('Argo (Latest Position)')

    # White circles for Argo floats for past 5 days
    h0.append(mlines.Line2D([], [], marker='o', color='white', markeredgecolor='black', linestyle='None', markersize=5))
    l0.append('Argo (Past 5 days)')

    h0.append(mlines.Line2D([], [], linestyle='-', color='silver', alpha=1, linewidth=2))
    l0.append('60 kJ/cm$^2$')

    # legend_cols = max(2, min(cols, len(h0)))
    legend = ax1.legend(
        h0,
        l0,
        loc='upper left',
        bbox_to_anchor=(0.09, 1.001),
        # ncol=legend_cols,
        fontsize=9,
        frameon=True,
        fancybox=False,
        borderpad=0.3,
        handlelength=1.4,
        columnspacing=1.5,
        # labelspacing=0.25,
    )
    ax1.add_artist(legend)
    legend.get_frame().set_facecolor("0.85")
    legend.get_frame().set_edgecolor("0.3")
    legend.get_frame().set_alpha(0.95)
    legend.set_zorder(10001)

    # Add colorbar to first axes
    cb = fig.colorbar(h1, ax=ax1, orientation="vertical", shrink=.95, aspect=20)#, shrink=0.7, aspect=20*0.7)
    # cb = fig.colorbar(h1, ax=ax1, orientation="vertical", shrink=.8, aspect=20)#, shrink=0.7, aspect=20*0.7)
    
    cb.ax.tick_params(labelsize=12)

    # Set colorbar label
    label = 'OHC (kJ/cm$^2$)'
    cb.set_label(label, fontsize=12, fontweight="bold")

    # Set title for each axes
    title_str = f"Ocean Heat Content (OHC) - {ds1.model.upper()} - {time.strftime(tstr_title)}"
    # title_str = f" Hurricane Beryl - RU29"
    ax1.set_title(title_str, fontsize=18, fontweight='bold', pad=20)  # Add pad parameter

    # AUTOMATIC HURRICANE DETECTION AND PLOTTING
    if plot_hurricanes and basin is not None:
        try:
            plot_active_hurricanes(
                ax1, 
                time=time, 
                extent=extent, 
                basin=basin,
                markersize=60,  # or None to use automatic sizing
                lookback_days=hurricane_lookback_days,
                lookahead_days=1
            )
        except Exception as e:
            print(f"Warning: Could not plot hurricanes: {e}")
               # NOAA color mapping for each storm type/category
    # From: 
    type_colors = {
        "TD": '#808080',  # Dark Gray for Tropical Depression
        "TS": '#FFCC00',  # Yellow for Tropical Storm
        "C1": '#FF9900',  # Light Orange for Category 1
        "C2": '#FF6600',  # Dark Orange for Category 2
        "C3": '#FF0000',  # Red for Category 3
        "C4": '#990000',  # Dark Red for Category 4
        "C5": '#660066'   # Purple for Category 5
    }

    # Add legend for storm categories
    handles = []
    for stype, color in type_colors.items():
        # Determine a representative wind speed for each storm category
        if stype == "TD":
            wind_speed = 30
        elif stype == "TS":
            wind_speed = 50
        elif stype == "C1":
            wind_speed = 75
        elif stype == "C2":
            wind_speed = 90
        elif stype == "C3":
            wind_speed = 105
        elif stype == "C4":
            wind_speed = 125
        elif stype == "C5":
            wind_speed = 145

        # Use tcmarkers.tc_marker to get the appropriate marker
        marker = tcmarkers.tc_marker(wind_speed)

        # Create the legend handle
        handles.append(plt.Line2D(
            [0], [0], 
            marker=marker, 
            color='w', 
            label=stype,
            markerfacecolor=color, 
            markeredgecolor='black', 
            markersize=10, 
            linestyle='none',
        ))
    
    leg = ax1.legend(
        handles=handles,
        title="Storm\nCategory",
        loc='upper left',
        bbox_to_anchor=(0.0, 1.001),
        fontsize=8,
        handleheight=2,
        handletextpad=1,
        framealpha=0.95,
        borderpad=0.3,
        labelspacing=1.45
    )
    leg.get_frame().set_facecolor("0.85")
    leg.get_frame().set_edgecolor("0.3")
    leg.get_title().set_multialignment('center')

    # ax.add_artist(leg)
    leg.set_zorder(100001)
    print("Saving figure...")

    fig.tight_layout(rect=[0, 0.02, 1, 0.90])
    fig.subplots_adjust(top=0.92, bottom=0.08)
    # fig.subplots_adjust(top=0.80)
    # After creating your plot
    for spine in ax1.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1)
        spine.set_edgecolor('black')
        spine.set_zorder(100)  # Ensure border renders on top
    export_fig(path_save, fname, dpi=dpi)
    plt.close()

def plot_ohc_three_panel(ohc_rtofs, ohc_comp, extent, region_name, comp_model_name, ctime,
                         bathy=None,
                         argo=None,
                         gliders=None,
                         eez=False,
                         path_save=os.getcwd(),
                         transform=proj,
                         figsize=(14, 7),
                         dpi=150,
                         overwrite=False,
                         ohc_min=0,
                         ohc_max=150,
                         ohc_stride=10,
                         diff_lim=30,
                         xticks=None,
                         yticks=None,
                         storms=None,
                         forecasts=None,
                         ):
    """
    Three-panel OHC figure: RTOFS | comparison model | difference (RTOFS - comp).

    Parameters
    ----------
    ohc_rtofs : xr.DataArray
        2-D OHC for RTOFS on its native curvilinear grid.
        Must have 'lon' and 'lat' as coordinates.
    ohc_comp : xr.DataArray
        2-D OHC for comparison model already regridded to the RTOFS grid.
    extent : list  [lon_min, lon_max, lat_min, lat_max]
    comp_model_name : str  e.g. 'ESPC' or 'COPERNICUS'
    ctime : pd.Timestamp
    """
    tstr_title = ctime.strftime("%Y-%m-%d %H:%M:%S")
    tstr_folder = ctime.strftime("%Y-%m-%dT%H%M%SZ")
    year = ctime.strftime("%Y")
    month = ctime.strftime("%m")

    comp_lower = comp_model_name.lower()
    fname = f"{region_name}_{tstr_folder}_ohc_rtofs-{comp_lower}-diff.png"
    path_save = Path(path_save) / "ocean_heat_content" / "three_panel" / comp_lower / year / month
    save_file = path_save / fname

    if save_file.is_file() and not overwrite:
        print(f"{save_file} exists. Overwrite: False. Skipping.")
        return

    os.makedirs(path_save, exist_ok=True)
    print(f"Plotting OHC three-panel ({comp_model_name}) for {region_name} at {tstr_title}")

    ohc_levels = np.arange(ohc_min, ohc_max + ohc_stride, ohc_stride)
    diff_levels = np.arange(-diff_lim, diff_lim + 10, 10)
    diff = ohc_rtofs - ohc_comp

    fig, axes = plt.subplots(
        1, 3,
        figsize=figsize,
        subplot_kw={"projection": transform["map"]},
        squeeze=False,
    )
    axes = axes.ravel()

    panels = [
        ("RTOFS", ohc_rtofs, cmocean.cm.thermal),
        (comp_model_name, ohc_comp, cmocean.cm.thermal),
        ("RTOFS − " + comp_model_name, diff, cmocean.cm.balance),
    ]

    handles = {}
    for idx, (ax, (label, data, cmap)) in enumerate(zip(axes, panels)):
        create(extent, ax=ax, ticks=False)

        for spine in ax.spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(2)

        if bathy is not None:
            add_bathymetry(
                ax,
                bathy.longitude.values,
                bathy.latitude.values,
                bathy.z.values if hasattr(bathy, "z") else bathy.elevation.values,
                levels=(-1000, -100),
                zorder=1.5,
            )

        rargs = {'argo': argo, 'gliders': gliders, 'transform': transform['data']}
        plot_regional_assets_single_color(ax, time=ctime, **rargs)

        def _auto_ticks(lo, hi):
            span = hi - lo
            stride = 5 if span > 15 else 2 if span > 8 else 1
            start = np.ceil(lo / stride) * stride
            end = np.floor(hi / stride) * stride
            minor_stride = stride / 2
            minor_start = np.ceil(lo / minor_stride) * minor_stride
            minor_end = np.floor(hi / minor_stride) * minor_stride
            return (np.arange(start, end + 0.001, stride),
                    np.arange(minor_start, minor_end + 0.001, minor_stride))

        _xticks, _xticks_minor = (xticks, None) if xticks is not None else _auto_ticks(extent[0], extent[1])
        _yticks, _yticks_minor = (yticks, None) if yticks is not None else _auto_ticks(extent[2], extent[3])

        _xstride = float(_xticks[1] - _xticks[0]) if len(_xticks) > 1 else 5.0
        _ystride = float(_yticks[1] - _yticks[0]) if len(_yticks) > 1 else 5.0

        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False,
                          linestyle="--", color="black", alpha=0.5)
        gl.xlocator = plt.MultipleLocator(_xstride)
        gl.ylocator = plt.MultipleLocator(_ystride)
        gl.set_zorder(9000)

        ax.set_xticks(_xticks, crs=ccrs.PlateCarree())
        ax.set_yticks(_yticks, crs=ccrs.PlateCarree())
        if _xticks_minor is not None:
            ax.set_xticks(_xticks_minor, minor=True, crs=ccrs.PlateCarree())
        if _yticks_minor is not None:
            ax.set_yticks(_yticks_minor, minor=True, crs=ccrs.PlateCarree())
        ax.xaxis.set_major_formatter(cticker.LongitudeFormatter())
        ax.yaxis.set_major_formatter(cticker.LatitudeFormatter())
        ax.tick_params(axis='both', which='minor', direction='out', length=6, width=1)
        ax.tick_params(axis='x', which='both', top=True, labeltop=False)
        ax.tick_params(axis='y', which='both', right=True, labelright=False)

        if idx == 0:
            ax.tick_params(axis='both', which='major', labelsize=12, direction='out',
                           length=6, width=1, labelleft=True, labelright=False,
                           labelbottom=True, labeltop=False)
        elif idx == 1:
            ax.tick_params(axis='both', which='major', labelsize=12, direction='out',
                           length=6, width=1, labelleft=False, labelright=False,
                           labelbottom=True, labeltop=False)
        elif idx == 2:
            ax.tick_params(axis='both', which='major', labelsize=12, direction='out',
                           length=6, width=1, labelleft=False, labelright=True,
                           labelbottom=True, labeltop=False)

        if data["lon"].ndim == 1 and data["lat"].ndim == 1:
            lon_grid, lat_grid = np.meshgrid(data["lon"], data["lat"])
        else:
            lon_grid = data["lon"]
            lat_grid = data["lat"]

        if idx < 2:
            levels = ohc_levels
        else:
            levels = diff_levels

        h = ax.contourf(
            lon_grid, lat_grid, data,
            levels=levels, extend="both", cmap=cmap,
            transform=transform["data"],
        )
        handles[idx] = h

        if idx < 2:
            # 60 kJ/cm² reference contour
            ax.contour(lon_grid, lat_grid, data, [60],
                       linestyles='-', colors=['silver'],
                       linewidths=1.5, transform=transform["data"], zorder=101)

        if eez:
            map_add_eez(ax, color="white", zorder=120, linestyle="-", linewidth=0.5)

        if storms and forecasts:
            from ioos_model_comparisons.plotting_hurricanes import plot_storms
            plot_storms(ax, storms, forecasts, zorder=80)

        ax.set_title(label, fontsize=16, fontweight="bold", pad=6)

    fig.tight_layout(rect=[0, 0.10, 1, 0.95], w_pad=1.5)

    # OHC colorbar (panels 0 & 1) — added after tight_layout so steal is symmetric
    cb1 = fig.colorbar(handles[0], ax=axes[:2], orientation="horizontal",
                       fraction=0.03, pad=0.1, aspect=40)
    cb1.ax.tick_params(labelsize=11)
    cb1.set_label("kJ cm⁻²", fontsize=12, fontweight="bold")

    # Difference colorbar (panel 2)
    cb2 = fig.colorbar(handles[2], ax=axes[2], orientation="horizontal",
                       fraction=0.03, pad=0.1, aspect=20)
    cb2_stride = 20 if diff_lim >= 50 else 10
    cb2.set_ticks(np.arange(-diff_lim, diff_lim + cb2_stride, cb2_stride))
    cb2.ax.tick_params(labelsize=11)
    cb2.set_label("kJ cm⁻²", fontsize=12, fontweight="bold")

    # Position suptitle just above the actual axes top so it's tight regardless
    # of the region's aspect ratio (wide regions produce shorter axes).
    axes_top = max(ax.get_position().y1 for ax in axes)
    fig.suptitle(f"Ocean Heat Content — {tstr_title}", fontsize=18, fontweight="bold",
                 y=axes_top + 0.08)

    export_fig(path_save, fname, dpi=dpi)
    plt.close()


def plot_ohc_all_models(ohc_rtofs, ohc_espc, ohc_cmems, extent, region_name, ctime,
                        bathy=None,
                        argo=None,
                        gliders=None,
                        eez=False,
                        path_save=os.getcwd(),
                        transform=proj,
                        figsize=(18, 7),
                        dpi=150,
                        overwrite=False,
                        ohc_min=0,
                        ohc_max=150,
                        ohc_stride=10,
                        xticks=None,
                        yticks=None,
                        location_marker=None,
                        bathy_contour_labels=True,
                        ):
    """
    Three-panel OHC figure showing all models side by side: RTOFS | ESPC | CMEMS.

    Parameters
    ----------
    ohc_rtofs : xr.DataArray
        2-D OHC for RTOFS on its native curvilinear grid.
    ohc_espc : xr.DataArray or None
        2-D OHC for ESPC regridded to the RTOFS grid.
    ohc_cmems : xr.DataArray or None
        2-D OHC for CMEMS regridded to the RTOFS grid.
    extent : list  [lon_min, lon_max, lat_min, lat_max]
    region_name : str
    ctime : pd.Timestamp
    """
    tstr_title = ctime.strftime("%Y-%m-%d %H:%M:%S")
    tstr_folder = ctime.strftime("%Y-%m-%dT%H%M%SZ")
    year = ctime.strftime("%Y")
    month = ctime.strftime("%m")

    fname = f"{region_name}_{tstr_folder}_ohc_rtofs-espc-cmems.png"
    save_path = Path(path_save) / "ocean_heat_content" / year / month
    save_file = save_path / fname

    if save_file.is_file() and not overwrite:
        print(f"{save_file} exists. Overwrite: False. Skipping.")
        return

    os.makedirs(save_path, exist_ok=True)
    print(f"Plotting OHC three-model panel for {region_name} at {tstr_title}")

    ohc_levels = np.arange(ohc_min, ohc_max + ohc_stride, ohc_stride)

    panels = [
        ("RTOFS", ohc_rtofs),
        ("ESPC", ohc_espc),
        ("CMEMS", ohc_cmems),
    ]
    # Only include panels where data is available
    panels = [(label, data) for label, data in panels if data is not None]
    n_panels = len(panels)

    fig, axes = plt.subplots(
        1, n_panels,
        figsize=(figsize[0] * n_panels / 3, figsize[1]),
        subplot_kw={"projection": transform["map"]},
        squeeze=False,
    )
    axes = axes.ravel()

    handles = {}
    for idx, (ax, (label, data)) in enumerate(zip(axes, panels)):
        create(extent, ax=ax, ticks=False)

        for spine in ax.spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(2)

        if bathy is not None:
            try:
                bathy_elev = bathy.z.values if hasattr(bathy, "z") else bathy.elevation.values
                bathy_levels = (-1000, -100)
                if bathy_contour_labels:
                    add_bathymetry(
                        ax,
                        bathy.longitude.values,
                        bathy.latitude.values,
                        bathy_elev,
                        levels=bathy_levels,
                        zorder=1.5,
                    )
                else:
                    lons_b, lats_b = np.meshgrid(bathy.longitude.values, bathy.latitude.values)
                    ax.contour(lons_b, lats_b, bathy_elev, bathy_levels,
                               linewidths=0.75, alpha=0.5, colors='k',
                               transform=transform['data'], zorder=1.5)
            except (TypeError, Exception) as e:
                logger.warning(f"Bathymetry render failed for panel {label}: {e}")

        if eez:
            map_add_eez(ax, color="white", zorder=10, linestyle="-", linewidth=1.5)

        rargs = {'argo': argo, 'gliders': gliders, 'transform': transform['data']}
        plot_regional_assets_single_color(ax, time=ctime, **rargs)

        def _auto_ticks(lo, hi):
            span = hi - lo
            stride = 10 if span > 30 else 5 if span > 15 else 2 if span > 8 else 1
            start = np.ceil(lo / stride) * stride
            end = np.floor(hi / stride) * stride
            minor_stride = stride / 2
            minor_start = np.ceil(lo / minor_stride) * minor_stride
            minor_end = np.floor(hi / minor_stride) * minor_stride
            return (np.arange(start, end + 0.001, stride),
                    np.arange(minor_start, minor_end + 0.001, minor_stride))

        _xticks, _xticks_minor = (xticks, None) if xticks is not None else _auto_ticks(extent[0], extent[1])
        _yticks, _yticks_minor = (yticks, None) if yticks is not None else _auto_ticks(extent[2], extent[3])

        _xstride = float(_xticks[1] - _xticks[0]) if len(_xticks) > 1 else 5.0
        _ystride = float(_yticks[1] - _yticks[0]) if len(_yticks) > 1 else 5.0

        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False,
                          linestyle="--", color="black", alpha=0.5)
        gl.xlocator = plt.MultipleLocator(_xstride)
        gl.ylocator = plt.MultipleLocator(_ystride)
        gl.set_zorder(9000)

        ax.set_xticks(_xticks, crs=ccrs.PlateCarree())
        ax.set_yticks(_yticks, crs=ccrs.PlateCarree())
        if _xticks_minor is not None:
            ax.set_xticks(_xticks_minor, minor=True, crs=ccrs.PlateCarree())
        if _yticks_minor is not None:
            ax.set_yticks(_yticks_minor, minor=True, crs=ccrs.PlateCarree())
        ax.xaxis.set_major_formatter(cticker.LongitudeFormatter())
        ax.yaxis.set_major_formatter(cticker.LatitudeFormatter())
        ax.tick_params(axis='both', which='minor', direction='out', length=6, width=1)
        ax.tick_params(axis='x', which='both', top=True, labeltop=False)
        ax.tick_params(axis='y', which='both', right=True, labelright=False)

        labelleft = idx == 0
        labelright = idx == n_panels - 1
        ax.tick_params(axis='both', which='major', labelsize=12, direction='out',
                       length=6, width=1, labelleft=labelleft, labelright=labelright,
                       labelbottom=True, labeltop=False)
        for axis in (ax.xaxis, ax.yaxis):
            for tick in axis.get_major_ticks():
                tick.label1.set_fontweight('bold')
                tick.label2.set_fontweight('bold')
            for tick in axis.get_minor_ticks():
                tick.label1.set_fontweight('bold')
                tick.label2.set_fontweight('bold')

        if data["lon"].ndim == 1 and data["lat"].ndim == 1:
            lon_grid, lat_grid = np.meshgrid(data["lon"], data["lat"])
        else:
            lon_grid = data["lon"]
            lat_grid = data["lat"]

        h = ax.contourf(
            lon_grid, lat_grid, data,
            levels=ohc_levels, extend="both", cmap=cmocean.cm.thermal,
            transform=transform["data"],
        )
        handles[idx] = h

        # 60 kJ/cm² reference contour
        ax.contour(lon_grid, lat_grid, data, [60],
                   linestyles='-', colors=['silver'],
                   linewidths=1.5, transform=transform["data"], zorder=101)

        if location_marker is not None:
            # A dict (one marker) or a list of dicts; each may set 'marker'.
            markers = location_marker if isinstance(location_marker, list) else [location_marker]
            h_markers = []
            for m in markers:
                h_marker, = ax.plot(
                    m['lon'], m['lat'],
                    marker=m.get('marker', 'D'), markersize=9,
                    markeredgecolor='red', markeredgewidth=2,
                    color='None',
                    transform=transform["data"],
                    zorder=10000,
                    label=m.get('label', ''),
                )
                h_markers.append(h_marker)
            leg = ax.legend(handles=h_markers, loc='lower right', fontsize=10,
                            framealpha=0.8, edgecolor='black')
            leg.set_zorder(10000)

        ax.set_title(label, fontsize=16, fontweight="bold", pad=6)

    fig.tight_layout(rect=[0, 0.10, 1, 0.95], w_pad=1.5)

    # Shared colorbar across all panels
    cb = fig.colorbar(handles[0], ax=axes[:n_panels], orientation="horizontal",
                      fraction=0.03, pad=0.1, aspect=60)
    cb.ax.tick_params(labelsize=11)
    cb.set_label("kJ cm⁻²", fontsize=12, fontweight="bold")

    axes_top = max(ax.get_position().y1 for ax in axes)
    fig.suptitle(f"Ocean Heat Content — {tstr_title}", fontsize=18, fontweight="bold",
                 y=axes_top + 0.08)

    export_fig(save_path, fname, dpi=dpi)
    plt.close()


def plot_sss_three_panel(sss_rtofs, sss_comp, extent, region_name, comp_model_name, ctime,
                         u_rtofs=None, v_rtofs=None,
                         u_comp=None, v_comp=None,
                         bathy=None,
                         argo=None,
                         gliders=None,
                         eez=False,
                         path_save=os.getcwd(),
                         transform=proj,
                         figsize=(14, 7),
                         dpi=150,
                         overwrite=False,
                         sss_min=30,
                         sss_max=38,
                         sss_stride=0.5,
                         diff_lim=3,
                         quiver_coarsen=8,
                         xticks=None,
                         yticks=None,
                         ):
    """
    Three-panel SSS figure: RTOFS | comparison model | difference (RTOFS - comp).
    Surface current vectors are overlaid on the first two panels when u/v are provided.

    Parameters
    ----------
    sss_rtofs : xr.DataArray
        2-D surface salinity for RTOFS on its native curvilinear grid.
        Must have 'lon' and 'lat' as coordinates.
    sss_comp : xr.DataArray
        2-D surface salinity for comparison model already regridded to the RTOFS grid.
    u_rtofs, v_rtofs : xr.DataArray, optional
        2-D surface current components for RTOFS (same grid as sss_rtofs).
    u_comp, v_comp : xr.DataArray, optional
        2-D surface current components for comparison model (regridded to RTOFS grid).
    extent : list  [lon_min, lon_max, lat_min, lat_max]
    comp_model_name : str  e.g. 'CMEMS' or 'ESPC'
    ctime : pd.Timestamp
    quiver_coarsen : int
        Spatial coarsening factor for quiver arrows (applied to x/y dims).
    """
    tstr_title = ctime.strftime("%Y-%m-%d %H:%M:%S")
    tstr_folder = ctime.strftime("%Y-%m-%dT%H%M%SZ")
    year = ctime.strftime("%Y")
    month = ctime.strftime("%m")

    comp_lower = comp_model_name.lower()
    fname = f"{region_name}_{tstr_folder}_sss_rtofs-{comp_lower}-diff.png"
    path_save = Path(path_save) / "sea_surface_salinity" / "three_panel" / comp_lower / year / month
    save_file = path_save / fname

    if save_file.is_file() and not overwrite:
        print(f"{save_file} exists. Overwrite: False. Skipping.")
        return

    os.makedirs(path_save, exist_ok=True)
    print(f"Plotting SSS three-panel ({comp_model_name}) for {region_name} at {tstr_title}")

    sss_levels = np.arange(sss_min, sss_max + sss_stride, sss_stride)
    diff_stride = max(0.25, diff_lim / 12)
    diff_levels = np.arange(-diff_lim, diff_lim + diff_stride, diff_stride)
    diff = sss_rtofs - sss_comp

    fig, axes = plt.subplots(
        1, 3,
        figsize=figsize,
        subplot_kw={"projection": transform["map"]},
        squeeze=False,
    )
    axes = axes.ravel()

    panels = [
        ("RTOFS", sss_rtofs, u_rtofs, v_rtofs, cmocean.cm.haline),
        (comp_model_name, sss_comp, u_comp, v_comp, cmocean.cm.haline),
        ("RTOFS − " + comp_model_name, diff, None, None, cmocean.cm.balance),
    ]

    handles = {}
    for idx, (ax, (label, data, u, v, cmap)) in enumerate(zip(axes, panels)):
        create(extent, ax=ax, ticks=False)

        for spine in ax.spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(2)

        if bathy is not None:
            add_bathymetry(
                ax,
                bathy.longitude.values,
                bathy.latitude.values,
                bathy.z.values if hasattr(bathy, "z") else bathy.elevation.values,
                levels=(-1000, -100),
                zorder=1.5,
            )

        rargs = {'argo': argo, 'gliders': gliders, 'transform': transform['data']}
        plot_regional_assets_single_color(ax, time=ctime, **rargs)

        def _auto_ticks(lo, hi):
            span = hi - lo
            stride = 5 if span > 15 else 2 if span > 8 else 1
            start = np.ceil(lo / stride) * stride
            end = np.floor(hi / stride) * stride
            minor_stride = stride / 2
            minor_start = np.ceil(lo / minor_stride) * minor_stride
            minor_end = np.floor(hi / minor_stride) * minor_stride
            return (np.arange(start, end + 0.001, stride),
                    np.arange(minor_start, minor_end + 0.001, minor_stride))

        _xticks, _xticks_minor = (xticks, None) if xticks is not None else _auto_ticks(extent[0], extent[1])
        _yticks, _yticks_minor = (yticks, None) if yticks is not None else _auto_ticks(extent[2], extent[3])

        _xstride = float(_xticks[1] - _xticks[0]) if len(_xticks) > 1 else 5.0
        _ystride = float(_yticks[1] - _yticks[0]) if len(_yticks) > 1 else 5.0

        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False,
                          linestyle="--", color="black", alpha=0.5)
        gl.xlocator = plt.MultipleLocator(_xstride)
        gl.ylocator = plt.MultipleLocator(_ystride)
        gl.set_zorder(9000)

        ax.set_xticks(_xticks, crs=ccrs.PlateCarree())
        ax.set_yticks(_yticks, crs=ccrs.PlateCarree())
        if _xticks_minor is not None:
            ax.set_xticks(_xticks_minor, minor=True, crs=ccrs.PlateCarree())
        if _yticks_minor is not None:
            ax.set_yticks(_yticks_minor, minor=True, crs=ccrs.PlateCarree())
        ax.xaxis.set_major_formatter(cticker.LongitudeFormatter())
        ax.yaxis.set_major_formatter(cticker.LatitudeFormatter())
        ax.tick_params(axis='both', which='minor', direction='out', length=6, width=1)
        ax.tick_params(axis='x', which='both', top=True, labeltop=False)
        ax.tick_params(axis='y', which='both', right=True, labelright=False)

        if idx == 0:
            ax.tick_params(axis='both', which='major', labelsize=12, direction='out',
                           length=6, width=1, labelleft=True, labelright=False,
                           labelbottom=True, labeltop=False)
        elif idx == 1:
            ax.tick_params(axis='both', which='major', labelsize=12, direction='out',
                           length=6, width=1, labelleft=False, labelright=False,
                           labelbottom=True, labeltop=False)
        elif idx == 2:
            ax.tick_params(axis='both', which='major', labelsize=12, direction='out',
                           length=6, width=1, labelleft=False, labelright=True,
                           labelbottom=True, labeltop=False)

        if data["lon"].ndim == 1 and data["lat"].ndim == 1:
            lon_grid, lat_grid = np.meshgrid(data["lon"], data["lat"])
        else:
            lon_grid = data["lon"].values
            lat_grid = data["lat"].values

        levels = sss_levels if idx < 2 else diff_levels

        h = ax.contourf(
            lon_grid, lat_grid, data,
            levels=levels, extend="both", cmap=cmap,
            transform=transform["data"],
        )
        handles[idx] = h

        # Overlay surface current quivers on model panels (not the diff panel)
        if idx < 2 and u is not None and v is not None:
            try:
                # Coarsen for legible quiver density
                u_c = u.coarsen(x=quiver_coarsen, y=quiver_coarsen, boundary='trim').mean()
                v_c = v.coarsen(x=quiver_coarsen, y=quiver_coarsen, boundary='trim').mean()

                if u_c["lon"].ndim == 2:
                    q_lon = u_c["lon"].values
                    q_lat = u_c["lat"].values
                else:
                    q_lon, q_lat = np.meshgrid(u_c["lon"].values, u_c["lat"].values)

                angle, speed = uv2spdir(u_c.values, v_c.values)
                u_norm, v_norm = spdir2uv(np.ones_like(speed), angle, deg=True)

                ax.quiver(
                    q_lon, q_lat, u_norm, v_norm,
                    scale=90, headwidth=2.75, headlength=2.75, headaxislength=2.5,
                    color='black', alpha=0.6, transform=transform["data"],
                    zorder=110,
                )
            except Exception as qerr:
                print(f"  Quiver failed for panel {idx}: {qerr}")

        if eez:
            map_add_eez(ax, color="white", zorder=120, linestyle="-", linewidth=0.5)

        ax.set_title(label, fontsize=16, fontweight="bold", pad=6)

    fig.tight_layout(rect=[0, 0.10, 1, 0.95], w_pad=1.5)

    # SSS colorbar (panels 0 & 1)
    cb1 = fig.colorbar(handles[0], ax=axes[:2], orientation="horizontal",
                       fraction=0.03, pad=0.1, aspect=40)
    cb1.ax.tick_params(labelsize=11)
    cb1.set_label("PSU", fontsize=12, fontweight="bold")

    # Difference colorbar (panel 2)
    cb2 = fig.colorbar(handles[2], ax=axes[2], orientation="horizontal",
                       fraction=0.03, pad=0.1, aspect=20)
    cb2_stride = max(0.5, diff_lim / 6)
    cb2.set_ticks(np.arange(-diff_lim, diff_lim + cb2_stride, cb2_stride))
    cb2.ax.tick_params(labelsize=11)
    cb2.set_label("PSU", fontsize=12, fontweight="bold")

    axes_top = max(ax.get_position().y1 for ax in axes)
    has_currents = all(val is not None for val in [u_rtofs, v_rtofs, u_comp, v_comp])
    suptitle = "Sea Surface Salinity & Currents" if has_currents else "Sea Surface Salinity"
    fig.suptitle(f"{suptitle} — {tstr_title}", fontsize=18, fontweight="bold",
                 y=axes_top + 0.11)

    export_fig(path_save, fname, dpi=dpi)
    plt.close()


def plot_speed_diff_three_panel(ds_rtofs, ds_comp, extent, region_name, comp_model_name, ctime,
                                bathy=None,
                                argo=None,
                                gliders=None,
                                eez=False,
                                path_save=os.getcwd(),
                                transform=proj,
                                figsize=(14, 7),
                                dpi=150,
                                overwrite=False,
                                speed_min=0,
                                speed_max=1.5,
                                speed_stride=0.1,
                                diff_lim=None,
                                xticks=None,
                                yticks=None):
    """
    Three-panel speed figure: RTOFS | comparison model | difference (RTOFS - comp).

    The first two panels show current speed with current vectors overlaid. The
    third panel shows the speed-magnitude difference on the shared RTOFS grid.
    """
    tstr_title = ctime.strftime("%Y-%m-%d %H:%M:%S")
    tstr_folder = ctime.strftime("%Y-%m-%dT%H%M%SZ")
    year = ctime.strftime("%Y")
    month = ctime.strftime("%m")

    comp_lower = comp_model_name.lower()
    fname = f"{region_name}_{tstr_folder}_speed_rtofs-{comp_lower}-diff.png"
    path_save = Path(path_save) / "speed" / "three_panel_diff" / comp_lower / year / month
    save_file = path_save / fname

    if save_file.is_file() and not overwrite:
        print(f"{save_file} exists. Overwrite: False. Skipping.")
        return

    os.makedirs(path_save, exist_ok=True)
    print(f"Plotting speed three-panel ({comp_model_name}) for {region_name} at {tstr_title}")

    speed_rtofs = np.sqrt(ds_rtofs["u"] ** 2 + ds_rtofs["v"] ** 2)
    speed_comp = np.sqrt(ds_comp["u"] ** 2 + ds_comp["v"] ** 2)
    diff = speed_rtofs - speed_comp

    if diff_lim is None:
        diff_lim = speed_max

    speed_levels = np.arange(speed_min, speed_max + speed_stride, speed_stride)
    diff_stride = max(speed_stride, diff_lim / 6)
    diff_levels = np.arange(-diff_lim, diff_lim + diff_stride, diff_stride)

    fig, axes = plt.subplots(
        1, 3,
        figsize=figsize,
        subplot_kw={"projection": transform["map"]},
        squeeze=False,
    )
    axes = axes.ravel()

    panels = [
        ("RTOFS", ds_rtofs, speed_rtofs, cmocean.cm.speed),
        (comp_model_name, ds_comp, speed_comp, cmocean.cm.speed),
        ("RTOFS − " + comp_model_name, None, diff, cmocean.cm.balance),
    ]

    handles = {}
    for idx, (ax, (label, ds, data, cmap)) in enumerate(zip(axes, panels)):
        create(extent, ax=ax, ticks=False)

        for spine in ax.spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(2)

        if bathy is not None:
            add_bathymetry(
                ax,
                bathy.longitude.values,
                bathy.latitude.values,
                bathy.z.values if hasattr(bathy, "z") else bathy.elevation.values,
                levels=(-1000, -100),
                zorder=1.5,
            )

        rargs = {'argo': argo, 'gliders': gliders, 'transform': transform['data']}
        plot_regional_assets_single_color(ax, time=ctime, **rargs)

        _xticks_gl, _, _yticks_gl, _ = _auto_panel_ticks(extent, xticks=xticks, yticks=yticks)
        _xstride = float(_xticks_gl[1] - _xticks_gl[0]) if len(_xticks_gl) > 1 else 5.0
        _ystride = float(_yticks_gl[1] - _yticks_gl[0]) if len(_yticks_gl) > 1 else 5.0

        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False,
                          linestyle="--", color="black", alpha=0.5)
        gl.xlocator = plt.MultipleLocator(_xstride)
        gl.ylocator = plt.MultipleLocator(_ystride)
        gl.set_zorder(9000)

        _apply_panel_ticks(ax, idx, extent, xticks=xticks, yticks=yticks)

        if data["lon"].ndim == 1 and data["lat"].ndim == 1:
            lon_grid, lat_grid = np.meshgrid(data["lon"], data["lat"])
        else:
            lon_grid = data["lon"].values
            lat_grid = data["lat"].values

        levels = speed_levels if idx < 2 else diff_levels
        h = ax.contourf(
            lon_grid, lat_grid, data,
            levels=levels, extend="both", cmap=cmap,
            transform=transform["data"],
        )
        handles[idx] = h

        if idx < 2 and ds is not None:
            _plot_current_vectors(ax, ds, transform)

        if eez:
            map_add_eez(ax, color="white", zorder=120, linestyle="-", linewidth=0.5)

        ax.set_title(label, fontsize=16, fontweight="bold", pad=6)

    fig.tight_layout(rect=[0, 0.10, 1, 0.95], w_pad=1.5)

    cb1 = fig.colorbar(handles[0], ax=axes[:2], orientation="horizontal",
                       fraction=0.03, pad=0.1, aspect=40)
    cb1.ax.tick_params(labelsize=11)
    cb1.set_label("m/s", fontsize=12, fontweight="bold")

    cb2 = fig.colorbar(handles[2], ax=axes[2], orientation="horizontal",
                       fraction=0.03, pad=0.1, aspect=20)
    cb_tick_stride = diff_lim / 3  # ~7 ticks total, avoids crowding
    cb2.set_ticks(np.arange(-diff_lim, diff_lim + cb_tick_stride, cb_tick_stride))
    cb2.ax.tick_params(labelsize=11)
    cb2.set_label("m/s", fontsize=12, fontweight="bold")

    axes_top = max(ax.get_position().y1 for ax in axes)
    fig.suptitle(f"Surface Current Speed — {tstr_title}", fontsize=18, fontweight="bold",
                 y=axes_top + 0.11)

    export_fig(path_save, fname, dpi=dpi)
    plt.close()


def plot_ohc_anomaly(ds1, extent, region_name,
             limits=None,
             bathy=None,
             argo=None,
             gliders=None,
             eez=False,
             cols=6,
             path_save=os.getcwd(), 
             transform=dict(map=ccrs.Mercator(), 
                            data=ccrs.PlateCarree()
                            ), 
             figsize=(14,8),
             dpi=150,
             overwrite=False,
             storms=None,
             initial_time=None
             ):
    """
    Plot Ocean Heat Content Anomaly (difference from initial conditions)
    Uses a diverging red-blue colormap to show increases (red) and decreases (blue)
    
    Parameters
    ----------
    ds1 : xarray.Dataset
        Dataset containing 'ohc_anomaly' variable
    initial_time : pandas.Timestamp, optional
        The initial time for reference in the title
    ... (other parameters same as plot_ohc_single)
    """
    from pandas import to_datetime, DataFrame
    
    # Convert ds.time value to a normal datetime
    time = to_datetime(ds1.time.values)
    
    # Formatter for time
    tstr_title = time.strftime('%Y-%m-%d %HZ')
    tstr_folder = time.strftime('%Y-%m-%dT%H%M%SZ')
    year = time.strftime("%Y")
    month = time.strftime("%m")

    # Generate filename for anomaly
    fname = f"{path_save.name}_{tstr_folder}_heat_content_anomaly_{ds1.model.lower()}.png"

    # Append to path_save
    path_save = path_save / 'ocean_heat_content_anomaly' / year / month

    save_file = path_save / fname
    
    if save_file.is_file():
        if not overwrite:
            print(f"{save_file} exists. Overwrite: False. Skipping.")
            return
        else:
            print(f"{save_file} exists. Overwrite: True. Replotting.")    
    
    # Make sure path_save exists
    os.makedirs(path_save, exist_ok=True)
    
    print(f"Plotting Ocean Heat Content Anomaly of {region_name} at {tstr_title}")

    # Adjust the figure size to create more space at the bottom
    fig = plt.figure(figsize=figsize)

    # Create main plot axes
    ax1 = fig.add_subplot(1, 1, 1, projection=proj['map'])

    create(extent, ax=ax1, ticks=False)
        
    if bathy:       
        add_bathymetry(ax1,
                        bathy.longitude.values, 
                        bathy.latitude.values, 
                        bathy.z.values,
                        levels=(-1000, -100),
                        zorder=1.5
                        )

    # Setup keyword arguments dictionary for plot_regional_assets
    rargs = {}
    rargs['argo'] = argo
    rargs['gliders'] = gliders
    rargs['transform'] = transform['data']  
    
    # Plot gliders and argo floats
    plot_regional_assets(ax1, **rargs)
    
    import cartopy.mpl.ticker as cticker

    # Add gridlines at every 1 degree without labels
    gl = ax1.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=False,
        linestyle="--",
        color="black",
        alpha=0.5,
    )
    gl.xlocator = plt.MultipleLocator(1)
    gl.ylocator = plt.MultipleLocator(1)
    gl.set_zorder(9.99)

    # Manually add labeled ticks
    ax1.set_xticks([-85, -80, -75, -70, -65, -60], crs=ccrs.PlateCarree())
    ax1.xaxis.set_major_formatter(cticker.LongitudeFormatter())
    ax1.xaxis.set_minor_formatter(cticker.LongitudeFormatter())
    
    ax1.set_yticks([10, 15, 20, 25], crs=ccrs.PlateCarree())
    ax1.yaxis.set_major_formatter(cticker.LatitudeFormatter())
    ax1.yaxis.set_minor_formatter(cticker.LatitudeFormatter())

    # Add ticks to all 4 sides
    ax1.tick_params(axis='both', which='major', labelsize=12, direction='out', 
                    length=7, width=2, top=True, right=True, labeltop=False, labelright=False)
    ax1.tick_params(axis='both', which='minor', direction='out', 
                    length=3, width=1, top=True, right=True, labeltop=False, labelright=False, 
                    labelleft=False, labelbottom=False)
    
    # Calculate minor tick positions in degrees
    lon_minor = np.arange(extent[0], extent[1] + 1, 1)
    lat_minor = np.arange(extent[2], extent[3] + 1, 1)

    # Set minor ticks
    ax1.set_xticks(lon_minor, minor=True, crs=ccrs.PlateCarree())
    ax1.set_yticks(lat_minor, minor=True, crs=ccrs.PlateCarree())
    
    for tick in ax1.xaxis.get_majorticklabels():
        tick.set_fontweight('bold')
    for tick in ax1.yaxis.get_majorticklabels():
        tick.set_fontweight('bold')

    # ============================================================================
    # ANOMALY-SPECIFIC PLOTTING
    # ============================================================================
    
    # Use 'ohc_anomaly' variable for plotting
    anomaly_data = ds1['ohc_anomaly'] if 'ohc_anomaly' in ds1 else ds1['ohc']
    
    # Calculate contours for ANOMALIES (centered around zero)
    if limits:
        ohc_min = limits[0]
        ohc_max = limits[1]
        ohc_stride = limits[2]
    else:
        # For anomalies, calculate symmetric limits around zero
        abs_max = np.nanmax(np.abs(anomaly_data.values))
        
        # Round to nice numbers
        if abs_max < 10:
            abs_max = np.ceil(abs_max)
        elif abs_max < 50:
            abs_max = np.ceil(abs_max / 5) * 5
        else:
            abs_max = np.ceil(abs_max / 10) * 10
        
        ohc_min = -abs_max
        ohc_max = abs_max
        
        # Adjust stride based on range
        if abs_max <= 20:
            ohc_stride = 2
        elif abs_max <= 50:
            ohc_stride = 5
        else:
            ohc_stride = 10

    # Create levels centered on zero
    levels = np.arange(-60, 60 + 10, 10)
    
    # Use diverging colormap (red for positive anomalies, blue for negative)
    # Options: cmocean.cm.balance, cmocean.cm.curl, or matplotlib's RdBu_r
    cmap = cmocean.cm.balance  # balanced diverging colormap
    # Alternative: cmap = plt.cm.RdBu_r  # Red-Blue reversed
    
    # Ocean Heat Content Anomaly Plot
    h1 = ax1.contourf(ds1['lon'], ds1['lat'], anomaly_data,
                      levels=levels, 
                      extend="both",  # Allow extension on both ends for anomalies
                      cmap=cmap,
                      transform=transform['data'])
    
    # # Add zero contour line to show where there's no change
    # h_zero = ax1.contour(ds1['lon'], 
    #                      ds1['lat'], 
    #                      anomaly_data, 
    #                      [0],
    #                      linestyles='-',
    #                      colors=['black'],
    #                      linewidths=2,
    #                      alpha=0.8,
    #                      transform=ccrs.PlateCarree(),
    #                      zorder=101)
    
    # Optional: Add contours at specific thresholds
    # # Positive anomalies
    # if ohc_max >= 20:
    #     h_pos = ax1.contour(ds1['lon'], 
    #                        ds1['lat'], 
    #                        anomaly_data, 
    #                        [20],
    #                        linestyles='--',
    #                        colors=['darkred'],
    #                        linewidths=1.5,
    #                        alpha=0.7,
    #                        transform=ccrs.PlateCarree(),
    #                        zorder=101)
    
    # Negative anomalies
    # if ohc_min <= -20:
    #     h_neg = ax1.contour(ds1['lon'], 
    #                        ds1['lat'], 
    #                        anomaly_data, 
    #                        [-20],
    #                        linestyles='--',
    #                        colors=['darkblue'],
    #                        linewidths=1.5,
    #                        alpha=0.7,
    #                        transform=ccrs.PlateCarree(),
    #                        zorder=101)

    # Add legend for contour lines
    h0 = []
    l0 = []
    
    # h0.append(mlines.Line2D([], [], linestyle='-', color='black', alpha=0.8, linewidth=2))
    # l0.append('Zero Change')
    
    # if ohc_max >= 20 or ohc_min <= -20:
    #     h0.append(mlines.Line2D([], [], linestyle='--', color='gray', alpha=0.7, linewidth=1.5))
    #     l0.append('±20 kJ/cm² Change')
    
    # leg1 = ax1.legend(h0, l0, loc='upper right', fontsize=10, framealpha=0.9)
    # ax1.add_artist(leg1)
    # leg1.set_zorder(10001)

    # Plot hurricane track
    # plot_hurricane_track(ax1, time, basin, storm_id="AL132025", linecolor='cyan', markersize=60)
    
    # Add colorbar
    cb = fig.colorbar(h1, ax=ax1, orientation="vertical", shrink=.95, aspect=20)
    cb.ax.tick_params(labelsize=12)
    cb.set_label('OHC Anomaly (kJ/cm²)', fontsize=12, fontweight="bold")

    # Add text box explanation in lower right
    textstr = ('OHC Anomaly is defined here as the change in RTOFS OHC\n'
            'since 2025-10-21 00Z when NHC issued the first advisory for Melissa.')
    
    # Position in lower right (using axes coordinates)
    props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black', linewidth=1.5)
    ax1.text(0.98, 0.02, textstr, 
            transform=ax1.transAxes,
            fontsize=10,
            verticalalignment='bottom',
            horizontalalignment='right',
            bbox=props,
            zorder=10002)

    # Set title
    if initial_time:
        hours_diff = (time - initial_time).total_seconds() / 3600
        title_str = (f"Ocean Heat Content Anomaly (OHC) - {ds1.model.upper()} - {time.strftime(tstr_title)}\n"
                    f"(Difference from {initial_time.strftime('%Y-%m-%d %HZ')}, t+{hours_diff:.0f}h)")
    else:
        title_str = f"Ocean Heat Content Anomaly (OHC) - {ds1.model.upper()} - {time.strftime(tstr_title)}"
    
    ax1.set_title(title_str, fontsize=16, fontweight='bold', pad=20)

    fig.tight_layout()
    fig.subplots_adjust(top=0.95, bottom=0.15)
    
    export_fig(path_save, fname, dpi=dpi)
    plt.close()
    
    print(f"  Saved: {save_file}")

def plot_tracks(extent, region_name,
             limits=None,
             bathy=None,
             argo=None,
             gliders=None,
             eez=False,
             cols=6,
             path_save=os.getcwd(), 
             transform=dict(map=ccrs.Mercator(), 
                            data=ccrs.PlateCarree()
                            ), 
             figsize=(14,8),
             dpi=150,
             overwrite=False,
             storms=None
             ):
    from pandas import to_datetime, DataFrame
    
    # Generate filename
    fname = f"hurricanes.png"

    # Append salinity_max, year, and month to path_save
    path_save = '/Users/mikesmith/Documents/'

    # save_file = '/Users/mikesmith/Documents/hurricanes.png'
    
    # if save_file.is_file():
    #     if not overwrite:
    #         print(f"{save_file} exists. Overwrite: False. Skipping.")
    #         return
    #     else:
    #         print(f"{save_file} exists. Overwrite: True. Replotting.")    
    
    # Make sure path_save exists
    os.makedirs(path_save, exist_ok=True)
     

    # Adjust the figure size to create more space at the bottom
    fig = plt.figure(figsize=figsize)  # Adjusted figure size

    # Create main plot axes
    ax1 = fig.add_subplot(1, 1, 1, projection=proj['map'])


    # Create an additional axes for the legend at the bottom
    # ax3 = fig.add_axes([0.1, 0.05, 0.8, 0.05])  # Adjust these values as needed

    # extent = [-89.1, -79.9, 18.99, 31.01]

    create(extent, ax=ax1, ticks=False)
        
    if bathy:       
        add_bathymetry(ax1,
                        bathy.longitude.values, 
                        bathy.latitude.values, 
                        bathy.z.values,
                        levels=(-1000, -100),
                        zorder=1.5
                        )
    # Add eez lines
    # if eez:
    # map_add_eez(ax1, color='black', zorder=10, linestyle='-', linewidth=2)

    levels = [-8000, -1000, -100, 0]
    colors = ['cornflowerblue', cfeature.COLORS['water'], 'lightsteelblue']
    cs = ax1.contourf(bathy['longitude'], bathy['latitude'], bathy['z'], levels, colors=colors, transform=ccrs.PlateCarree(), ticks=False)

    proxy = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in colors]
    proxy.reverse()
    first_legend = ax1.legend(proxy, ["0-100m", "100-1000m", "1000+m"], loc='upper right', title='Depth')
    first_legend.set_zorder(10000)
    ax1.add_artist(first_legend)

    # Plot gliders and argo floats
    # plot_regional_assets(ax1, **rargs)
    import cartopy.mpl.ticker as cticker


    # Add gridlines at every 1 degree without labels
    gl = ax1.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=False,           # Disable automatic labels
        linestyle="--",
        color="black",
        alpha=0.5,
    )
    gl.xlocator = plt.MultipleLocator(1)  # Set 1-degree interval for gridlines
    gl.ylocator = plt.MultipleLocator(1)
    gl.set_zorder(9.99)

    # Manually add labeled ticks at every 5 degrees on both axes
    # Longitude (x-axis)
    # ax1.set_xticks(range(int(extent[0]), int(extent[1]) + 1, 5), crs=ccrs.PlateCarree())
    # ax1.set_xticks(np.arange(-85, -59, 5), crs=ccrs.PlateCarree())
    ax1.set_xticks([-90, -85, -80], crs=ccrs.PlateCarree())

    ax1.xaxis.set_major_formatter(cticker.LongitudeFormatter())
    ax1.xaxis.set_minor_formatter(cticker.LongitudeFormatter())
    
    # Latitude (y-axis)
    # ax1.set_yticks(range(int(extent[2]), int(extent[3]) + 1, 5), crs=ccrs.PlateCarree())
    # ax1.set_yticks(np.arange(10, 25, 5), crs=ccrs.PlateCarree())
    ax1.set_yticks([20, 25, 30], crs=ccrs.PlateCarree())
    ax1.yaxis.set_major_formatter(cticker.LatitudeFormatter())
    ax1.yaxis.set_minor_formatter(cticker.LatitudeFormatter())

    # Customize tick label style if needed
    ax1.tick_params(axis='both', which='major', labelsize=12, direction='out', length=6, width=1)
    ax1.tick_params(axis='both', which='minor', direction='out', length=3, width=0.8)

    import matplotlib.ticker as mticker
    # Minor ticks every 1 degree
    ax1.xaxis.set_minor_locator(mticker.MultipleLocator(1))
    ax1.yaxis.set_minor_locator(mticker.MultipleLocator(1))

# Turn them on and style them
    for tick in ax1.xaxis.get_majorticklabels():
        tick.set_fontweight('bold')
    for tick in ax1.yaxis.get_majorticklabels():
        tick.set_fontweight('bold')

    plot_hurricane_track(ax1, basin, storm_id="AL092024", linecolor='cyan', markersize=60)
    plot_hurricane_track(ax1, basin, storm_id="AL142024", linecolor='blue', markersize=60)
    plot_hurricane_track(ax1, basin, storm_id="AL092021", linecolor='magenta', markersize=60)
    plot_hurricane_track(ax1, basin, storm_id="AL102023", linecolor='red', markersize=60)
    plot_hurricane_track(ax1, basin, storm_id="AL092022", linecolor='orange', markersize=60)
    # plot_hurricane_track(ax1, time, basin, storm_id="AL022024", linecolor='white', markersize=150)
    
    # Add colorbar to first axes
    # cb = fig.colorbar(h1, ax=ax1, orientation="vertical", shrink=.95, aspect=20)#, shrink=0.7, aspect=20*0.7)
    # cb = fig.colorbar(h1, ax=ax1, orientation="vertical", shrink=.8, aspect=20)#, shrink=0.7, aspect=20*0.7)
    
    # cb.ax.tick_params(labelsize=12)
    # cb.set_label('kJ/cm^2', fontsize=12, fontweight="bold")

    # Set title for each axes
    # title_str = f" Hurricane Beryl - RU29"
    # ax1.set_title(title_str, fontsize=18, fontweight='bold')
    # plt.suptitle(title_str, fontweight="bold", fontsize=16)

    # from ioos_model_comparisons.plotting_hurricanes import plot_storms
    # # import tropycal.tracks as tracks

    # # hurricane_data = tracks.TrackDataset(basin='north_atlantic', include_btk=True)
    # # idalia = hurricane_data.get_storm(("helene", 2024))

    # fcast = idalia.get_nhc_forecast_dict(time=time)  # This will return the NHC forecast dictionary
    # forecasts = [fcast]
    # # storms = [idalia]
    # plot_storms(ax1, storms, time, zorder=80)

    # if storms:
    #     for s in storms.keys():
    #         # storms['track']
    #         # lon = storms[s]['track']['lon']
    #         # lat = storms[s]['track']['lat']
    #         # cone = storms[s]['cone']
            # plot_storm_track(ax1, storms[s], time)

    # Hide x labels and tick labels for top plots and y ticks for right plots.
    # for axs in ax.flat:
        # axs.label_inner()

    fig.tight_layout()
    fig.subplots_adjust(top=0.95, bottom=0.15)
    # fig.subplots_adjust(top=0.80)
    
    export_fig(path_save, fname, dpi=dpi)
    plt.close()


def plot_salt_single(ds1, extent, region_name,
             limits=None,
             bathy=None,
             argo=None,
             gliders=None,
             eez=False,
             currents=None,
             cols=6,
             path_save=os.getcwd(), 
             transform=dict(map=ccrs.Mercator(), 
                            data=ccrs.PlateCarree()
                            ), 
             figsize=(14,8),
             dpi=150,
             overwrite=False,
             min=35.0,
             max=37.5,
             stride=0.1,
             gliders_full=None,
             map_pad=0.25
             ):

    # Convert ds.time value to a normal datetime
    time = pd.to_datetime(ds1.time.values)
    
    # Formatter for time
    tstr_title = time.strftime('%Y-%m-%d %H:%M:%S')
    tstr_folder = time.strftime('%Y-%m-%dT%H%M%SZ')
    year = time.strftime("%Y")
    month = time.strftime("%m")

    # Generate filename
    fname = f"{path_save.name}_{tstr_folder}_salinity_{str(int(ds1.depth.values))}m_{ds1.model.lower()}.png"

    # Append salinity_max, year, and month to path_save
    path_save = path_save / 'salinity' / str(int(ds1.depth.values)) / year / month

    save_file = path_save / fname
    
    if save_file.is_file():
        if not overwrite:
            print(f"{save_file} exists. Overwrite: False. Skipping.")
            return
        else:
            print(f"{save_file} exists. Overwrite: True. Replotting.")    
    
    # Make sure path_save exists
    os.makedirs(path_save, exist_ok=True)
    
    print(f"Plotting Salinity of {region_name} at {tstr_title}")
 

    # Adjust the figure size to create more space at the bottom
    fig = plt.figure(figsize=figsize)  # Adjusted figure size

    # Create main plot axes
    ax1 = fig.add_subplot(1, 1, 1, projection=proj['map'])


    # Create an additional axes for the legend at the bottom
    # ax3 = fig.add_axes([0.1, 0.05, 0.8, 0.05])  # Adjust these values as needed

    create(extent, ax=ax1, ticks=False)
        
    if bathy:       
        add_bathymetry(ax1,
                        bathy.longitude.values, 
                        bathy.latitude.values, 
                        bathy.z.values,
                        levels=(-1000, -100),
                        zorder=1.5
                        )
    # Add eez lines
    if eez:
        map_add_eez(ax1, color='white', zorder=10, linestyle='-', linewidth=2)

    # Setup keyword arguments dictionary for plot_regional_assets
    rargs = {}
    rargs['argo'] = argo
    rargs['gliders'] = gliders
    rargs['transform'] = transform['data']

    # Plot gliders_full
    if gliders_full is not None:
        plt.plot(gliders_full['lon'], gliders_full['lat'], '-', color='gray', linewidth=3, zorder=9999, transform=transform['data'])

    # Plot gliders and argo floats
    plot_regional_assets(ax1, **rargs)

    import cartopy.mpl.ticker as cticker


    # Add gridlines at every 1 degree without labels
    gl = ax1.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=False,           # Disable automatic labels
        linestyle="--",
        color="black",
        alpha=0.5,
    )
    gl.xlocator = plt.MultipleLocator(1)  # Set 1-degree interval for gridlines
    gl.ylocator = plt.MultipleLocator(1)
    gl.set_zorder(9.99)

    # Manually add labeled ticks at every 5 degrees on both axes
    # Longitude (x-axis)
    # ax1.set_xticks(range(int(extent[0]), int(extent[1]) + 1, 5), crs=ccrs.PlateCarree())
    # # ax1.set_xticks(np.arange(-85, -59, 5), crs=ccrs.PlateCarree())
    # ax1.xaxis.set_major_formatter(cticker.LongitudeFormatter())
    # ax1.xaxis.set_minor_formatter(cticker.LongitudeFormatter())
    
    # # Latitude (y-axis)
    # ax1.set_yticks(range(int(extent[2]), int(extent[3]) + 1, 5), crs=ccrs.PlateCarree())
    # # ax1.set_yticks(np.arange(10, 25, 5), crs=ccrs.PlateCarree())
    # ax1.yaxis.set_major_formatter(cticker.LatitudeFormatter())
    # ax1.yaxis.set_minor_formatter(cticker.LatitudeFormatter())
    # Major ticks every 5 degrees, restricted to the padded map extent (the
    # same 0.25 degree pad `create()` applies) so we never request a tick
    # outside the view and drag the axes extent out with it.
    lon_ticks = [v for v in range(-180, 181, 5) if extent[0] - map_pad <= v <= extent[1] + map_pad]
    lat_ticks = [v for v in range(-90, 91, 5) if extent[2] - map_pad <= v <= extent[3] + map_pad]
    ax1.set_xticks(lon_ticks, crs=ccrs.PlateCarree())

    ax1.xaxis.set_major_formatter(cticker.LongitudeFormatter())
    ax1.xaxis.set_minor_formatter(cticker.LongitudeFormatter())

    # Latitude (y-axis)
    # ax1.set_yticks(range(int(extent[2]), int(extent[3]) + 1, 5), crs=ccrs.PlateCarree())
    # ax1.set_yticks(np.arange(10, 25, 5), crs=ccrs.PlateCarree())
    # ax1.set_yticks([20, 25, 30], crs=ccrs.PlateCarree())
    ax1.set_yticks(lat_ticks, crs=ccrs.PlateCarree())
    ax1.yaxis.set_major_formatter(cticker.LatitudeFormatter())
    ax1.yaxis.set_minor_formatter(cticker.LatitudeFormatter())

    # Add ticks to all 4 sides
    ax1.tick_params(axis='both', which='major', labelsize=12, direction='out',
                    length=7, width=2, top=True, right=True, labeltop=False, labelright=False)
    ax1.tick_params(axis='both', which='minor', direction='out',
                    length=3, width=1, top=True, right=True,
                    labeltop=False, labelright=False, labelleft=False, labelbottom=False)

    lon_minor = np.arange(np.ceil(extent[0]), np.floor(extent[1]) + 1, 1)
    lat_minor = np.arange(np.ceil(extent[2]), np.floor(extent[3]) + 1, 1)

    # Set minor ticks using FixedLocator (avoids projection coordinate issues)
    ax1.set_xticks(lon_minor, minor=True, crs=ccrs.PlateCarree())
    ax1.set_yticks(lat_minor, minor=True, crs=ccrs.PlateCarree())

    for tick in ax1.xaxis.get_majorticklabels():
        tick.set_fontweight('bold')
    for tick in ax1.yaxis.get_majorticklabels():
        tick.set_fontweight('bold')
    # plot_hurricane_track(ax1, time, basin, storm_id="AL022024", linecolor='white', markersize=60)


    # Add ticks
    # add_ticks(ax1, extent)

    # Calculate contours
    # if limits:
    ohc_min = 34.6
    ohc_max = 36.3
    ohc_stride = .1
    # else:
    #     # Calculate the colorbar limits automatically
    #     percentiles = [.25, .75]
    #     quantile = ds1['ohc'].quantile(percentiles)
    #     ohc_min = np.floor(quantile[0])
    #     ohc_max = np.ceil(quantile[1])
    #     ohc_stride = 10

    # Calculate salinity contours
    levels = np.arange(
        min,
        max+stride,
        stride
        )

    cmap = cmocean.cm.haline

    # Ocean Heat Content Plot
    h1 = ax1.contourf(ds1['lon'], ds1['lat'], ds1['salinity'],
                      levels=levels, 
                      extend="both",
                      cmap=cmap,
                      transform=transform['data'])
    # h3 = ax1.contour(ds1['lon'], 
    #                 ds1['lat'], 
    #                 ds1['salinity'], 
    #                 [60],
    #                 linestyles='-',
    #                 colors=['silver'],
    #                 linewidths=1,
    #                 alpha=1,
    #                 transform=ccrs.PlateCarree(),
    #                 zorder=101)

    h0 = []
    l0 = []
    
    # h0.append(mlines.Line2D([], [], linestyle='-', color='silver', alpha=1, linewidth=1))
    # l0.append('60 kJ cm-2')
    # h0.append(mlines.Line2D([], [], linestyle='-', color='white', alpha=1, linewidth=1))
    # l0.append('Past 5 days')
    # leg1 = ax1.legend(h0, l0, loc='upper left', fontsize=9)

    # # # Deal with the third axes
    # h, l = ax1.get_legend_handles_labels()  # get labels and handles from ax1
    # if (len(h) > 0) & (len(l) > 0):
 
    #     # Add handles to legend
    #     leg = ax3.legend(h, l, ncol=cols, loc='center', fontsize=8)

    #     # Add title to legend
    #     t0 = []
    #     if isinstance(argo, pd.DataFrame):
    #         if not argo.empty:
    #             t0.append(argo.index.min()[1])

    #     if isinstance(gliders, pd.DataFrame):
    #         if not gliders.empty:
    #             t0.append(gliders.index.min()[1])

    #     if len(t0) > 0:
    #         t0 = min(t0).strftime('%Y-%m-%d %H:00:00')
    #     else:
    #         t0 = None
    #     legstr = f'Glider/Argo Search Window: {t0} to {str(time)}'
    #     leg.set_title(legstr, prop={'size': 9, 'weight': 'bold', 'style': 'italic'})
    #     # ax3.set_title(legstr, loc="center", fontsize=9, fontweight="bold", style='italic')
    # ax3.set_axis_off()


    # leg1.set_zorder(10001)
    
    # Add colorbar to first axes
    cb = fig.colorbar(h1, ax=ax1, orientation="vertical", shrink=.95, aspect=20)#, shrink=0.7, aspect=20*0.7)
    cb.ax.tick_params(labelsize=14)
    cb.set_label('PSU', fontsize=12, fontweight="bold")

    # Set title for each axes
    # ax1.set_title(f"{ds1.model.upper()}", fontsize=16, fontweight='bold')
    # fig.suptitle(f"Salinity (0m) - {ds1.model.upper()} - {time.strftime(tstr_title)}", fontweight="bold", fontsize=20)
    ax1.set_title(f"Salinity ({str(int(ds1.depth.values))}m) - {ds1.model.upper()} - {time.strftime(tstr_title)}", fontweight="bold", fontsize=20)
    # import tropycal.tracks as tracks
    # from ioos_model_comparisons.plotting_hurricanes import plot_storms

    # hurricane_data = tracks.TrackDataset(basin='north_atlantic', include_btk=True)
    # idalia = hurricane_data.get_storm(("idalia", 2023))
    # fcast = idalia.get_nhc_forecast_dict(time=pd.Timestamp(2023, 8, 28))  # This will return the NHC forecast dictionary
    # forecasts = [fcast]
    # storms = [idalia]
    # plot_storms(ax1, storms, forecasts, zorder=80)


    # Hide x labels and tick labels for top plots and y ticks for right plots.
    # for axs in ax.flat:
        # axs.label_inner()

    fig.tight_layout()
    fig.subplots_adjust(top=0.95, bottom=0.15)

    # Lock the final view back to the padded extent. Adding contourf/scatter
    # data and setting ticks above can each nudge cartopy into autoscaling
    # the axes wider than intended, so re-assert it once everything is drawn.
    ax1.set_extent((extent[0] - map_pad, extent[1] + map_pad, extent[2] - map_pad, extent[3] + map_pad), crs=transform['data'])

    export_fig(path_save, fname, dpi=dpi)
    plt.close()

def plot_temp_single(ds1, extent, region_name,
             limits=None,
             bathy=None,
             argo=None,
             gliders=None,
             eez=False,
             currents=None,
             cols=6,
             path_save=os.getcwd(), 
             transform=dict(map=ccrs.Mercator(), 
                            data=ccrs.PlateCarree()
                            ), 
             figsize=(14,8),
             dpi=150,
             overwrite=False,
             min=27,
             max=31.5,
             stride=.5,
             gliders_full=None,
             map_pad=0.25
             ):

    # Convert ds.time value to a normal datetime
    time = pd.to_datetime(ds1.time.values)
    
    # Formatter for time
    tstr_title = time.strftime('%Y-%m-%d %H:%M:%S')
    tstr_folder = time.strftime('%Y-%m-%dT%H%M%SZ')
    year = time.strftime("%Y")
    month = time.strftime("%m")

    # Generate filename
    fname = f"{path_save.name}_{tstr_folder}_temperature_{str(int(ds1.depth.values))}_{ds1.model.lower()}.png"

    # Append salinity_max, year, and month to path_save
    path_save = path_save / 'temperature' / str(int(ds1.depth.values)) / year / month

    save_file = path_save / fname
    
    if save_file.is_file():
        if not overwrite:
            print(f"{save_file} exists. Overwrite: False. Skipping.")
            return
        else:
            print(f"{save_file} exists. Overwrite: True. Replotting.")    
    
    # Make sure path_save exists
    os.makedirs(path_save, exist_ok=True)
    
    print(f"Plotting Temperature of {region_name} at {tstr_title}")
 

    # Adjust the figure size to create more space at the bottom
    fig = plt.figure(figsize=figsize)  # Adjusted figure size

    # Create main plot axes
    ax1 = fig.add_subplot(1, 1, 1, projection=proj['map'])


    # Create an additional axes for the legend at the bottom
    # ax3 = fig.add_axes([0.1, 0.05, 0.8, 0.05])  # Adjust these values as needed
    # extent = [-90.01, -79.9, 18.99, 31.01]

    create(extent, ax=ax1, ticks=False)
        
    if bathy:       
        add_bathymetry(ax1,
                        bathy.longitude.values, 
                        bathy.latitude.values, 
                        bathy.z.values,
                        levels=(-1000, -100),
                        zorder=1.5
                        )
    # Add eez lines
    # if eez:
    #     map_add_eez(ax1, color='white', zorder=10, linestyle='-', linewidth=2)

    # Setup keyword arguments dictionary for plot_regional_assets
    rargs = {}
    rargs['argo'] = argo
    rargs['gliders'] = gliders
    rargs['transform'] = transform['data']  

    # plt.plot(gliders_full['lon'], gliders_full['lat'], '-', color='gray', linewidth=3, zorder=9999, transform=transform['data'])
    
    # Plot gliders and argo floats
    plot_regional_assets(ax1, **rargs)
    # plot_regional_assets_single_color(ax1, time=time, **rargs)

    import cartopy.mpl.ticker as cticker


    # Add gridlines at every 1 degree without labels
    gl = ax1.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=False,           # Disable automatic labels
        linestyle="--",
        color="black",
        alpha=0.5,
    )
    gl.xlocator = plt.MultipleLocator(1)  # Set 1-degree interval for gridlines
    gl.ylocator = plt.MultipleLocator(1)
    gl.set_zorder(9.99)

    # Manually add labeled ticks at every 5 degrees on both axes
    # Longitude (x-axis)
    # ax1.set_xticks(range(int(extent[0]), int(extent[1]) + 1, 5), crs=ccrs.PlateCarree())
    # ax1.set_xticks(np.arange(-85, -59, 5), crs=ccrs.PlateCarree())
    # ax1.set_xticks([-90, -85, -80], crs=ccrs.PlateCarree())

    # ax1.xaxis.set_major_formatter(cticker.LongitudeFormatter())
    # ax1.xaxis.set_minor_formatter(cticker.LongitudeFormatter())
    
    # # Latitude (y-axis)
    # # ax1.set_yticks(range(int(extent[2]), int(extent[3]) + 1, 5), crs=ccrs.PlateCarree())
    # # ax1.set_yticks(np.arange(10, 25, 5), crs=ccrs.PlateCarree())
    # # ax1.set_yticks([20, 25, 30], crs=ccrs.PlateCarree())
    # ax1.yaxis.set_major_formatter(cticker.LatitudeFormatter())
    # ax1.yaxis.set_minor_formatter(cticker.LatitudeFormatter())
    # ax1.set_xticks([-63, -61, -59, -57, -55], crs=ccrs.PlateCarree())
    # Major ticks every 5 degrees, restricted to the padded map extent (the
    # same 0.25 degree pad `create()` applies) so we never request a tick
    # outside the view and drag the axes extent out with it.
    lon_ticks = [v for v in range(-180, 181, 5) if extent[0] - map_pad <= v <= extent[1] + map_pad]
    lat_ticks = [v for v in range(-90, 91, 5) if extent[2] - map_pad <= v <= extent[3] + map_pad]
    ax1.set_xticks(lon_ticks, crs=ccrs.PlateCarree())

    ax1.xaxis.set_major_formatter(cticker.LongitudeFormatter())
    ax1.xaxis.set_minor_formatter(cticker.LongitudeFormatter())

    # Latitude (y-axis)
    # ax1.set_yticks(np.arange(10, 25, 5), crs=ccrs.PlateCarree())
    # ax1.set_yticks([20, 25, 30], crs=ccrs.PlateCarree())
    ax1.set_yticks(lat_ticks, crs=ccrs.PlateCarree())

    ax1.xaxis.set_major_formatter(cticker.LongitudeFormatter())
    ax1.xaxis.set_minor_formatter(cticker.LongitudeFormatter())
    
    # Latitude (y-axis)
    # ax1.set_yticks(range(int(extent[2]), int(extent[3]) + 1, 5), crs=ccrs.PlateCarree())
    # ax1.set_yticks(np.arange(10, 25, 5), crs=ccrs.PlateCarree())
    # ax1.set_yticks([20, 25, 30], crs=ccrs.PlateCarree())
    # ax1.set_yticks([8, 10, 12, 14], crs=ccrs.PlateCarree())
    ax1.yaxis.set_major_formatter(cticker.LatitudeFormatter())
    ax1.yaxis.set_minor_formatter(cticker.LatitudeFormatter())

    # ax1.tick_params(axis='both', which='major', labelsize=12, direction='out', length=6, width=1)
    # Add ticks to all 4 sides
    ax1.tick_params(axis='both', which='major', labelsize=12, direction='out', 
                    length=7, width=2, top=True, right=True, labeltop=False, labelright=False)
    ax1.tick_params(axis='both', which='minor', direction='out', 
                    length=3, width=1, top=True, right=True,
                    labeltop=False, labelright=False, labelleft=False, labelbottom=False)
    
    lon_minor = np.arange(np.ceil(extent[0]), np.floor(extent[1]) + 1, 1)
    lat_minor = np.arange(np.ceil(extent[2]), np.floor(extent[3]) + 1, 1)

    # Set minor ticks using FixedLocator (avoids projection coordinate issues)
    ax1.set_xticks(lon_minor, minor=True, crs=ccrs.PlateCarree())
    ax1.set_yticks(lat_minor, minor=True, crs=ccrs.PlateCarree())

    for tick in ax1.xaxis.get_majorticklabels():
        tick.set_fontweight('bold')
    for tick in ax1.yaxis.get_majorticklabels():
        tick.set_fontweight('bold')
    


    # plot_hurricane_track(ax1, time, basin, storm_id="AL092024", linecolor='cyan', markersize=60)
    # plot_hurricane_track(ax1, time, basin, storm_id="AL142024", linecolor='blue', markersize=60)


    # Add ticks
    # add_ticks(ax1, extent)

    # Calculate contours
    # if limits:
    # else:
    #     # Calculate the colorbar limits automatically
    #     percentiles = [.25, .75]
    #     quantile = ds1['ohc'].quantile(percentiles)
    #     ohc_min = np.floor(quantile[0])
    #     ohc_max = np.ceil(quantile[1])
    #     ohc_stride = 10

    # Calculate salinity contours
    levels = np.arange(
        min,
        max+stride,
        stride
        )

    cmap = cmocean.cm.thermal

    # Ocean Heat Content Plot
    h1 = ax1.contourf(ds1['lon'], ds1['lat'], ds1['temperature'],
                      levels=levels, 
                      extend="both",
                      cmap=cmap,
                      transform=transform['data'])
    # h3 = ax1.contour(ds1['lon'], 
    #                 ds1['lat'], 
    #                 ds1['salinity'], 
    #                 [60],
    #                 linestyles='-',
    #                 colors=['silver'],
    #                 linewidths=1,
    #                 alpha=1,
    #                 transform=ccrs.PlateCarree(),
    #                 zorder=101)
    # plot_hurricane_track(ax1, time, basin, storm_id="AL132025", linecolor='white', markersize=60)


    h0 = []
    l0 = []
    
    # h0.append(mlines.Line2D([], [], linestyle='-', color='silver', alpha=1, linewidth=1))
    # l0.append('60 kJ cm-2')
    # h0.append(mlines.Line2D([], [], linestyle='-', color='white', alpha=1, linewidth=1))
    # l0.append('Past 5 days')
    # leg1 = ax1.legend(h0, l0, loc='upper left', fontsize=9)

    # # # Deal with the third axes
    # h, l = ax1.get_legend_handles_labels()  # get labels and handles from ax1
    # if (len(h) > 0) & (len(l) > 0):
 
    #     # Add handles to legend
    #     leg = ax3.legend(h, l, ncol=cols, loc='center', fontsize=8)

    #     # Add title to legend
    #     t0 = []
    #     if isinstance(argo, pd.DataFrame):
    #         if not argo.empty:
    #             t0.append(argo.index.min()[1])

    #     if isinstance(gliders, pd.DataFrame):
    #         if not gliders.empty:
    #             t0.append(gliders.index.min()[1])

    #     if len(t0) > 0:
    #         t0 = min(t0).strftime('%Y-%m-%d %H:00:00')
    #     else:
    #         t0 = None
    #     legstr = f'Glider/Argo Search Window: {t0} to {str(time)}'
    #     leg.set_title(legstr, prop={'size': 9, 'weight': 'bold', 'style': 'italic'})
    #     # ax3.set_title(legstr, loc="center", fontsize=9, fontweight="bold", style='italic')
    # ax3.set_axis_off()


    # leg1.set_zorder(10001)
    
    # Add colorbar to first axes
    cb = fig.colorbar(h1, ax=ax1, orientation="vertical", shrink=.95, aspect=20)#, shrink=0.7, aspect=20*0.7)
    cb.ax.tick_params(labelsize=14)
    cb.set_label('°C', fontsize=12, fontweight="bold")

    # Set title for each axes
    # ax1.set_title(f"{ds1.model.upper()}", fontsize=16, fontweight='bold')
    # fig.suptitle(f"Salinity (0m) - {ds1.model.upper()} - {time.strftime(tstr_title)}", fontweight="bold", fontsize=20)
    ax1.set_title(f"Temperature ({str(int(ds1.depth.values))}m) - {ds1.model.upper()} - {time.strftime(tstr_title)}", fontweight="bold", fontsize=20)
    # import tropycal.tracks as tracks
    # from ioos_model_comparisons.plotting_hurricanes import plot_storms

    # hurricane_data = tracks.TrackDataset(basin='north_atlantic', include_btk=True)
    # idalia = hurricane_data.get_storm(("idalia", 2023))
    # fcast = idalia.get_nhc_forecast_dict(time=pd.Timestamp(2023, 8, 28))  # This will return the NHC forecast dictionary
    # forecasts = [fcast]
    # storms = [idalia]
    # plot_storms(ax1, storms, forecasts, zorder=80)


    # Hide x labels and tick labels for top plots and y ticks for right plots.
    # for axs in ax.flat:
        # axs.label_inner()

    fig.tight_layout()
    fig.subplots_adjust(top=0.95, bottom=0.15)

    # Lock the final view back to the padded extent. Adding contourf/scatter
    # data and setting ticks above can each nudge cartopy into autoscaling
    # the axes wider than intended, so re-assert it once everything is drawn.
    ax1.set_extent((extent[0] - map_pad, extent[1] + map_pad, extent[2] - map_pad, extent[3] + map_pad), crs=transform['data'])

    export_fig(path_save, fname, dpi=dpi)
    plt.close()

def plot_speed_single(ds1, extent, region_name,
             limits=None,
             bathy=None,
             argo=None,
             gliders=None,
             eez=False,
             currents=None,
             cols=6,
             path_save=os.getcwd(), 
             transform=dict(map=ccrs.Mercator(), 
                            data=ccrs.PlateCarree()
                            ), 
             figsize=(14,8),
             dpi=150,
             overwrite=False,
             min=0,
             max=1.5,
             stride=.1,
             gliders_full=None
             ):

    # Convert ds.time value to a normal datetime
    time = pd.to_datetime(ds1.time.values)
    
    # Formatter for time
    tstr_title = time.strftime('%Y-%m-%d %H:%M:%S')
    tstr_folder = time.strftime('%Y-%m-%dT%H%M%SZ')
    year = time.strftime("%Y")
    month = time.strftime("%m")

    # Generate filename
    fname = f"{path_save.name}_{tstr_folder}_speed_{str(int(ds1.depth.values))}_{ds1.model.lower()}.png"

    # Append salinity_max, year, and month to path_save
    path_save = path_save / 'speed' / str(int(ds1.depth.values)) / year / month

    save_file = path_save / fname
    
    if save_file.is_file():
        if not overwrite:
            print(f"{save_file} exists. Overwrite: False. Skipping.")
            return
        else:
            print(f"{save_file} exists. Overwrite: True. Replotting.")    
    
    # Make sure path_save exists
    os.makedirs(path_save, exist_ok=True)
    
    print(f"Plotting Speed of {region_name} at {tstr_title}")
 

    # Adjust the figure size to create more space at the bottom
    fig = plt.figure(figsize=figsize)  # Adjusted figure size

    # Create main plot axes
    ax1 = fig.add_subplot(1, 1, 1, projection=proj['map'])


    # Create an additional axes for the legend at the bottom
    # ax3 = fig.add_axes([0.1, 0.05, 0.8, 0.05])  # Adjust these values as needed
    # extent = [-90.01, -79.9, 18.99, 31.01]

    create(extent, ax=ax1, ticks=False)
        
    if bathy:       
        add_bathymetry(ax1,
                        bathy.longitude.values, 
                        bathy.latitude.values, 
                        bathy.z.values,
                        levels=(-1000, -100),
                        zorder=1.5
                        )
    # Add eez lines
    if eez:
        map_add_eez(ax1, color='white', zorder=10, linestyle='-', linewidth=2)

    # Setup keyword arguments dictionary for plot_regional_assets
    rargs = {}
    rargs['argo'] = argo
    rargs['gliders'] = gliders
    rargs['transform'] = transform['data'] 

    if gliders_full is not None:
        plt.plot(gliders_full['lon'], gliders_full['lat'], '-', color='gray', linewidth=3, zorder=9999, transform=transform['data'])

    # Plot gliders and argo floats
    # plot_regional_assets(ax1, **rargs)
    plot_regional_assets_single_color(ax1, time=time, **rargs)

    import cartopy.mpl.ticker as cticker


    # Add gridlines at every 1 degree without labels
    gl = ax1.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=False,           # Disable automatic labels
        linestyle="--",
        color="black",
        alpha=0.5,
    )
    gl.xlocator = plt.MultipleLocator(1)  # Set 1-degree interval for gridlines
    gl.ylocator = plt.MultipleLocator(1)
    gl.set_zorder(9.99)

    # Manually add labeled ticks at every 5 degrees on both axes
    # Longitude (x-axis)
    # ax1.set_xticks(range(int(extent[0]), int(extent[1]) + 1, 5), crs=ccrs.PlateCarree())
    # ax1.set_xticks(np.arange(-85, -59, 5), crs=ccrs.PlateCarree())
    # ax1.set_xticks([-90, -85, -80], crs=ccrs.PlateCarree())
    ax1.set_xticks([-63, -61, -59, -57, -55], crs=ccrs.PlateCarree())

    ax1.xaxis.set_major_formatter(cticker.LongitudeFormatter())
    ax1.xaxis.set_minor_formatter(cticker.LongitudeFormatter())
    
    # Latitude (y-axis)
    # ax1.set_yticks(range(int(extent[2]), int(extent[3]) + 1, 5), crs=ccrs.PlateCarree())
    # ax1.set_yticks(np.arange(10, 25, 5), crs=ccrs.PlateCarree())
    # ax1.set_yticks([20, 25, 30], crs=ccrs.PlateCarree())
    ax1.set_yticks([8, 10, 12, 14], crs=ccrs.PlateCarree())
    ax1.yaxis.set_major_formatter(cticker.LatitudeFormatter())
    ax1.yaxis.set_minor_formatter(cticker.LatitudeFormatter())

    ax1.tick_params(axis='both', which='major', labelsize=12, direction='out', length=6, width=1)
    for tick in ax1.xaxis.get_majorticklabels():
        tick.set_fontweight('bold')
    for tick in ax1.yaxis.get_majorticklabels():
        tick.set_fontweight('bold')
    # plot_hurricane_track(ax1, time, basin, storm_id="AL022024", linecolor='white', markersize=60)

    # plot_hurricane_track(ax1, time, basin, storm_id="AL092024", linecolor='cyan', markersize=60)
    # plot_hurricane_track(ax1, time, basin, storm_id="AL142024", linecolor='blue', markersize=60)


    # Add ticks
    # add_ticks(ax1, extent)

    # Calculate contours
    # if limits:
    # else:
    #     # Calculate the colorbar limits automatically
    #     percentiles = [.25, .75]
    #     quantile = ds1['ohc'].quantile(percentiles)
    #     ohc_min = np.floor(quantile[0])
    #     ohc_max = np.ceil(quantile[1])
    #     ohc_stride = 10

    # Calculate salinity contours
    levels = np.arange(
        min,
        max+stride,
        stride
        )
    
    # Calculate speed
    ds1['speed'] = np.sqrt(ds1['u']**2 + ds1['v']**2)

    cmap = cmocean.cm.speed

    # Ocean Heat Content Plot
    h1 = ax1.contourf(ds1['lon'], ds1['lat'], ds1['speed'],
                      levels=levels, 
                      extend="both",
                      cmap=cmap,
                      transform=transform['data'])
    
    
    # Add streamplot 
    s1 = ax1.streamplot(ds1['lon'], ds1['lat'], ds1['u'], ds1['v'],
                        color='k',
                        linewidth=1,
                        density=2,
                        transform=ccrs.PlateCarree(),
                        zorder=100
                        )

    # h3 = ax1.contour(ds1['lon'], 
    #                 ds1['lat'], 
    #                 ds1['salinity'], 
    #                 [60],
    #                 linestyles='-',
    #                 colors=['silver'],
    #                 linewidths=1,
    #                 alpha=1,
    #                 transform=ccrs.PlateCarree(),
    #                 zorder=101)

    h0 = []
    l0 = []
    
    # h0.append(mlines.Line2D([], [], linestyle='-', color='silver', alpha=1, linewidth=1))
    # l0.append('60 kJ cm-2')
    # h0.append(mlines.Line2D([], [], linestyle='-', color='white', alpha=1, linewidth=1))
    # l0.append('Past 5 days')
    leg1 = ax1.legend(h0, l0, loc='upper left', fontsize=9)

    # # # Deal with the third axes
    # h, l = ax1.get_legend_handles_labels()  # get labels and handles from ax1
    # if (len(h) > 0) & (len(l) > 0):
 
    #     # Add handles to legend
    #     leg = ax3.legend(h, l, ncol=cols, loc='center', fontsize=8)

    #     # Add title to legend
    #     t0 = []
    #     if isinstance(argo, pd.DataFrame):
    #         if not argo.empty:
    #             t0.append(argo.index.min()[1])

    #     if isinstance(gliders, pd.DataFrame):
    #         if not gliders.empty:
    #             t0.append(gliders.index.min()[1])

    #     if len(t0) > 0:
    #         t0 = min(t0).strftime('%Y-%m-%d %H:00:00')
    #     else:
    #         t0 = None
    #     legstr = f'Glider/Argo Search Window: {t0} to {str(time)}'
    #     leg.set_title(legstr, prop={'size': 9, 'weight': 'bold', 'style': 'italic'})
    #     # ax3.set_title(legstr, loc="center", fontsize=9, fontweight="bold", style='italic')
    # ax3.set_axis_off()


    leg1.set_zorder(10001)
    
    # Add colorbar to first axes
    cb = fig.colorbar(h1, ax=ax1, orientation="vertical", shrink=.95, aspect=20)#, shrink=0.7, aspect=20*0.7)
    cb.ax.tick_params(labelsize=14)
    cb.set_label('m/s', fontsize=12, fontweight="bold")

    # Set title for each axes
    # ax1.set_title(f"{ds1.model.upper()}", fontsize=16, fontweight='bold')
    # fig.suptitle(f"Salinity (0m) - {ds1.model.upper()} - {time.strftime(tstr_title)}", fontweight="bold", fontsize=20)
    ax1.set_title(f"Speed ({str(int(ds1.depth.values))}m) - {ds1.model.upper()} - {time.strftime(tstr_title)}", fontweight="bold", fontsize=20)
    # import tropycal.tracks as tracks
    # from ioos_model_comparisons.plotting_hurricanes import plot_storms

    # hurricane_data = tracks.TrackDataset(basin='north_atlantic', include_btk=True)
    # idalia = hurricane_data.get_storm(("idalia", 2023))
    # fcast = idalia.get_nhc_forecast_dict(time=pd.Timestamp(2023, 8, 28))  # This will return the NHC forecast dictionary
    # forecasts = [fcast]
    # storms = [idalia]
    # plot_storms(ax1, storms, forecasts, zorder=80)


    # Hide x labels and tick labels for top plots and y ticks for right plots.
    # for axs in ax.flat:
        # axs.label_inner()

    fig.tight_layout()
    fig.subplots_adjust(top=0.95, bottom=0.15)
    
    export_fig(path_save, fname, dpi=dpi)
    plt.close()


def _auto_panel_ticks(extent, xticks=None, yticks=None):
    def _auto_ticks(lo, hi):
        span = hi - lo
        stride = 5 if span > 15 else 2 if span > 8 else 1
        start = np.ceil(lo / stride) * stride
        end = np.floor(hi / stride) * stride
        minor_stride = stride / 2
        minor_start = np.ceil(lo / minor_stride) * minor_stride
        minor_end = np.floor(hi / minor_stride) * minor_stride

        major = np.arange(start, end + 0.001, stride)
        minor = np.arange(minor_start, minor_end + 0.001, minor_stride)

        if major.size == 0:
            major = np.array([lo, hi])
        if minor.size == 0:
            minor = None

        return major, minor

    _xticks, _xticks_minor = (np.asarray(xticks), None) if xticks is not None else _auto_ticks(extent[0], extent[1])
    _yticks, _yticks_minor = (np.asarray(yticks), None) if yticks is not None else _auto_ticks(extent[2], extent[3])
    return _xticks, _xticks_minor, _yticks, _yticks_minor


def _apply_panel_ticks(ax, idx, extent, xticks=None, yticks=None):
    _xticks, _xticks_minor, _yticks, _yticks_minor = _auto_panel_ticks(extent, xticks=xticks, yticks=yticks)

    ax.set_xticks(_xticks, crs=ccrs.PlateCarree())
    ax.set_yticks(_yticks, crs=ccrs.PlateCarree())
    if _xticks_minor is not None:
        ax.set_xticks(_xticks_minor, minor=True, crs=ccrs.PlateCarree())
    if _yticks_minor is not None:
        ax.set_yticks(_yticks_minor, minor=True, crs=ccrs.PlateCarree())

    ax.xaxis.set_major_formatter(cticker.LongitudeFormatter())
    ax.yaxis.set_major_formatter(cticker.LatitudeFormatter())
    ax.tick_params(axis='both', which='minor', direction='out', length=6, width=1)
    ax.tick_params(axis='x', which='both', top=True, labeltop=False)
    ax.tick_params(axis='y', which='both', right=True, labelright=False)

    if idx == 0:
        ax.tick_params(axis='both', which='major', labelsize=12, direction='out',
                       length=6, width=1, labelleft=True, labelright=False,
                       labelbottom=True, labeltop=False)
    elif idx == 1:
        ax.tick_params(axis='both', which='major', labelsize=12, direction='out',
                       length=6, width=1, labelleft=False, labelright=False,
                       labelbottom=True, labeltop=False)
    elif idx == 2:
        ax.tick_params(axis='both', which='major', labelsize=12, direction='out',
                       length=6, width=1, labelleft=False, labelright=True,
                       labelbottom=True, labeltop=False)
    else:
        ax.tick_params(axis='both', which='major', labelsize=12, direction='out',
                       length=6, width=1, labelleft=True, labelright=False,
                       labelbottom=True, labeltop=False)


def _plot_current_vectors(ax, ds, transform, density=2, linewidth=0.8):
    if ds is None or 'u' not in ds or 'v' not in ds:
        return

    u_vals = ds["u"].values
    v_vals = ds["v"].values

    if ds["lon"].ndim == 2:
        # Regular grid stored with 2D coordinate arrays — extract 1D slices
        lon_reg = ds["lon"].values[0, :]
        lat_reg = ds["lat"].values[:, 0]
    else:
        lon_reg = ds["lon"].values
        lat_reg = ds["lat"].values

    ax.streamplot(
        lon_reg, lat_reg, u_vals, v_vals,
        color="k",
        linewidth=linewidth,
        density=density,
        transform=transform["data"],
        zorder=100,
    )


def plot_speed_three_panel(ds_rtofs, ds_espc, ds_cmems, extent, region_name,
                           bathy=None,
                           eez=False,
                           path_save=os.getcwd(),
                           transform=proj,
                           figsize=(14, 7),
                           dpi=150,
                           overwrite=False,
                           min=0,
                           max=1.5,
                           stride=0.1,
                           xticks=None,
                           yticks=None,
                           gliders=None,
                           argo=None,):
    """
    Plot a three-panel speed map for RTOFS, ESPC, and Copernicus.

    Panels are ordered left-to-right: RTOFS, ESPC, Copernicus.
    """
    model_data = [
        ("RTOFS", ds_rtofs),
        ("ESPC", ds_espc),
        ("COPERNICUS", ds_cmems),
    ]

    available = [ds for _, ds in model_data if ds is not None]
    if not available:
        print("No model data provided. Skipping plot.")
        return

    time = pd.to_datetime(available[0].time.values)
    depth_val = np.atleast_1d(available[0].depth.values).astype(float)[0]

    tstr_title = time.strftime("%Y-%m-%d %H:%M:%S")
    tstr_folder = time.strftime("%Y-%m-%dT%H%M%SZ")
    year = time.strftime("%Y")
    month = time.strftime("%m")

    fname = f"{region_name}_{tstr_folder}_speed_{int(depth_val)}m_rtofs-espc-cmems.png"
    path_save = Path(path_save) / "speed" / "three_panel" / f"{int(depth_val)}" / year / month
    save_file = path_save / fname

    if save_file.is_file() and not overwrite:
        print(f"{save_file} exists. Overwrite: False. Skipping.")
        return

    os.makedirs(path_save, exist_ok=True)
    print(f"Plotting three-panel speed for {region_name} at {tstr_title}")

    levels = np.arange(min, max + stride, stride)
    cmap = cmocean.cm.speed

    fig, axes = plt.subplots(
        1,
        3,
        figsize=figsize,
        subplot_kw={"projection": transform["map"]},
        squeeze=False,
        # sharex=True,
        # sharey=True,
    )
    axes = axes.ravel()

    # Make extent 1 degree bigger in all directions to ensure full map is shown
    # extended = [extent[0] - 1, extent[1] + 1, extent[2] - 1, extent[3] + 1]

    fig.tight_layout(rect=[0, 0.08, 1, 0.95], w_pad=1.5)  # Smaller values = closer panel


    contour_handle = None
    for idx, (ax, (label, ds)) in enumerate(zip(axes, model_data)):
        print(f"\n{label} Panel:")
        if ds is None:
            ax.set_axis_off()
            continue

        create(extent, ax=ax, ticks=False)

        # Add black border around the map
        for spine in ax.spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(2)  #

        if bathy is not None:
            add_bathymetry(
                ax,
                bathy.longitude.values,
                bathy.latitude.values,
                bathy.z.values if hasattr(bathy, "z") else bathy.elevation.values,
                levels=(-1000, -100),
                zorder=1.5,
            )

        if eez:
            map_add_eez(ax, color="blue", zorder=10, linestyle="-", linewidth=1.5)

        # Setup keyword arguments dictionary for plot_regional_assets
        rargs = {}
        rargs['argo'] = argo
        rargs['gliders'] = gliders
        rargs['transform'] = transform['data']  

        # Plot gliders and argo floats


        # plot_regional_assets(ax, **rargs)
        plot_regional_assets_single_color(ax, time=time, **rargs)

        # Add gridlines at every 1 degree without labels
        gl = ax.gridlines(
            crs=ccrs.PlateCarree(),
            draw_labels=False,           # Disable automatic labels
            linestyle="--",
            color="black",
            alpha=0.5,
        )
        gl.xlocator = plt.MultipleLocator(1)  # Set 1-degree interval for gridlines
        gl.ylocator = plt.MultipleLocator(1)
        gl.set_zorder(9000)

        _apply_panel_ticks(ax, idx, extent, xticks=xticks, yticks=yticks)

        if (ds["lon"].ndim == 1) and (ds["lat"].ndim == 1):
            lon_grid, lat_grid = np.meshgrid(ds["lon"], ds["lat"])
        else:
            lon_grid = ds["lon"]
            lat_grid = ds["lat"]

        speed = np.sqrt(ds["u"] ** 2 + ds["v"] ** 2)

        # Diagnostic output for streamplot data
        print(f"  Grid shape: lon {lon_grid.shape}, lat {lat_grid.shape}")
        print(f"  Lon range: {float(np.min(lon_grid)):.2f} to {float(np.max(lon_grid)):.2f} (extent: {extent[0]:.2f} to {extent[1]:.2f})")
        print(f"  Lat range: {float(np.min(lat_grid)):.2f} to {float(np.max(lat_grid)):.2f} (extent: {extent[2]:.2f} to {extent[3]:.2f})")
        print(f"  Speed shape: {speed.shape}")
        
        # Convert to numpy arrays if xarray
        speed_vals = speed.values if hasattr(speed, 'values') else speed
        u_vals = ds["u"].values if hasattr(ds["u"], 'values') else ds["u"]
        v_vals = ds["v"].values if hasattr(ds["v"], 'values') else ds["v"]
        
        nan_count = int(np.isnan(speed_vals).sum())
        total_count = int(speed_vals.size)
        print(f"  NaN in speed: {nan_count} / {total_count} ({nan_count/total_count*100:.1f}%)")
        print(f"  Valid speed range: {float(np.nanmin(speed_vals)):.3f} to {float(np.nanmax(speed_vals)):.3f} m/s")
        
        # Check u and v validity for streamplot
        u_valid = int(np.isfinite(u_vals).sum())
        v_valid = int(np.isfinite(v_vals).sum())
        u_size = int(u_vals.size)
        v_size = int(v_vals.size)
        print(f"  Valid u points: {u_valid} / {u_size} ({u_valid/u_size*100:.1f}%)")
        print(f"  Valid v points: {v_valid} / {v_size} ({v_valid/v_size*100:.1f}%)")

        # # Skip if subset is empty or too small for contouring
        # if lon_grid.shape[-1] < 2 or lon_grid.shape[-2] < 2:
        #     print(f"{label}: insufficient grid for contourf (lon, lat shapes: {lon_grid.shape}, {lat_grid.shape}). Skipping panel.")
        #     ax.set_axis_off()
        #     continue
        # if speed.shape[-1] < 2 or speed.shape[-2] < 2:
        #     print(f"{label}: speed array too small for contourf (shape: {speed.shape}). Skipping panel.")
        #     ax.set_axis_off()
        #     continue

        contour_handle = ax.contourf(
            lon_grid,
            lat_grid,
            speed,
            levels=levels,
            extend="both",
            cmap=cmap,
            transform=transform["data"],
        )

        _plot_current_vectors(ax, ds, transform)

        # Note: extent already set by create() function from cool_maps

        model_name = ds.attrs.get("model", label).upper()
        ax.set_title(f"{model_name}", fontsize=16, fontweight="bold",y=1.03)
        
        # Add loop current contour from WHO Group (optional — skip if file not found)
        ftime = time.strftime('%Y-%m-%d')
        fronts_path = f'/Users/mikesmith/Downloads/fronts/{ftime}_fronts.mat'
        try:
            data = loadmat(fronts_path)
            fronts = []
            for item in data['BZ_all'][0]:
                loop_y = item['y'].T
                loop_x = item['x'].T

                hf = ax.plot(loop_x, loop_y,
                            linestyle=item['LineStyle'][0],
                            color='cyan',
                            linewidth=3,
                            transform=ccrs.PlateCarree(),
                            zorder=5100
                            )
                fronts.append(hf)

                # Add arrows
                start_lon = item['bx'].T
                start_lat = item['by'].T
                end_lon = item['tx'].T
                end_lat = item['ty'].T

                for count, _ in enumerate(start_lon):
                    ax.arrow(
                        start_lon[count][0],
                        start_lat[count][0],
                        end_lon[count][0]-start_lon[count][0],
                        end_lat[count][0]-start_lat[count][0],
                        linewidth=0,
                        head_width=0.1,
                        shape='full',
                        fc='cyan',
                        ec='cyan',
                        transform=ccrs.PlateCarree(),
                        zorder=5100,
                        )
            fronts.reverse()
        except FileNotFoundError:
            pass

    if contour_handle is not None:
        cb = fig.colorbar(
            contour_handle,
            ax=axes,
            orientation="horizontal",
            fraction=0.03,
            pad=0.1,
            aspect=40,
        )
        cb.ax.tick_params(labelsize=12)
        cb.set_label("m/s", fontsize=12, fontweight="bold")

    axes_top = max(ax.get_position().y1 for ax in axes)
    fig.suptitle(
        f"Current Speed ({int(depth_val)} m) - {tstr_title}",
        fontsize=18,
        fontweight="bold",
        y=axes_top + 0.08,
    )

    # fig.tight_layout(rect=[0, 0.12, 1, 0.95])
    export_fig(path_save, fname, dpi=dpi)
    plt.close()

    # Save each panel individually with its own colorbar
    single_panel_dir = path_save / "single_panels"
    os.makedirs(single_panel_dir, exist_ok=True)

    for label, ds in model_data:
        if ds is None:
            continue

        fig_single, ax_single = plt.subplots(
            1, 1,
            figsize=(8, 8),
            subplot_kw={"projection": transform["map"]},
        )
        fig_single.subplots_adjust(left=0.1, right=0.85, top=0.90, bottom=0.05)

        create(extent, ax=ax_single, ticks=False)

        for spine in ax_single.spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(2)

        if bathy is not None:
            add_bathymetry(
                ax_single,
                bathy.longitude.values,
                bathy.latitude.values,
                bathy.z.values if hasattr(bathy, "z") else bathy.elevation.values,
                levels=(-1000, -100),
                zorder=1.5,
            )

        if eez:
            map_add_eez(ax_single, color="blue", zorder=10, linestyle="-", linewidth=1.5)

        rargs = {}
        rargs['argo'] = argo
        rargs['gliders'] = gliders
        rargs['transform'] = transform['data']
        plot_regional_assets_single_color(ax_single, time=time, **rargs)

        gl = ax_single.gridlines(
            crs=ccrs.PlateCarree(),
            draw_labels=False,
            linestyle="--",
            color="black",
            alpha=0.5,
        )
        gl.xlocator = plt.MultipleLocator(1)
        gl.ylocator = plt.MultipleLocator(1)
        gl.set_zorder(9000)

        _apply_panel_ticks(ax_single, 3, extent, xticks=xticks, yticks=yticks)

        if (ds["lon"].ndim == 1) and (ds["lat"].ndim == 1):
            lon_grid, lat_grid = np.meshgrid(ds["lon"], ds["lat"])
        else:
            lon_grid = ds["lon"]
            lat_grid = ds["lat"]

        speed = np.sqrt(ds["u"] ** 2 + ds["v"] ** 2)

        ch = ax_single.contourf(
            lon_grid, lat_grid, speed,
            levels=levels, extend="both", cmap=cmap,
            transform=transform["data"],
        )

        _plot_current_vectors(ax_single, ds, transform)

        # Add loop current contour
        try:
            ftime = time.strftime('%Y-%m-%d')
            data = loadmat(f'/Users/mikesmith/Downloads/fronts/{ftime}_fronts.mat')
            for item in data['BZ_all'][0]:
                loop_y = item['y'].T
                loop_x = item['x'].T
                ax_single.plot(loop_x, loop_y,
                               linestyle=item['LineStyle'][0],
                               color='cyan', linewidth=3,
                               transform=ccrs.PlateCarree(), zorder=5100)
                start_lon = item['bx'].T
                start_lat = item['by'].T
                end_lon = item['tx'].T
                end_lat = item['ty'].T
                for count, _ in enumerate(start_lon):
                    ax_single.arrow(
                        start_lon[count][0], start_lat[count][0],
                        end_lon[count][0] - start_lon[count][0],
                        end_lat[count][0] - start_lat[count][0],
                        linewidth=0, head_width=0.1, shape='full',
                        fc='cyan', ec='cyan',
                        transform=ccrs.PlateCarree(), zorder=5100,
                    )
        except FileNotFoundError:
            pass

        # Vertical colorbar constrained to the map height
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes
        cax = inset_axes(
            ax_single,
            width="5%",
            height="100%",
            loc="center right",
            bbox_to_anchor=(0.07, 0, 1, 1),
            bbox_transform=ax_single.transAxes,
            borderpad=0,
        )
        cb = fig_single.colorbar(ch, cax=cax, orientation="vertical")
        cb.ax.tick_params(labelsize=12)
        cb.set_label("m/s", fontsize=12, fontweight="bold")

        model_name_title = ds.attrs.get("model", label).upper()
        ax_single.set_title(
            f"Current Speed ({int(depth_val)} m) - {tstr_title}\n{model_name_title}",
            fontsize=16, fontweight="bold",
        )

        single_fname = f"{region_name}_{tstr_folder}_speed_{int(depth_val)}m_{label.lower()}.png"
        export_fig(single_panel_dir, single_fname, dpi=dpi)
        plt.close(fig_single)

def plot_salt_three_panel(ds_rtofs, ds_espc, ds_cmems, extent, region_name,
                          bathy=None,
                          eez=False,
                          path_save=os.getcwd(),
                          transform=proj,
                          figsize=(14, 7),
                          dpi=150,
                          overwrite=False,
                          min=33.0,
                          max=37.0,
                          stride=0.1,
                          gliders=None,
                          argo=None,
                          xticks=None,
                          yticks=None,):
    """
    Plot a three-panel salinity map for RTOFS, ESPC, and Copernicus.

    Panels are ordered left-to-right: RTOFS, ESPC, Copernicus.
    """
    model_data = [
        ("RTOFS", ds_rtofs),
        ("ESPC", ds_espc),
        ("COPERNICUS", ds_cmems),
    ]

    available = [ds for _, ds in model_data if ds is not None]
    if not available:
        print("No model data provided. Skipping plot.")
        return

    time = pd.to_datetime(available[0].time.values)
    depth_val = np.atleast_1d(available[0].depth.values).astype(float)[0]

    tstr_title = time.strftime("%Y-%m-%d %H:%M:%S")
    tstr_folder = time.strftime("%Y-%m-%dT%H%M%SZ")
    year = time.strftime("%Y")
    month = time.strftime("%m")

    fname = f"{region_name}_{tstr_folder}_salinity_{int(depth_val)}m_rtofs-espc-cmems.png"
    path_save = Path(path_save) / "salinity" / "three_panel" / f"{int(depth_val)}" / year / month
    save_file = path_save / fname

    if save_file.is_file() and not overwrite:
        print(f"{save_file} exists. Overwrite: False. Skipping.")
        return

    os.makedirs(path_save, exist_ok=True)
    print(f"Plotting three-panel salinity for {region_name} at {tstr_title}")

    levels = np.arange(min, max + stride, stride)
    cmap = cmocean.cm.haline

    fig, axes = plt.subplots(
        1,
        3,
        figsize=figsize,
        subplot_kw={"projection": transform["map"]},
        squeeze=False,
    )
    axes = axes.ravel()

    fig.tight_layout(rect=[0, 0.08, 1, 0.95], w_pad=1.5)

    contour_handle = None
    for idx, (ax, (label, ds)) in enumerate(zip(axes, model_data)):
        if ds is None:
            ax.set_axis_off()
            continue

        create(extent, ax=ax, ticks=False)

        for spine in ax.spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(2)

        if bathy is not None:
            add_bathymetry(
                ax,
                bathy.longitude.values,
                bathy.latitude.values,
                bathy.z.values if hasattr(bathy, "z") else bathy.elevation.values,
                levels=(-1000, -100),
                zorder=1.5,
            )

        if eez:
            map_add_eez(ax, color="blue", zorder=10, linestyle="-", linewidth=1.5)

        rargs = {}
        rargs['argo'] = argo
        rargs['gliders'] = gliders
        rargs['transform'] = transform['data']
        plot_regional_assets_single_color(ax, time=time, **rargs)

        gl = ax.gridlines(
            crs=ccrs.PlateCarree(),
            draw_labels=False,
            linestyle="--",
            color="black",
            alpha=0.5,
        )
        gl.xlocator = plt.MultipleLocator(1)
        gl.ylocator = plt.MultipleLocator(1)
        gl.set_zorder(9000)

        _apply_panel_ticks(ax, idx, extent, xticks=xticks, yticks=yticks)

        if (ds["lon"].ndim == 1) and (ds["lat"].ndim == 1):
            lon_grid, lat_grid = np.meshgrid(ds["lon"], ds["lat"])
        else:
            lon_grid = ds["lon"]
            lat_grid = ds["lat"]

        contour_handle = ax.contourf(
            lon_grid,
            lat_grid,
            ds["salinity"],
            levels=levels,
            extend="both",
            cmap=cmap,
            transform=transform["data"],
        )

        # Add loop current contour from Woods Hole Group
        try:
            ftime = time.strftime('%Y-%m-%d')
            data = loadmat(f'/Users/mikesmith/Downloads/fronts/{ftime}_fronts.mat')
            for item in data['BZ_all'][0]:
                loop_y = item['y'].T
                loop_x = item['x'].T
                ax.plot(loop_x, loop_y,
                        linestyle=item['LineStyle'][0],
                        color='cyan',
                        linewidth=3,
                        transform=ccrs.PlateCarree(),
                        zorder=5100)
                start_lon = item['bx'].T
                start_lat = item['by'].T
                end_lon = item['tx'].T
                end_lat = item['ty'].T
                for count, _ in enumerate(start_lon):
                    ax.arrow(
                        start_lon[count][0], start_lat[count][0],
                        end_lon[count][0] - start_lon[count][0],
                        end_lat[count][0] - start_lat[count][0],
                        linewidth=0, head_width=0.1, shape='full',
                        fc='cyan', ec='cyan',
                        transform=ccrs.PlateCarree(), zorder=5100,
                    )
        except FileNotFoundError:
            pass

        model_name = ds.attrs.get("model", label).upper()
        ax.set_title(f"{model_name}", fontsize=16, fontweight="bold", y=1.03)

    if contour_handle is not None:
        cb = fig.colorbar(
            contour_handle,
            ax=axes,
            orientation="horizontal",
            fraction=0.03,
            pad=0.1,
            aspect=40,
        )
        cb.ax.tick_params(labelsize=12)
        cb.set_label("PSU", fontsize=12, fontweight="bold")

    axes_top = max(ax.get_position().y1 for ax in axes)
    fig.suptitle(
        f"Salinity ({int(depth_val)} m) - {tstr_title}",
        fontsize=18,
        fontweight="bold",
        y=axes_top + 0.08,
    )

    export_fig(path_save, fname, dpi=dpi)
    plt.close()


def plot_speed_espc_two_panel(ds_0m, ds_1500m, extent, region_name,
                              bathy=None,
                              eez=False,
                              path_save=os.getcwd(),
                              transform=proj,
                              figsize=(12, 7),
                              dpi=150,
                              overwrite=False,
                              xticks=None,
                              yticks=None,
                              gliders=None,
                              argo=None):
    """
    Plot a two-panel ESPC speed map: left panel at 0 m, right panel at 1500 m.

    Each panel has its own colorbar since the speed ranges differ significantly.
    All map features (bathymetry, EEZ, gliders, Argo, WH Group fronts, streamplot,
    gridlines) are applied to both panels.
    """
    panels = [
        ("ESPC 0 m", ds_0m, 0.0, 1.5, 0.1),
        ("ESPC 1500 m", ds_1500m, 0.0, 0.35, 0.05),
    ]

    available = [ds for _, ds, *_ in panels if ds is not None]
    if not available:
        print("No ESPC data provided. Skipping plot.")
        return

    time_val = pd.to_datetime(available[0].time.values)
    tstr_title = time_val.strftime("%Y-%m-%d %H:%M:%S")
    tstr_folder = time_val.strftime("%Y-%m-%dT%H%M%SZ")
    year = time_val.strftime("%Y")
    month = time_val.strftime("%m")

    fname = f"{region_name}_{tstr_folder}_speed_espc_0m-1500m.png"
    save_dir = Path(path_save) / "speed" / "espc_two_panel" / year / month
    save_file = save_dir / fname

    if save_file.is_file() and not overwrite:
        print(f"{save_file} exists. Overwrite: False. Skipping.")
        return

    os.makedirs(save_dir, exist_ok=True)
    print(f"Plotting ESPC two-panel speed for {region_name} at {tstr_title}")

    cmap = cmocean.cm.speed

    fig, axes = plt.subplots(
        1, 2,
        figsize=figsize,
        subplot_kw={"projection": transform["map"]},
        squeeze=False,
    )
    axes = axes.ravel()

    fig.tight_layout(rect=[0, 0.10, 1, 0.95], w_pad=2.0)

    for idx, (ax, (label, ds, vmin, vmax, stride)) in enumerate(zip(axes, panels)):
        if ds is None:
            ax.set_axis_off()
            continue

        levels = np.arange(vmin, vmax + stride, stride)

        create(extent, ax=ax, ticks=False)

        for spine in ax.spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(2)

        if bathy is not None:
            add_bathymetry(
                ax,
                bathy.longitude.values,
                bathy.latitude.values,
                bathy.z.values if hasattr(bathy, "z") else bathy.elevation.values,
                levels=(-1000, -100),
                zorder=1.5,
            )

        if eez:
            map_add_eez(ax, color="blue", zorder=10, linestyle="-", linewidth=1.5)

        rargs = {}
        rargs['argo'] = argo
        rargs['gliders'] = gliders
        rargs['transform'] = transform['data']
        plot_regional_assets_single_color(ax, time=time_val, **rargs)

        gl = ax.gridlines(
            crs=ccrs.PlateCarree(),
            draw_labels=False,
            linestyle="--",
            color="black",
            alpha=0.5,
        )
        gl.xlocator = plt.MultipleLocator(1)
        gl.ylocator = plt.MultipleLocator(1)
        gl.set_zorder(9000)

        ax.set_xticks(np.arange(-91, -79, 2), crs=ccrs.PlateCarree())
        ax.set_yticks(np.arange(18, 30, 2), crs=ccrs.PlateCarree())
        ax.set_xticks(np.arange(-91, -79, 1), minor=True, crs=ccrs.PlateCarree())
        ax.set_yticks(np.arange(18, 30, 1), minor=True, crs=ccrs.PlateCarree())
        ax.xaxis.set_major_formatter(cticker.LongitudeFormatter())
        ax.yaxis.set_major_formatter(cticker.LatitudeFormatter())
        ax.tick_params(axis='both', which='minor', direction='out', length=6, width=1)
        ax.tick_params(axis='x', which='both', top=True, labeltop=False)
        ax.tick_params(axis='y', which='both', right=True, labelright=False)

        if idx == 0:
            ax.tick_params(axis='both', which='major', labelsize=12, direction='out',
                           length=6, width=1, labelleft=True, labelright=False,
                           labelbottom=True, labeltop=False)
        else:
            ax.tick_params(axis='both', which='major', labelsize=12, direction='out',
                           length=6, width=1, labelleft=False, labelright=True,
                           labelbottom=True, labeltop=False)

        if (ds["lon"].ndim == 1) and (ds["lat"].ndim == 1):
            lon_grid, lat_grid = np.meshgrid(ds["lon"], ds["lat"])
        else:
            lon_grid = ds["lon"]
            lat_grid = ds["lat"]

        speed = np.sqrt(ds["u"] ** 2 + ds["v"] ** 2)

        ch = ax.contourf(
            lon_grid, lat_grid, speed,
            levels=levels, extend="max", cmap=cmap,
            transform=transform["data"],
        )

        ax.streamplot(
            lon_grid, lat_grid, ds["u"], ds["v"],
            color="k", linewidth=1, density=3,
            transform=transform["data"], zorder=100,
        )

        ax.set_title(label, fontsize=16, fontweight="bold", y=1.01)

        # WH Group loop current fronts
        try:
            ftime = time_val.strftime('%Y-%m-%d')
            data = loadmat(f'/Users/mikesmith/Downloads/fronts/{ftime}_fronts.mat')
            for item in data['BZ_all'][0]:
                loop_y = item['y'].T
                loop_x = item['x'].T
                ax.plot(loop_x, loop_y,
                        linestyle=item['LineStyle'][0],
                        color='#1F51FF', linewidth=3,
                        transform=ccrs.PlateCarree(), zorder=5100)
                start_lon = item['bx'].T
                start_lat = item['by'].T
                end_lon = item['tx'].T
                end_lat = item['ty'].T
                for count, _ in enumerate(start_lon):
                    ax.arrow(
                        start_lon[count][0], start_lat[count][0],
                        end_lon[count][0] - start_lon[count][0],
                        end_lat[count][0] - start_lat[count][0],
                        linewidth=0, head_width=0.1, shape='full',
                        fc='#1F51FF', ec='#1F51FF',
                        transform=ccrs.PlateCarree(), zorder=5100,
                    )
        except FileNotFoundError:
            print(f"Fronts file not found for {ftime}. Skipping WH Group line.")

        # Per-panel colorbar below each subplot
        cax = inset_axes(
            ax,
            width="100%",
            height="5%",
            loc="lower center",
            bbox_to_anchor=(0.0, -0.12, 1.0, 1.0),
            bbox_transform=ax.transAxes,
            borderpad=0,
        )
        cb = fig.colorbar(ch, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=11)
        cb.set_label("m/s", fontsize=11, fontweight="bold")

    axes_top = max(ax.get_position().y1 for ax in axes)
    fig.suptitle(
        f"ESPC Current Speed - {tstr_title}",
        fontsize=18, fontweight="bold", y=axes_top + 0.08,
    )

    export_fig(save_dir, fname, dpi=dpi)
    plt.close()


def plot_model_region_ts_vs_speed(ds,
                                  region,
                                  depths,
                                  bathy=None,
                                  argo=None,
                                  gliders=None,
                                  cols=6,
                                  transform=dict(map=proj['map'], 
                                                 data=proj['data']
                                                 ),
                                  path_save=os.getcwd(),
                                  figsize=(14,8),
                                  dpi=150,
                                  overwrite=False
                                  ):
    
    # Convert ds.time value to a normal datetime
    time = pd.to_datetime(ds.time.data)
    extent = region['extent']

    # Formatter for time
    tstr_title = time.strftime('%Y-%m-%d %H:%M:%S')

    # Create figure
    grid = """
    RG
    LL
    """

    fig, _ = plt.subplot_mosaic(
        grid,
        figsize=figsize,
        layout="constrained",
        subplot_kw={
            'projection': transform['map']
            },
        gridspec_kw={
            # set the height ratios between the rows
            "height_ratios": [4, 1],
            # set the width ratios between the columns
            # # "width_ratios": [1],
            },
        )
    axs = fig.axes
    ax1 = axs[0] # Model 1
    ax2 = axs[1] # Model 2
    ax3 = axs[2] # Legend for argo/gliders
    
    # Make the map pretty  
    add_features(ax1)# zorder=0)
    add_features(ax2)# zorder=0)  

    # Add bathymetry lines
    if bathy:
        add_bathymetry(ax1,
                           bathy.longitude.values, 
                           bathy.latitude.values, 
                           bathy.elevation.values,
                           levels=(-1000, -100),
                           zorder=1.5)
        add_bathymetry(ax2,
                           bathy.longitude.values, 
                           bathy.latitude.values, 
                           bathy.elevation.values,
                           levels=(-1000, -100),
                           zorder=1.5)

    # Add ticks
    add_ticks(ax1, extent, label_left=True)
    add_ticks(ax2, extent, label_left=False, label_right=True)

    # Plot gliders and argo floats
    rargs = {}
    rargs['argo'] = argo
    rargs['gliders'] = gliders
    rargs['transform'] = transform['data']  
    plot_regional_assets(ax1, **rargs)
    plot_regional_assets(ax2, **rargs)

    # Label the subplots
    # ax1.set_title(ds1.model, fontsize=16, fontweight="bold")
    # ax2.set_title(ds2.model, fontsize=16, fontweight="bold")
    txt = plt.suptitle("", fontsize=22, fontweight="bold")
    
    # Deal with the third axes
    h, l = ax1.get_legend_handles_labels()  # get labels and handles from ax1
    if (len(h) > 0) & (len(l) > 0):
        
        # Add handles to legend
        legend = ax3.legend(h, l, ncol=cols, loc='center', fontsize=8)

        # Add title to legend
        t0 = []
        if isinstance(argo, pd.DataFrame):
            if not argo.empty:
                t0.append(argo.index.min()[1])

        if isinstance(gliders, pd.DataFrame):
            if not gliders.empty:
                t0.append(gliders.index.min()[1])

        if len(t0) > 0:
            t0 = min(t0).strftime('%Y-%m-%d %H:00:00')
        else:
            t0 = None
        legstr = f'Glider/Argo Search Window: {t0} to {str(time)}'
        ax3.set_title(legstr, loc="center", fontsize=9, fontweight="bold", style='italic')
        legend._legend_box.sep = 1
        # plt.figtext(0.5, 0.001, legstr, ha="center", fontsize=10, fontweight='bold')
    ax3.set_axis_off()

    # Iterate through the variables to be plotted for each region. 
    # This dict contains information on what variables and depths to plot. 
    for k, v in region["variables"].items():  
        var_str = ' '.join(k.split('_')).title()      
        for item in v:
            if item['depth'] in depths:
                print(f"Plotting {k} @ {item['depth']}")
                depth = item['depth']
                tds = ds[k].sel(depth=depth)
                _, speed = uv2spdir(tds['u'], tds['v'])
                # ds_mag = ds[k].sel(depth=depth, method='nearest')
                
                # Create subdirectory for depth under variable subdirectory
                save_dir_final = path_save / f"{k}_{depth}m" / time.strftime('%Y/%m')
                os.makedirs(save_dir_final, exist_ok=True)

                # Create a file name to save the plot as
                sname = f'{"-".join(region["folder"].split("_"))}_{time.strftime("%Y-%m-%dT%H%M%SZ")}_{k}-{depth}m_{ds.model.lower()}'
                save_file = save_dir_final / f"{sname}.png"

                if save_file.is_file():
                    if not overwrite:
                        print(f"{save_file} exists. Overwrite: False. Skipping.")
                        continue
                    else:
                        print(f"{save_file} exists. Overwrite: True. Replotting.")
                        
                # Add the super title (title for both subplots)
                txt.set_text(f"{var_str} ({depth} m) - {tstr_title}\n")
            
                # Filled contour for each model variable
                # Check if ndims are 1, transform_first requires 2d array
                if (tds['lon'].ndim == 1) & tds['lat'].ndim == 1:
                    rlons, rlats = np.meshgrid(tds['lon'], tds['lat'])
                else:
                    rlons = tds['lon']
                    rlats = tds['lat']

                # Plot first subplot
                # Create dictionary for variable argument inputs for contourf
                vargs = {}
                vargs['transform'] = transform['data']
                vargs['transform_first'] = True
                vargs['cmap'] = cmaps(ds[k].name)
                vargs['extend'] = "both"

                if 'limits' in item:
                    vargs['vmin'] = item['limits'][0]
                    vargs['vmax'] = item['limits'][1]
                    vargs['levels'] = np.arange(vargs['vmin'], vargs['vmax'], item['limits'][2])
                h1 = ax1.contourf(rlons, rlats, tds.squeeze(), **vargs)
                cb1 = fig.colorbar(h1, ax=ax1, orientation="horizontal", shrink=.95, aspect=80)#, shrink=0.7, aspect=20*0.7)
                cb1.ax.tick_params(labelsize=12)
                cb1.set_label(f'{k.title()} ({tds.units})', fontsize=12, fontweight="bold")

                # Plot second subplot
                margs = {}
                margs['transform'] = transform['data']
                margs['transform_first'] = True
                margs['cmap'] = cmocean.cm.speed
                margs['extend'] = "both"
                margs['levels'] = np.arange(0, .6, .05)
                h2 = ax2.contourf(rlons, rlats, speed, **margs)
                cb2 = fig.colorbar(h2, ax=ax2, orientation="horizontal", shrink=.95, aspect=80)#, shrink=0.7, aspect=20*0.7)
                cb2.ax.tick_params(labelsize=12)
                cb2.set_label(f'Speed (m/s)', fontsize=12, fontweight="bold")

                # Plot streamlines
                sargs = {}
                sargs["transform"] = transform['data']
                sargs["density"] = 3
                sargs["linewidth"] = .75
                sargs["color"] = 'red'
                sargs['zorder'] = 100
                    
                q = ax2.streamplot(rlons.values, rlats.values, 
                                   tds['u'].values, tds['v'].values,
                                   **sargs)
                fig.savefig(save_dir_final / sname, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
                _register(save_dir_final / sname)

                # Remove quiver handles from each axes
                q.lines.remove()
                remove_quiver_handles(ax2)

                # Remove handles so we can reuse figure
                # Delete contour handles 
                h1.remove() # axes 1
                h2.remove() # axes 2

                cb1.remove()
                cb2.remove()    

                plt.close()


def plot_model_region_single_streamplot(ds1, region,
                                        bathy=None,
                                        argo=None,
                                        gliders=None,
                                        currents=None,
                                        eez=True,
                                        cols=6,
                                        transform=dict(map=proj['map'], 
                                                        data=proj['data']
                                                        ),
                                        path_save=os.getcwd(),
                                        figsize=(14,8),
                                        dpi=150,
                                        colorbar=True,
                                        overwrite=False,
                                        legend=False
                                        ):

    time = pd.to_datetime(ds1.time.data)
    extent = region['extent']
    cdict = region['currents']
    
    # Iterate through the variables to be plotted for each region. 
    # This dict contains information on what variables and depths to plot. 
    for depth in cdict['depths']:
        print(f"Plotting currents @ {depth}m")
        ds1_depth = ds1.sel(depth=depth, method='nearest')

        # Plot currents with magnitude and direction
        quiver_dir = path_save / f"currents_{depth}m" / time.strftime('%Y/%m')
        os.makedirs(quiver_dir, exist_ok=True)

        # Generate descriptive filename
        sname = f'{region["folder"]}_{time.strftime("%Y-%m-%dT%H%M%SZ")}_currents-{depth}m_{ds1.model.lower()}'
        save_file_q = quiver_dir / f"{sname}.png"

        # Check if filename already exists
        if save_file_q.is_file():
            if not overwrite:
                print(f"{sname} exists. Overwrite: False. Skipping.")
                continue
            else:
                print(f"{sname} exists. Overwrite: True. Replotting.")

        # Convert u and v radial velocities to magnitude
        _, mag_r = uv2spdir(ds1_depth['u'], ds1_depth['v'])

        # Initialize qargs dictionary for input into contour plot of magnitude
        qargs = {}
        qargs['transform'] = transform['data']
        qargs['cmap'] = cmocean.cm.speed
        qargs['extend'] = "max"

        levels = currents_colorbar_levels(cdict, depth)
        if levels is not None:
            qargs['levels'] = levels


        # Initialize figure
        # Adjust the figure size to create more space at the bottom
        fig = plt.figure(figsize=figsize)  # Adjusted figure size

        # Create main plot axes
        ax1 = fig.add_subplot(1, 1, 1, projection=proj['map'])

        # Create an additional axes for the legend at the bottom
        # ax3 = fig.add_axes([0.1, 0.05, 0.8, 0.05])  # Adjust these values as needed
        
        create(extent, ax=ax1, ticks=False)

        cs1 = None
        if bathy:
            try:
                add_bathymetry(
                    ax1,
                    bathy.longitude.values,
                    bathy.latitude.values,
                    bathy.z.values,
                    levels=(-1000, -100),
                    zorder=1.5,
                )
                bathy_levels = [-8000, -1000, -100, 0]
                bathy_colors = ['cornflowerblue', cfeature.COLORS['water'], 'lightsteelblue']
                cs1 = ax1.contourf(
                    bathy.longitude.values,
                    bathy.latitude.values,
                    bathy.z.values,
                    bathy_levels,
                    colors=bathy_colors,
                    transform=ccrs.PlateCarree(),
                    zorder=50,
                )
            except ValueError:
                print("Bathymetry deeper than specified levels.")
            except Exception as error:
                print(f"Failed to add filled bathymetry: {error}")
                cs1 = None

        # Add EEZ
        # if eez:
        eez1 = map_add_eez(ax1, zorder=10000, color='blue', linewidth=2, linestyle='-')
                
        # Setup keyword arguments dictionary for plot_regional_assets
        rargs = {}
        rargs['argo'] = argo
        rargs['gliders'] = gliders
        rargs['transform'] = transform['data']  

        # Plot gliders and argo floats
        plot_regional_assets(ax1, **rargs)
        import cartopy.mpl.ticker as cticker

        # Add gridlines at every 1 degree without labels
        gl = ax1.gridlines(
            crs=ccrs.PlateCarree(),
            draw_labels=False,           # Disable automatic labels
            linestyle="--",
            color="black",
            alpha=0.5,
        )
        gl.xlocator = plt.MultipleLocator(1)  # Set 1-degree interval for gridlines
        gl.ylocator = plt.MultipleLocator(1)
        gl.set_zorder(9000)

        # Manually add labeled ticks at every 5 degrees on both axes
        # Longitude (x-axis)
        # ax1.set_xticks(range(int(extent[0]), int(extent[1]) + 1, 5), crs=ccrs.PlateCarree())
        ax1.set_xticks(np.arange(-91, -80, 1), crs=ccrs.PlateCarree())
        ax1.xaxis.set_major_formatter(cticker.LongitudeFormatter())
        ax1.xaxis.set_minor_formatter(cticker.LongitudeFormatter())
        
        # Latitude (y-axis)
        # ax1.set_yticks(range(int(extent[2]), int(extent[3]) + 1, 5), crs=ccrs.PlateCarree())
        ax1.set_yticks(np.arange(21, 30, 1), crs=ccrs.PlateCarree())
        ax1.yaxis.set_major_formatter(cticker.LatitudeFormatter())
        ax1.yaxis.set_minor_formatter(cticker.LatitudeFormatter())

        # Customize tick label style if needed
        ax1.tick_params(axis='both', which='major', labelsize=12, direction='out', length=6, width=1)

        # # Add ticks
        # add_ticks(ax1, extent)

        # Set coarsening configs to a variable
        if 'coarsen' in cdict:
            coarsen = region['currents']['coarsen']
        else:
            coarsen['rtofs'] = 1
            coarsen['gofs'] = 1

        # Filled contour for each model variable
        m1 = ax1.contourf(ds1_depth["lon"], ds1_depth["lat"], mag_r, **qargs)

        # Add streamlines
        try:
            s1 = map_add_currents(ax1, ds1_depth, coarsen=coarsen[ds1.model.lower()], **currents["kwargs"])
        except KeyError:
            s1 = map_add_currents(ax1, ds1_depth, coarsen=coarsen['rtofs'], **currents["kwargs"])

        # Get the clicked point(s) in display coordinates (projected x, y)
        # points_proj = plt.ginput(n=1, timeout=0)
        # print("Projected coordinates (meters):", points_proj)

        # x = np.array([pt[0] for pt in points_proj])
        # y = np.array([pt[1] for pt in points_proj])

        # # Always double check projection object here
        # lonlat = ccrs.PlateCarree().transform_points(ccrs.Mercator(), x, y)

        # # Extract and print lon/lat
        # for i, (lon, lat, _) in enumerate(lonlat):
        #     if np.isnan(lon) or np.isnan(lat):
        #         print(f"Point {i}: ❌ Failed to transform (outside valid bounds)")
        #     else:
        #         print(f"Point {i}: ✅ (lon, lat) = ({lon:.6f}, {lat:.6f})")

           # Plot transect line on each map
        # point1 = (-87, 22.65) #EW
        # point2 = (-83, 24.25) #EW

        point1 = -89, 26.25 #NS
        point2 = -81.5, 23 #NS

        point1 = -89.01, 25.25
        point2 = -82.99, 25.25
        

        # ax1.plot([point1[0], point2[0]], [point1[1], point2[1]], color='red', linewidth=2, transform=ccrs.PlateCarree(), zorder=100)

        # # Extract lon/lat and plot
        # for lon, lat, _ in lonlat:
        #     print(f"Picked point (lon, lat): ({lon:.6f}, {lat:.6f})")
        #     ax1.plot(lon, lat, 'rx', markersize=8, transform=ccrs.PlateCarree(), zorder=14000)
        
        if legend:
            h, l = ax1.get_legend_handles_labels()  # get labels and handles from ax1

            # Add legend to below the plot axes
            ax3 = fig.add_axes([0.1, 0.05, 0.8, 0.05])  # Adjust these values as needed
            leg = ax3.legend(h, l, ncol=cols, loc='center', fontsize=8)
            
            # Add title to legend
            # leg.set_title('Argo Search Window', loc="center", fontsize=9, fontweight="bold", style='italic')
            ax3.set_axis_off()

            # # # Deal with the third axes
            # if (len(h) > 0) & (len(l) > 0):
        
            #     # Add handles to legend
            #     leg = ax1.legend(h, l, ncol=cols, loc='center', fontsize=8)

            #     # Add title to legend
            #     t0 = []
            #     if isinstance(argo, pd.DataFrame):
            #         if not argo.empty:
            #             t0.append(argo.index.min()[1])

            #     if isinstance(gliders, pd.DataFrame):
            #         if not gliders.empty:
            #             t0.append(gliders.index.min()[1])

            #     if len(t0) > 0:
            #         t0 = min(t0).strftime('%Y-%m-%d %H:00:00')
            #     else:
            #         t0 = None
            #     legstr = f'Argo Search Window: {t0} to {str(time)}'
            #     leg.set_title(legstr, prop={'size': 9, 'weight': 'bold', 'style': 'italic'})
            #     # ax3.set_title(legstr, loc="center", fontsize=9, fontweight="bold", style='italic')
            # ax1.set_axis_off()

            # leg.set_zorder(10001)  
            
        # plot_hurricane_track(ax1, time, basin, storm_id="AL092024", linecolor='white', markersize=60)
        # plot_hurricane_track(ax1, time, basin, storm_id="AL142024", linecolor='white', markersize=60)
    
        # Add colorbar to first axes
        cb = fig.colorbar(m1, ax=ax1, orientation="vertical", shrink=.8, aspect=20)#, shrink=0.7, aspect=20*0.7)
        cb.ax.tick_params(labelsize=12)
        cb.set_label(f'Magnitude (m/s)', fontsize=12, fontweight="bold")

        # Set tick labels to 2 decimal places
        cb.formatter = FormatStrFormatter('%.2f')
        cb.update_ticks()

        # Create a string for the title of the plot
        title_time = time.strftime("%Y-%m-%d %H:%MZ")
        title_str = f"Currents ({depth} m) - {ds1.model} - {title_time}\n"
        ax1.set_title(title_str, fontsize=18, fontweight='bold')
        # plt.suptitle(title_str, fontsize=20, fontweight="bold")
        
        fig.tight_layout()
        fig.subplots_adjust(top=0.95, bottom=0.15)
 

        # Save figure
        fig.savefig(save_file_q, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
        _register(save_file_q)
        if colorbar:
            cb.remove()
            
        # Delete contour handles and remove colorbar axes to use figure
        s1.lines.remove()
        remove_quiver_handles(ax1)
        m1.remove()
        plt.close(fig)

def plot_model_region_single_streamplot_grase(ds1, region,
                                        bathy=None,
                                        argo=None,
                                        gliders=None,
                                        currents=None,
                                        eez=True,
                                        cols=6,
                                        transform=dict(map=proj['map'], 
                                                        data=proj['data']
                                                        ),
                                        path_save=os.getcwd(),
                                        figsize=(14,8),
                                        dpi=150,
                                        colorbar=True,
                                        overwrite=False,
                                        legend=False,
                                        point1 = None,
                                        point2 = None
                                        ):

    time = pd.to_datetime(ds1.time.data)
    extent = region['extent']
    cdict = region['currents']

    # Iterate through the variables to be plotted for each region.
    # This dict contains information on what variables and depths to plot.
    for depth in cdict['depths']:
        print(f"Plotting currents @ {depth}m")
        cs1 = None
        ds1_depth = ds1.sel(depth=depth, method='nearest')

        # Plot currents with magnitude and direction
        quiver_dir = path_save / f"currents_{depth}m" / time.strftime('%Y/%m')
        os.makedirs(quiver_dir, exist_ok=True)

        # Generate descriptive filename
        sname = f'{region["folder"]}_{time.strftime("%Y-%m-%dT%HZ")}_currents-{depth}m_{ds1.model.lower()}'
        save_file_q = quiver_dir / f"{sname}.png"

        # Check if filename already exists
        if save_file_q.is_file():
            if not overwrite:
                print(f"{sname} exists. Overwrite: False. Skipping.")
                continue
            else:
                print(f"{sname} exists. Overwrite: True. Replotting.")

        # Convert u and v radial velocities to magnitude
        _, mag_r = uv2spdir(ds1_depth['u'], ds1_depth['v'])

        # Initialize qargs dictionary for input into contour plot of magnitude
        qargs = {}
        qargs['transform'] = transform['data']
        qargs['cmap'] = cmocean.cm.speed
        qargs['extend'] = "max"

        levels = currents_colorbar_levels(cdict, depth)
        if levels is not None:
            qargs['levels'] = levels


        # Initialize figure
        # Adjust the figure size to create more space at the bottom
        fig = plt.figure(figsize=figsize)  # Adjusted figure size

        # Create main plot axes
        ax1 = fig.add_subplot(1, 1, 1, projection=proj['map'])

        # Create an additional axes for the legend at the bottom
        # ax3 = fig.add_axes([0.1, 0.05, 0.8, 0.05])  # Adjust these values as needed
        
        create(extent, ax=ax1, ticks=False)

        if bathy:       
            try:
                add_bathymetry(ax1,
                            bathy.longitude.values, 
                            bathy.latitude.values, 
                            bathy.z.values,
                            levels=(-1000, -100),
                            zorder=1.5
                            )
            except ValueError:
                print("Bathymetry deeper than specified levels.")

        # Add EEZ
        # if eez:
        eez1 = map_add_eez(ax1, zorder=10000, color='blue', linewidth=2, linestyle='-')
                
        # Setup keyword arguments dictionary for plot_regional_assets
        rargs = {}
        rargs['argo'] = argo
        rargs['gliders'] = gliders
        rargs['transform'] = transform['data']  

        # Plot gliders and argo floats


        plot_regional_assets(ax1, **rargs)
        # plot_regional_assets_single_color(ax1, **rargs)

        import cartopy.mpl.ticker as cticker

        # Add gridlines at every 1 degree without labels
        gl = ax1.gridlines(
            crs=ccrs.PlateCarree(),
            draw_labels=False,           # Disable automatic labels
            linestyle="--",
            color="black",
            alpha=0.5,
        )
        gl.xlocator = plt.MultipleLocator(1)  # Set 1-degree interval for gridlines
        gl.ylocator = plt.MultipleLocator(1)
        gl.set_zorder(9000)

       # Set major ticks every 2 degrees (these will have labels)
        ax1.set_xticks(np.arange(-91, -78, 2), crs=ccrs.PlateCarree())
        ax1.set_yticks(np.arange(18, 30, 2), crs=ccrs.PlateCarree())

        # Set minor ticks every 1 degree (these won't have labels)
        ax1.set_xticks(np.arange(-91, -78, 1), minor=True, crs=ccrs.PlateCarree())
        ax1.set_yticks(np.arange(18, 30, 1), minor=True, crs=ccrs.PlateCarree())
    #    # Set major ticks every 2 degrees (these will have labels)
    #     ax1.set_xticks(np.arange(-87.5, -80, 2), crs=ccrs.PlateCarree())
    #     ax1.set_yticks(np.arange(22.5, 29.5, 2), crs=ccrs.PlateCarree())

    #     # Set minor ticks every 1 degree (these won't have labels)
    #     ax1.set_xticks(np.arange(-87.5, -80, 1), minor=True, crs=ccrs.PlateCarree())
    #     ax1.set_yticks(np.arange(22.5, 29.5, 1), minor=True, crs=ccrs.PlateCarree())

        # Apply formatters only to major ticks
        ax1.xaxis.set_major_formatter(cticker.LongitudeFormatter())
        ax1.yaxis.set_major_formatter(cticker.LatitudeFormatter())

        # Customize tick parameters
        ax1.tick_params(axis='both', which='major', labelsize=12, direction='out', length=6, width=1)
        ax1.tick_params(axis='both', which='minor', direction='out', length=6, width=1)
        ax1.tick_params(axis='x', which='both', top=True, labeltop=False)
        ax1.tick_params(axis='y', which='both', right=True, labelright=False)

        # # Add ticks
        # add_ticks(ax1, extent)

        # Set coarsening configs to a variable
        if 'coarsen' in cdict:
            coarsen = region['currents']['coarsen']
        else:
            coarsen['rtofs'] = 1
            coarsen['gofs'] = 1
            coarsen['rtofs (parallel)'] = 1


        # Filled contour for each model variable
        try:
            m1 = ax1.contourf(ds1_depth["lon"], ds1_depth["lat"], mag_r, **qargs)
        except:
            ds1_depth = ds1_depth.sel(time1 = ds1_depth.time)
            _, mag_r = uv2spdir(ds1_depth['u'], ds1_depth['v'])
            m1 = ax1.contourf(ds1_depth["lon"], ds1_depth["lat"], mag_r, **qargs)
        

        # currents["kwargs"]['density'] = 3

        # Add streamlines
        s1 = map_add_currents(ax1, ds1_depth, coarsen=coarsen['rtofs'], **currents["kwargs"])

        #    # Plot transect line on each map
        # point1 = (-87, 22.65)
        # point2 = (-83, 24.25)
        # # point1 = -89, 26.75
        # # point2 = -82, 23

        # # ax1.plot([point1[0], point2[0]], [point1[1], point2[1]], color='red', linewidth=2, transform=ccrs.PlateCarree(), zorder=100)
        # # ax2.plot([point1[0], point2[0]], [point1[1], point2[1]], color='red', linewidth=2, transform=ccrs.PlateCarree(), zorder=100)
        # point1 = -89.01, 23
        # point2 = -83.99, 26

        # # point1 = -89.01, 25.25
        # # point2 = -82.99, 25.25
        

        # # ax1.plot([point1[0], point2[0]], [point1[1], point2[1]], color='red', linewidth=2, transform=ccrs.PlateCarree(), zorder=100)

        
        # point1 = -88.01, 23 # ESPC
        # point2 = -83.99, 24.75 #ESPC

        if point1 is not None and point2 is not None:
            if int(depth) == 0:
                ax1.plot([point1[0], point2[0]], [point1[1], point2[1]], color='red', linewidth=2, transform=ccrs.PlateCarree(), zorder=100)

        if int(depth) == 1500: 
            try:
                # Add loop current contour from WHO Group
                ftime = time.strftime('%Y-%m-%d')
                fname = f'/Users/mikesmith/Downloads/fronts/{ftime}_fronts.mat'
                data = loadmat(fname)
            
                fronts = []
                for item in data['BZ_all'][0]:
                    loop_y = item['y'].T
                    loop_x = item['x'].T

                    hf = ax1.plot(loop_x, loop_y,
                                linestyle=item['LineStyle'][0],
                                color='cyan',
                                linewidth=3, 
                                transform=ccrs.PlateCarree(), 
                                zorder=120
                                )
                    fronts.append(hf)

                    # Add arrows
                    start_lon = item['bx'].T
                    start_lat = item['by'].T
                    end_lon = item['tx'].T
                    end_lat = item['ty'].T

                    for count, _ in enumerate(start_lon):
                        ax1.arrow(
                            start_lon[count][0],
                            start_lat[count][0],
                            end_lon[count][0]-start_lon[count][0],
                            end_lat[count][0]-start_lat[count][0],
                            linewidth=0, 
                            head_width=0.1,
                            shape='full', 
                            fc='cyan', 
                            ec='cyan',
                            transform=ccrs.PlateCarree(),
                            zorder=130,
                            )
                fronts.reverse()
            except FileNotFoundError:
                    print(f"File not found: {fname}. Skipping loop current plot.")
                    fronts = []
                    

        if legend:
            h, l = ax1.get_legend_handles_labels()  # get labels and handles from ax1

            # h.append(hf[0])  # Add the loop current handles to the legend
            # l.append('WHG')

            # Add legend to below the plot axes
            ax3 = fig.add_axes([0.1, 0.02, 0.8, 0.1])  # Adjust these values as needed

            leg = ax3.legend(h, l, ncol=8, loc='center', fontsize=8)
            
            # Add title to legend
            # leg.set_title('Argo Search Window', loc="center", fontsize=9, fontweight="bold", style='italic')
            # ax3.set_axis_off()

            # # # Deal with the third axes
            # if (len(h) > 0) & (len(l) > 0):
        
            #     # Add handles to legend
            #     leg = ax1.legend(h, l, ncol=cols, loc='center', fontsize=8)

            #     # Add title to legend
            #     t0 = []
            #     if isinstance(argo, pd.DataFrame):
            #         if not argo.empty:
            #             t0.append(argo.index.min()[1])

            #     if isinstance(gliders, pd.DataFrame):
            #         if not gliders.empty:
            #             t0.append(gliders.index.min()[1])

            #     if len(t0) > 0:
            #         t0 = min(t0).strftime('%Y-%m-%d %H:00:00')
            #     else:
            #         t0 = None

            t0 = time - pd.Timedelta(hours=366)
            t0_str = t0.strftime('%Y-%m-%dT%HZ')
            t1_str = time.strftime('%Y-%m-%dT%HZ')
            legstr = f'Argo Search Window: {t0_str} to {t1_str}'
            leg.set_title(legstr, prop={'size': 9, 'weight': 'bold', 'style': 'italic'})
            #     # ax3.set_title(legstr, loc="center", fontsize=9, fontweight="bold", style='italic')
            ax3.set_axis_off()

            # leg.set_zorder(10001)  

        if cs1 is not None:
            proxy = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in bathy_colors]
            proxy.reverse()
            bathy_leg = ax1.legend(proxy, ["0-100m", "100-1000m", "1000+m"], loc='lower left')
            bathy_leg.set_zorder(10001)
            
        # plot_hurricane_track(ax1, time, basin, storm_id="AL092024", linecolor='white', markersize=60)
        # plot_hurricane_track(ax1, time, basin, storm_id="AL142024", linecolor='white', markersize=60)
    
        # Add colorbar to first axes
        cb = fig.colorbar(m1, ax=ax1, orientation="vertical", shrink=.8, aspect=20)#, shrink=0.7, aspect=20*0.7)
        cb.ax.tick_params(labelsize=12)
        cb.set_label(f'Magnitude (m/s)', fontsize=12, fontweight="bold")

        # Set tick labels to 2 decimal places
        cb.formatter = FormatStrFormatter('%.2f')
        cb.update_ticks()


        # Create a string for the title of the plot
        title_time = time.strftime("%Y-%m-%d %HZ")
        title_str = f"Currents {depth}m - {ds1.model} - {title_time}\n"
        ax1.set_title(title_str, fontsize=18, fontweight='bold')
        # plt.suptitle(title_str, fontsize=20, fontweight="bold")
        
        # fig.tight_layout()
        # fig.subplots_adjust(top=0.95, bottom=0.2)
 

        # Save figure
        fig.savefig(save_file_q, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
        _register(save_file_q)
        if colorbar:
            cb.remove()
            
        # Delete contour handles and remove colorbar axes to use figure
        s1.lines.remove()
        remove_quiver_handles(ax1)
        m1.remove()

def plot_model_region_single_streamplot_grase_movie(ds1, region,
                                                    bathy=None,
                                                    argo=None,
                                                    gliders=None,
                                                    currents=None,
                                                    eez=True,
                                                    cols=6,
                                                    transform=dict(map=proj['map'], 
                                                                    data=proj['data']
                                                                    ),
                                                    path_save=os.getcwd(),
                                                    figsize=(14,8),
                                                    dpi=150,
                                                    colorbar=True,
                                                    overwrite=False,
                                                    legend=False,
                                                    point1 = None,
                                                    point2 = None
                                                    ):

    time = pd.to_datetime(ds1.time.data)
    extent = region['extent']
    cdict = region['currents']
    
    # Iterate through the variables to be plotted for each region. 
    # This dict contains information on what variables and depths to plot. 
    for depth in cdict['depths']:
        print(f"Plotting currents @ {depth}m")
        ds1_depth = ds1.sel(depth=depth, method='nearest')

        # Plot currents with magnitude and direction
        quiver_dir = path_save / f"currents_{depth}m" / time.strftime('%Y/%m')
        os.makedirs(quiver_dir, exist_ok=True)

        # Generate descriptive filename
        sname = f'{region["folder"]}_{time.strftime("%Y-%m-%dT%HZ")}_currents-{depth}m_{ds1.model.lower()}'
        save_file_q = quiver_dir / f"{sname}.png"

        # Check if filename already exists
        if save_file_q.is_file():
            if not overwrite:
                print(f"{sname} exists. Overwrite: False. Skipping.")
                continue
            else:
                print(f"{sname} exists. Overwrite: True. Replotting.")

        # Convert u and v radial velocities to magnitude
        _, mag_r = uv2spdir(ds1_depth['u'], ds1_depth['v'])

        # Initialize qargs dictionary for input into contour plot of magnitude
        qargs = {}
        qargs['transform'] = transform['data']
        qargs['cmap'] = cmocean.cm.speed
        qargs['extend'] = "max"

        levels = currents_colorbar_levels(cdict, depth)
        if levels is not None:
            qargs['levels'] = levels


        # Initialize figure
        # Adjust the figure size to create more space at the bottom
        fig = plt.figure(figsize=figsize)  # Adjusted figure size

        # Create main plot axes
        ax1 = fig.add_subplot(1, 1, 1, projection=proj['map'])

        # Create an additional axes for the legend at the bottom
        # ax3 = fig.add_axes([0.1, 0.05, 0.8, 0.05])  # Adjust these values as needed
        
        create(extent, ax=ax1, ticks=False, zorder=5000)

        # Add black border around the map
        for spine in ax1.spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(2)  # Adjust thickness as needed

        # if bathy:       
        #     try:
        #         add_bathymetry(ax1,
        #                     bathy.longitude.values, 
        #                     bathy.latitude.values, 
        #                     bathy.z.values,
        #                     levels=(-1000, -100),
        #                     zorder=1.5
        #                     )
        #     except ValueError:
        #         print("Bathymetry deeper than specified levels.")

        if bathy is not None:
            try:
                bh = add_bathymetry(
                    ax1,
                    bathy.longitude,
                    bathy.latitude,
                    bathy.z,
                    levels=(-1000, -100)
                )
                bathy_levels = [-8000, -1000, -100, 0]
                bathy_colors = ['cornflowerblue', cfeature.COLORS['water'], 'lightsteelblue']
                cs1 = ax1.contourf(
                    bathy['longitude'],
                    bathy['latitude'],
                    bathy['z'],
                    bathy_levels,
                    colors=bathy_colors,
                    transform=ccrs.PlateCarree(),
                    zorder=50
                )
            except Exception:
                print("Failed to add filled bathymetry.")
                cs1 = None


        # Add EEZ
        # if eez:
        eez1 = map_add_eez(ax1, zorder=10000, color='blue', linewidth=2, linestyle='-')
                
        # Setup keyword arguments dictionary for plot_regional_assets
        rargs = {}
        rargs['argo'] = argo
        rargs['gliders'] = gliders
        rargs['transform'] = transform['data']  

        # Plot gliders and argo floats


        # plot_regional_assets(ax1, **rargs)
        plot_regional_assets_single_color(ax1, time=time, **rargs)

        import cartopy.mpl.ticker as cticker

        # Add gridlines at every 1 degree without labels
        gl = ax1.gridlines(
            crs=ccrs.PlateCarree(),
            draw_labels=False,           # Disable automatic labels
            linestyle="--",
            color="black",
            alpha=0.5,
        )
        gl.xlocator = plt.MultipleLocator(1)  # Set 1-degree interval for gridlines
        gl.ylocator = plt.MultipleLocator(1)
        gl.set_zorder(9000)

    #    Set major ticks every 2 degrees (these will have labels)
        ax1.set_xticks(np.arange(-91, -79, 2), crs=ccrs.PlateCarree())
        ax1.set_yticks(np.arange(18, 30, 2), crs=ccrs.PlateCarree())

    #     # Set minor ticks every 1 degree (these won't have labels)
        ax1.set_xticks(np.arange(-91, -79, 1), minor=True, crs=ccrs.PlateCarree())
        ax1.set_yticks(np.arange(18, 30, 1), minor=True, crs=ccrs.PlateCarree())

    #    # Set major ticks every 2 degrees (these will have labels)
    #     ax1.set_xticks(np.arange(-87.5, -80, 2), crs=ccrs.PlateCarree())
    #     ax1.set_yticks(np.arange(22.5, 29.5, 2), crs=ccrs.PlateCarree())

    #     # Set minor ticks every 1 degree (these won't have labels)
    #     ax1.set_xticks(np.arange(-87.5, -80, 1), minor=True, crs=ccrs.PlateCarree())
    #     ax1.set_yticks(np.arange(22.5, 29.5, 1), minor=True, crs=ccrs.PlateCarree())

        # Apply formatters only to major ticks
        ax1.xaxis.set_major_formatter(cticker.LongitudeFormatter())
        ax1.yaxis.set_major_formatter(cticker.LatitudeFormatter())

        # Customize tick parameters
        ax1.tick_params(axis='both', which='major', labelsize=12, direction='out', length=6, width=1)
        ax1.tick_params(axis='both', which='minor', direction='out', length=6, width=1)
        ax1.tick_params(axis='x', which='both', top=True, labeltop=False)
        ax1.tick_params(axis='y', which='both', right=True, labelright=False)

        # # Add ticks
        # add_ticks(ax1, extent)

        # Set coarsening configs to a variable
        if 'coarsen' in cdict:
            coarsen = region['currents']['coarsen']
        else:
            coarsen['rtofs'] = 1
            coarsen['gofs'] = 1
            coarsen['rtofs (parallel)'] = 1

        # Filled contour for each model variable
        qargs['zorder'] = 5000
        m1 = ax1.contourf(ds1_depth["lon"], ds1_depth["lat"], mag_r, **qargs)

        currents["kwargs"]['density'] = 3

        # Add streamlines
        s1 = map_add_currents(ax1, ds1_depth, coarsen=coarsen['rtofs'], **currents["kwargs"])
        # s1.set_zorder(6000)

        #    # Plot transect line on each map
        # point1 = (-87, 22.65)
        # point2 = (-83, 24.25)
        # # point1 = -89, 26.75
        # # point2 = -82, 23

        # # ax1.plot([point1[0], point2[0]], [point1[1], point2[1]], color='red', linewidth=2, transform=ccrs.PlateCarree(), zorder=100)
        # # ax2.plot([point1[0], point2[0]], [point1[1], point2[1]], color='red', linewidth=2, transform=ccrs.PlateCarree(), zorder=100)
        # point1 = -89.01, 23
        # point2 = -83.99, 26

        # # point1 = -89.01, 25.25
        # # point2 = -82.99, 25.25
        

        # # ax1.plot([point1[0], point2[0]], [point1[1], point2[1]], color='red', linewidth=2, transform=ccrs.PlateCarree(), zorder=100)

        
        # point1 = -88.01, 23 # ESPC
        # point2 = -83.99, 24.75 #ESPC

        if point1 is not None and point2 is not None:
            if int(depth) == 0:
                ax1.plot([point1[0], point2[0]], [point1[1], point2[1]], color='red', linewidth=2, transform=ccrs.PlateCarree(), zorder=100)

        # if int(depth) == 0: 
        #     try:
        # Add loop current contour from WHO Group
        ftime = time.strftime('%Y-%m-%d')
        fname = f'/Users/mikesmith/Downloads/fronts/{ftime}_fronts.mat'
        data = loadmat(fname)
    
        fronts = []
        for item in data['BZ_all'][0]:
            loop_y = item['y'].T
            loop_x = item['x'].T

            hf = ax1.plot(loop_x, loop_y,
                        linestyle=item['LineStyle'][0],
                        color='cyan',
                        linewidth=3, 
                        transform=ccrs.PlateCarree(), 
                        zorder=5100
                        )
            fronts.append(hf)

            # Add arrows
            start_lon = item['bx'].T
            start_lat = item['by'].T
            end_lon = item['tx'].T
            end_lat = item['ty'].T

            for count, _ in enumerate(start_lon):
                ax1.arrow(
                    start_lon[count][0],
                    start_lat[count][0],
                    end_lon[count][0]-start_lon[count][0],
                    end_lat[count][0]-start_lat[count][0],
                    linewidth=0, 
                    head_width=0.1,
                    shape='full', 
                    fc='cyan', 
                    ec='cyan',
                    transform=ccrs.PlateCarree(),
                    zorder=5100,
                    )
        fronts.reverse()
            # except FileNotFoundError:
            #         print(f"File not found: {fname}. Skipping loop current plot.")
            #         fronts = []
                    

        if legend:
            h, l = ax1.get_legend_handles_labels()  # get labels and handles from ax1

            # h.append(hf[0])  # Add the loop current handles to the legend
            # l.append('WHG')

            # Add legend to below the plot axes
            ax3 = fig.add_axes([0.1, 0.02, 0.8, 0.1])  # Adjust these values as needed

            leg = ax3.legend(h, l, ncol=8, loc='center', fontsize=8)
            
            # Add title to legend
            # leg.set_title('Argo Search Window', loc="center", fontsize=9, fontweight="bold", style='italic')
            # ax3.set_axis_off()

            # # # Deal with the third axes
            # if (len(h) > 0) & (len(l) > 0):
        
            #     # Add handles to legend
            #     leg = ax1.legend(h, l, ncol=cols, loc='center', fontsize=8)

            #     # Add title to legend
            #     t0 = []
            #     if isinstance(argo, pd.DataFrame):
            #         if not argo.empty:
            #             t0.append(argo.index.min()[1])

            #     if isinstance(gliders, pd.DataFrame):
            #         if not gliders.empty:
            #             t0.append(gliders.index.min()[1])

            #     if len(t0) > 0:
            #         t0 = min(t0).strftime('%Y-%m-%d %H:00:00')
            #     else:
            #         t0 = None

            t0 = time - pd.Timedelta(hours=366)
            t0_str = t0.strftime('%Y-%m-%dT%HZ')
            t1_str = time.strftime('%Y-%m-%dT%HZ')
            legstr = f'Argo Search Window: {t0_str} to {t1_str}'
            leg.set_title(legstr, prop={'size': 9, 'weight': 'bold', 'style': 'italic'})
            #     # ax3.set_title(legstr, loc="center", fontsize=9, fontweight="bold", style='italic')
            ax3.set_axis_off()
        
        if cs1 is not None:
            proxy = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in bathy_colors]
            proxy.reverse()
            bathy_leg = ax1.legend(proxy, ["0-100m", "100-1000m", "1000+m"], loc='lower left')
            bathy_leg.set_zorder(10001)
            

            # leg.set_zorder(10001)  
            
        # plot_hurricane_track(ax1, time, basin, storm_id="AL092024", linecolor='white', markersize=60)
        # plot_hurricane_track(ax1, time, basin, storm_id="AL142024", linecolor='white', markersize=60)
    
        # Add colorbar to first axes
        cb = fig.colorbar(m1, ax=ax1, orientation="vertical", shrink=.8, aspect=20)#, shrink=0.7, aspect=20*0.7)
        cb.ax.tick_params(labelsize=12)
        cb.set_label(f'Speed (m/s)', fontsize=12, fontweight="bold")

        # Set tick labels to 2 decimal places
        cb.formatter = FormatStrFormatter('%.2f')
        cb.update_ticks()


        # Create a string for the title of the plot
        title_time = time.strftime("%Y-%m-%d %HZ")
        title_str = f"Currents {depth}m - {ds1.model} - {title_time}\n"
        ax1.set_title(title_str, fontsize=18, fontweight='bold')
        # plt.suptitle(title_str, fontsize=20, fontweight="bold")
        
        # fig.tight_layout()
        # fig.subplots_adjust(top=0.95, bottom=0.2)
 

        # Save figure
        fig.savefig(save_file_q, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
        _register(save_file_q)
        if colorbar:
            cb.remove()
            
        # Delete contour handles and remove colorbar axes to use figure
        s1.lines.remove()
        remove_quiver_handles(ax1)
        m1.remove()

def plot_model_region_single_streamplot_grase_cnaps(ds1, region,
                                        bathy=None,
                                        argo=None,
                                        gliders=None,
                                        currents=None,
                                        eez=True,
                                        cols=6,
                                        transform=dict(map=proj['map'], 
                                                        data=proj['data']
                                                        ),
                                        path_save=os.getcwd(),
                                        figsize=(14,8),
                                        dpi=150,
                                        colorbar=True,
                                        overwrite=False,
                                        legend=False,
                                        point1 = None,
                                        point2 = None
                                        ):

    time = pd.to_datetime(ds1.time.data)
    extent = region['extent']
    cdict = region['currents']

    # Define the region you want (lon/lat box)
    lon_min, lon_max, lat_min, lat_max = extent

    lon_min, lon_max, lat_min, lat_max = ds1.lon_rho.min(), ds1.lon_rho.max(), ds1.lat_rho.min(), ds1.lat_rho.max()

    # build masks for each staggered grid ------------------------------------------
    mask_u = (
        (ds1.lon_u >= lon_min) & (ds1.lon_u <= lon_max) &
        (ds1.lat_u >= lat_min) & (ds1.lat_u <= lat_max)
    )
    mask_v = (
        (ds1.lon_v >= lon_min) & (ds1.lon_v <= lon_max) &
        (ds1.lat_v >= lat_min) & (ds1.lat_v <= lat_max)
    )
    
    # Iterate through the variables to be plotted for each region. 
    # This dict contains information on what variables and depths to plot. 
    for depth in cdict['depths']:
        # Convert to negative depth
        depth = -depth

        print(f"Plotting currents @ {depth}m")
        u = ds1.u.where(mask_u, drop=True).sel(z_rho_u=depth, method='nearest')   # surface layer
        v = ds1.v.where(mask_v, drop=True).sel(z_rho_v=depth, method='nearest')
        # u = ds1.sel(z_rho_u=depth, method='nearest')   # surface layer
        # v = ds1.sel(z_rho_v=depth, method='nearest')
        # ds1_depth = ds1.sel(depth=depth, method='nearest')

        # ── 2.  average to ρ‑points (quick visual method) ─────────────────────────────
        u_rho = 0.5 * (u + u.roll(xi_u=-1, roll_coords=False)).isel(xi_u=slice(None, -1))
        v_rho = 0.5 * (v + v.roll(eta_v=-1, roll_coords=False)).isel(eta_v=slice(None, -1))

        # lon/lat on the ρ grid, clipped to match the averaged arrays
        lon = ds1.lon_rho.sel(
            eta_rho=u_rho.eta_rho, xi_rho=u_rho.xi_u
        )
        lat = ds1.lat_rho.sel(
            eta_rho=u_rho.eta_rho, xi_rho=u_rho.xi_u
        )

        # ── 3.  thin the field so lines don’t overlap ─────────────────────────────────
        step = 4
        x = lon[::step, ::step]
        y = lat[::step, ::step]
        u_plot = u_rho[::step, ::step]
        v_plot = v_rho[::step, ::step]

        # Plot currents with magnitude and direction
        quiver_dir = path_save / f"currents_{-depth}m" / time.strftime('%Y/%m')
        os.makedirs(quiver_dir, exist_ok=True)

        # Generate descriptive filename
        sname = f'{region["folder"]}_{time.strftime("%Y-%m-%dT%HZ")}_currents-{-depth}m_{ds1.model.lower()}'
        save_file_q = quiver_dir / f"{sname}.png"

        # Check if filename already exists
        if save_file_q.is_file():
            if not overwrite:
                print(f"{sname} exists. Overwrite: False. Skipping.")
                continue
            else:
                print(f"{sname} exists. Overwrite: True. Replotting.")

        # Convert u and v radial velocities to magnitude
        _, mag_r = uv2spdir(u_plot, v_plot)
        # mag_r = np.hypot(u_plot, v_plot)

        # Initialize qargs dictionary for input into contour plot of magnitude
        qargs = {}
        qargs['transform'] = transform['data']
        qargs['cmap'] = cmocean.cm.speed
        qargs['extend'] = "max"

        levels = currents_colorbar_levels(cdict, depth)
        if levels is not None:
            qargs['levels'] = levels


        # Initialize figure
        # Adjust the figure size to create more space at the bottom
        fig = plt.figure(figsize=figsize)  # Adjusted figure size

        # Create main plot axes
        ax1 = fig.add_subplot(1, 1, 1, projection=proj['map'])

        # Create an additional axes for the legend at the bottom
        # ax3 = fig.add_axes([0.1, 0.05, 0.8, 0.05])  # Adjust these values as needed
        
        create(extent, ax=ax1, ticks=False)

        if bathy:       
            try:
                add_bathymetry(ax1,
                            bathy.longitude.values, 
                            bathy.latitude.values, 
                            bathy.z.values,
                            levels=(-1000, -100),
                            zorder=1.5
                            )
            except ValueError:
                print("Bathymetry deeper than specified levels.")

        # Add EEZ
        # if eez:
        eez1 = map_add_eez(ax1, zorder=10000, color='blue', linewidth=2, linestyle='-')
                
        # Setup keyword arguments dictionary for plot_regional_assets
        rargs = {}
        rargs['argo'] = argo
        rargs['gliders'] = gliders
        rargs['transform'] = transform['data']  

        # Plot gliders and argo floats
        plot_regional_assets(ax1, **rargs)
        # plot_regional_assets_single_color(ax1, **rargs)
        import cartopy.mpl.ticker as cticker

        # Add gridlines at every 1 degree without labels
        gl = ax1.gridlines(
            crs=ccrs.PlateCarree(),
            draw_labels=False,           # Disable automatic labels
            linestyle="--",
            color="black",
            alpha=0.5,
        )
        gl.xlocator = plt.MultipleLocator(1)  # Set 1-degree interval for gridlines
        gl.ylocator = plt.MultipleLocator(1)
        gl.set_zorder(9000)

       # Set major ticks every 2 degrees (these will have labels)
        ax1.set_xticks(np.arange(-91, -80, 2), crs=ccrs.PlateCarree())
        ax1.set_yticks(np.arange(18, 30, 2), crs=ccrs.PlateCarree())

        # Set minor ticks every 1 degree (these won't have labels)
        ax1.set_xticks(np.arange(-91, -80, 1), minor=True, crs=ccrs.PlateCarree())
        ax1.set_yticks(np.arange(18, 30, 1), minor=True, crs=ccrs.PlateCarree())

        # Apply formatters only to major ticks
        ax1.xaxis.set_major_formatter(cticker.LongitudeFormatter())
        ax1.yaxis.set_major_formatter(cticker.LatitudeFormatter())

        # Customize tick parameters
        ax1.tick_params(axis='both', which='major', labelsize=12, direction='out', length=6, width=1)
        ax1.tick_params(axis='both', which='minor', direction='out', length=6, width=1)

        # # Add ticks
        # add_ticks(ax1, extent)

        # Set coarsening configs to a variable
        if 'coarsen' in cdict:
            coarsen = region['currents']['coarsen']
        else:
            coarsen['rtofs'] = 1
            coarsen['gofs'] = 1
            coarsen['rtofs (parallel)'] = 1
            coarsen['cnaps'] = 1

        # Filled contour for each model variable
        m1 = ax1.contourf(x, y, mag_r, **qargs)

        currents["kwargs"]['density'] = 3

        # Add streamlines
        # s1 = map_add_currents(ax1, ds1_depth, coarsen=coarsen['rtofs'], **currents["kwargs"])

        lons = x
        lats = y
        u = u_plot
        v = v_plot

        sargs = {}
        sargs["transform"] = ccrs.PlateCarree()
        sargs["density"] = 3
        sargs["linewidth"] = .75
        sargs["color"] = 'black'

        s1 = ax1.streamplot(lons, lats, u, v, **sargs)

        #    # Plot transect line on each map
        # point1 = (-87, 22.65)
        # point2 = (-83, 24.25)
        # # point1 = -89, 26.75
        # # point2 = -82, 23

        # # ax1.plot([point1[0], point2[0]], [point1[1], point2[1]], color='red', linewidth=2, transform=ccrs.PlateCarree(), zorder=100)
        # # ax2.plot([point1[0], point2[0]], [point1[1], point2[1]], color='red', linewidth=2, transform=ccrs.PlateCarree(), zorder=100)
        # point1 = -89.01, 23
        # point2 = -83.99, 26

        # # point1 = -89.01, 25.25
        # # point2 = -82.99, 25.25
        

        # # ax1.plot([point1[0], point2[0]], [point1[1], point2[1]], color='red', linewidth=2, transform=ccrs.PlateCarree(), zorder=100)

        
        # point1 = -88.01, 23 # ESPC
        # point2 = -83.99, 24.75 #ESPC

        if point1 is not None and point2 is not None:
            if int(depth) == 0:
                ax1.plot([point1[0], point2[0]], [point1[1], point2[1]], color='red', linewidth=2, transform=ccrs.PlateCarree(), zorder=100)

        if int(depth) == 0: 
            try:
                # Add loop current contour from WHO Group
                ftime = time.strftime('%Y-%m-%d')
                fname = f'/Users/mikesmith/Downloads/{ftime}_fronts.mat'
                data = loadmat(fname)
            
                fronts = []
                for item in data['BZ_all'][0]:
                    loop_y = item['y'].T
                    loop_x = item['x'].T

                    hf = ax1.plot(loop_x, loop_y,
                                linestyle=item['LineStyle'][0],
                                color='cyan',
                                linewidth=3, 
                                transform=ccrs.PlateCarree(), 
                                zorder=120
                                )
                    fronts.append(hf)

                    # Add arrows
                    start_lon = item['bx'].T
                    start_lat = item['by'].T
                    end_lon = item['tx'].T
                    end_lat = item['ty'].T

                    for count, _ in enumerate(start_lon):
                        ax1.arrow(
                            start_lon[count][0],
                            start_lat[count][0],
                            end_lon[count][0]-start_lon[count][0],
                            end_lat[count][0]-start_lat[count][0],
                            linewidth=0, 
                            head_width=0.1,
                            shape='full', 
                            fc='cyan', 
                            ec='cyan',
                            transform=ccrs.PlateCarree(),
                            zorder=130,
                            )
                fronts.reverse()
            except FileNotFoundError:
                    print(f"File not found: {fname}. Skipping loop current plot.")
                    fronts = []
                    

        if legend:
            h, l = ax1.get_legend_handles_labels()  # get labels and handles from ax1

            # h.append(hf[0])  # Add the loop current handles to the legend
            # l.append('WHG')

            # Add legend to below the plot axes
            ax3 = fig.add_axes([0.1, 0.02, 0.8, 0.1])  # Adjust these values as needed

            leg = ax3.legend(h, l, ncol=8, loc='center', fontsize=8)
            
            # Add title to legend
            # leg.set_title('Argo Search Window', loc="center", fontsize=9, fontweight="bold", style='italic')
            # ax3.set_axis_off()

            # # # Deal with the third axes
            # if (len(h) > 0) & (len(l) > 0):
        
            #     # Add handles to legend
            #     leg = ax1.legend(h, l, ncol=cols, loc='center', fontsize=8)

            #     # Add title to legend
            #     t0 = []
            #     if isinstance(argo, pd.DataFrame):
            #         if not argo.empty:
            #             t0.append(argo.index.min()[1])

            #     if isinstance(gliders, pd.DataFrame):
            #         if not gliders.empty:
            #             t0.append(gliders.index.min()[1])

            #     if len(t0) > 0:
            #         t0 = min(t0).strftime('%Y-%m-%d %H:00:00')
            #     else:
            #         t0 = None

            t0 = time - pd.Timedelta(hours=366)
            t0_str = t0.strftime('%Y-%m-%dT%HZ')
            t1_str = time.strftime('%Y-%m-%dT%HZ')
            legstr = f'Argo Search Window: {t0_str} to {t1_str}'
            leg.set_title(legstr, prop={'size': 9, 'weight': 'bold', 'style': 'italic'})
            #     # ax3.set_title(legstr, loc="center", fontsize=9, fontweight="bold", style='italic')
            ax3.set_axis_off()

            # leg.set_zorder(10001)  
            
        # plot_hurricane_track(ax1, time, basin, storm_id="AL092024", linecolor='white', markersize=60)
        # plot_hurricane_track(ax1, time, basin, storm_id="AL142024", linecolor='white', markersize=60)
    
        # Add colorbar to first axes
        cb = fig.colorbar(m1, ax=ax1, orientation="vertical", shrink=.8, aspect=20)#, shrink=0.7, aspect=20*0.7)
        cb.ax.tick_params(labelsize=12)
        cb.set_label(f'Magnitude (m/s)', fontsize=12, fontweight="bold")

        # Set tick labels to 2 decimal places
        cb.formatter = FormatStrFormatter('%.2f')
        cb.update_ticks()


        # Create a string for the title of the plot
        title_time = time.strftime("%Y-%m-%d %HZ")
        title_str = f"Currents {int(-u.z_rho_u.values)}m - {ds1.model} - {title_time}\n"
        ax1.set_title(title_str, fontsize=18, fontweight='bold')
        # plt.suptitle(title_str, fontsize=20, fontweight="bold")
        
        # fig.tight_layout()
        # fig.subplots_adjust(top=0.95, bottom=0.2)
 

        # Save figure
        fig.savefig(save_file_q, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
        _register(save_file_q)
        if colorbar:
            cb.remove()
            
        # Delete contour handles and remove colorbar axes to use figure
        s1.lines.remove()
        remove_quiver_handles(ax1)
        m1.remove()


import datetime 
def plot_sst(ds1, ds2, region,
             rtofs_200=None,
             bathy=None,
             argo=None,
             gliders=None,
             cols=6,
             satellite='GOES-16',
             transform=dict(
                 map=proj['map'],
                 data=proj['data']
                 ),
             path_save=os.getcwd(),
             figsize=(14,8),
             dpi=150,
             colorbar=True,
             overwrite=False
             ):
    k = 'temperature'
    depth = 0
    time = pd.to_datetime(ds1.time.data)
    sst_time = pd.to_datetime(ds2.time.data)
    # Create subdirectory for depth under variable subdirectory
    save_dir_final = path_save / f"{k}_{depth}m" / time.strftime('%Y/%m')
    os.makedirs(save_dir_final, exist_ok=True)

    satellite_tag = satellite.replace('-', '').upper()
    sname = f'{"-".join(region["folder"].split("_"))}_{time.strftime("%Y-%m-%dT%H%M%SZ")}_{k}-{depth}m_{ds1.model.lower()}-vs-{satellite_tag}'

    # Explicit .png: matplotlib appends it anyway, and the existence check
    # below has to look for the file that is actually written.
    sfname = save_dir_final / f"{sname}.png"

    if sfname.is_file():
        if not overwrite:
            print(f"{sfname} exists. Overwrite: False. Skipping.")
            return
        else:
            print(f"{sfname} exists. Overwrite: True. Replotting.")

    extent = region['extent']

    # Create subdirectory for region
    # region_file_str = ('_').join(region_name.lower().split(' '))
    # path_save_region = path_save / region['folder']
    
    # # Create a map figure and serialize it if one doesn't already exist
    # region_name = "_".join(region["name"].split(' ')).lower()
    # mdir = path_save / "mapfigs"
    # os.makedirs(mdir, exist_ok=True)
    # sfig = mdir / f"{region_name}_fig.pkl"

    # if not sfig.exists():
    # Create figure

    grid = """
    RG
    LL
    """

    fig, _ = plt.subplot_mosaic(
        grid,
        figsize=figsize,
        layout="constrained",
        subplot_kw={
            'projection': transform['map']
            },
        gridspec_kw={
            # set the height ratios between the rows
            "height_ratios": [4, 1],
            # set the width ratios between the columns
            # # "width_ratios": [1],
            },
        )
    axs = fig.axes
    ax1 = axs[0] # Model 1
    ax2 = axs[1] # Model 2
    ax3 = axs[2] # Legend for argo/gliders

    # Set map extent
    ax1.set_extent(extent)
    ax2.set_extent(extent)
          
    # Make the map pretty
    add_features(ax1)# zorder=0)
    add_features(ax2)# zorder=0)

    # Add bathymetry lines
    if bathy:
        try:
            add_bathymetry(ax1,
                            bathy.longitude.values, 
                            bathy.latitude.values, 
                            bathy.z.values,
                            levels=(-1000, -100),
                            zorder=1.5)
            add_bathymetry(ax2,
                            bathy.longitude.values, 
                            bathy.latitude.values, 
                            bathy.z.values,
                            levels=(-1000, -100),
                            zorder=1.5)
        except ValueError:
            print("Bathymetry deeper than specified levels.")

    # Add ticks
    add_ticks(ax1, extent, label_left=True)
    add_ticks(ax2, extent, label_left=False, label_right=True)

    # Plot gliders and argo floats
    rargs = {}
    rargs['argo'] = argo
    rargs['gliders'] = gliders
    rargs['transform'] = transform['data']  
    plot_regional_assets(ax1, **rargs)
    plot_regional_assets(ax2, **rargs)

    # Label the subplots with model/satellite name and their respective times
    _satellite_product = {'GOES-16': 'GOES-16 (Hourly)', 'GOES-19': 'GOES-19 (Daily Avg)'}
    satellite_display = _satellite_product.get(satellite, satellite)
    ax1.set_title(f"{ds1.model}\n{time.strftime('%Y-%m-%d %H:%M UTC')}", fontsize=14, fontweight="bold")
    ax2.set_title(f"{satellite_display}\n{sst_time.strftime('%Y-%m-%d %H:%M UTC')}", fontsize=14, fontweight="bold")
    txt = plt.suptitle("", fontsize=22, fontweight="bold")
    
    # Deal with the third axes
    h, l = ax1.get_legend_handles_labels()  # get labels and handles from ax1
    if (len(h) > 0) & (len(l) > 0):
        
        # Add handles to legend
        legend = ax3.legend(h, l, ncol=cols, loc='center', fontsize=8)

        # Add title to legend
        t0 = []
        if isinstance(argo, pd.DataFrame):
            if not argo.empty:
                t0.append(argo.index.min()[1])

        if isinstance(gliders, pd.DataFrame):
            if not gliders.empty:
                t0.append(gliders.index.min()[1])

        if len(t0) > 0:
            t0 = min(t0).strftime('%Y-%m-%d %H:00:00')
        else:
            t0 = None
        legstr = f'Glider/Argo Search Window: {t0} to {str(time)}'
        ax3.set_title(legstr, loc="center", fontsize=9, fontweight="bold", style='italic')
        legend._legend_box.sep = 1
        # plt.figtext(0.5, 0.001, legstr, ha="center", fontsize=10, fontweight='bold')
    ax3.set_axis_off()

    # Iterate through the variables to be plotted for each region. 
    # This dict contains information on what variables and depths to plot. 
    # for k, v in region["variables"].items():
    k = 'temperature'
    depth = 0
    # Create subdirectory for variable under region directory
    var_str = ' '.join(k.split('_')).title()

    print(f"Plotting {k} @ 0m")
    rsub = ds1[k].sel(depth=0)
    gsub = ds2['SST_C']
            
            
    # Create subdirectory for depth under variable subdirectory
    save_dir_final = path_save / f"{k}_{depth}m" / time.strftime('%Y/%m')
    os.makedirs(save_dir_final, exist_ok=True)


    # Create subdirectory for depth under variable subdirectory
    save_dir_final = path_save / f"{k}_{depth}m" / time.strftime('%Y/%m')
    os.makedirs(save_dir_final, exist_ok=True)

    # Create a file name to save the plot as
    # sname = f'{ds1.model}_vs_{ds2.model}_{k}-{time.strftime("%Y-%m-%dT%H%M%SZ")}'
    save_file = save_dir_final / f"{sname}.png"
                    
    # Add the super title (title for both subplots)
    txt.set_text(f"{var_str} ({depth} m)\n")

    # Create dictionary for variable argument inputs for contourf
    vargs = {}
    vargs['transform'] = transform['data']
    vargs['transform_first'] = True
    vargs['cmap'] = cmaps(ds1[k].name)
    vargs['extend'] = "both"

    vargs['vmin'] = region['variables']['temperature'][0]['limits'][0]
    vargs['vmax'] = region['variables']['temperature'][0]['limits'][1]
    vargs['levels'] = np.arange(
        region['variables']['temperature'][0]['limits'][0],
        region['variables']['temperature'][0]['limits'][1],
        region['variables']['temperature'][0]['limits'][2]
        )

    # Filled contour for each model variable
    if (rsub['lon'].ndim == 1) & rsub['lat'].ndim == 1:
        rlons, rlats = np.meshgrid(rsub['lon'], rsub['lat'])
    else:
        rlons = rsub['lon']
        rlats = rsub['lat']
    h1 = ax1.contourf(rlons, rlats, rsub.squeeze(), **vargs)

    # Check if ndims are 1, transform_first requires 2d array
    if (gsub['lon'].ndim == 1) & gsub['lat'].ndim == 1:
        glons, glats = np.meshgrid(gsub['lon'], gsub['lat'])
    else:
        glons = gsub['lon']
        glats = gsub['lat']
    h2 = ax2.contourf(glons, glats, gsub.squeeze(), **vargs)

    # Add contour lines for 15°C isotherm in MAB. This identifies the north wall of the Gulf Stream
    # if region['name'] == 'Mid Atlantic Bight' and k == 'temperature' and depth == 200:
    #     ax1.contour(rlons, rlats, rsub.squeeze(), levels=[15], colors='red', transform=transform['data'], zorder=10000)
    #     ax2.contour(rlons, rlats, rsub.squeeze(), levels=[15], colors='red', transform=transform['data'], zorder=10000)

    if colorbar:
        cb = fig.colorbar(h1, ax=axs[:2], orientation="horizontal", shrink=.95, aspect=80)#, shrink=0.7, aspect=20*0.7)
        cb.ax.tick_params(labelsize=12)
        cb.set_label(f'{k.title()} ({rsub.units})', fontsize=12, fontweight="bold")

    # Add EEZ
    # eez1 = map_add_eez(ax1, zorder=10)
    # eez2 = map_add_eez(ax2, zorder=10)
    # points = [(-75.22321918204588, 35.06592247775561), (-74.45437209443314, 35.612148199326924), (-74.35516601861214, 35.81056035096893), (-74.13195234801489, 35.95936946470042), (-73.83433412055189, 36.083377059476675), (-73.56151741204414, 36.157781616342426), (-72.7926703244314, 36.75301807126843), (-72.71826576756564, 37.025834779776176), (-72.84227336234188, 37.29865148828392), (-72.5942581727894, 37.472262120970676), (-72.32144146428163, 37.64587275365743), (-72.17263235055013, 37.819483386344174), (-71.8998156420424, 38.04269705694143), (-71.47818981980313, 38.16670465171768), (-71.18057159234013, 38.19150617067293), (-70.9077548838324, 38.19150617067293), (-70.53573209950363, 38.09230009485193), (-70.16370931517488, 37.96829250007568), (-69.84128956875665, 37.844284905299425), (-69.41966374651739, 37.79468186738893), (-69.02283944323338, 37.79468186738893), (-68.72522121577039, 37.869086424254675), (-68.27879387457588, 37.918689462165176), (-67.78276349547087, 37.893887943209926), (-67.26193159741064, 37.918689462165176), (-66.81550425621612, 37.96829250007568), (-66.29467235815588, 38.09230009485193), (-65.94745109278239, 38.19150617067293), (-65.69943590322987, 38.38991832231493), (-65.57542830845362, 38.53872743604643), (-65.27781008099063, 38.61313199291218), (-65.10419944830386, 38.73713958768843), (-64.98019185352763, 38.811544144554176), (-64.73217666397514, 38.93555173933043), (-63.83932198158612, 40.27483376291393), (-63.41769615934688, 40.250032243958685), (-62.97126881815237, 40.00201705440618), (-62.50003995800262, 39.62999427007743), (-62.10321565471863, 39.233169966793426), (-61.68158983247937, 38.93555173933043), (-61.35917008606111, 38.761941106643675), (-61.03675033964288, 38.712338068733175), (-60.78873515009036, 38.73713958768843), (-60.639926036358865, 38.78674262559893), (-60.59032299844838, 39.00995629619618), (-60.639926036358865, 39.08436085306193), (-61.061551858598115, 39.33237604261443), (-61.45837616188213, 39.48118515634593), (-61.904803503076614, 39.50598667530118), (-62.351230844271115, 39.70439882694318), (-62.54964299591313, 39.87800945962993), (-62.67365059068936, 40.02681857336143), (-62.822459704420865, 40.250032243958685), (-62.82245970442088, 40.32443680082443), (-62.92166578024187, 40.49804743351118), (-62.822459704420865, 40.74606262306368), (-62.62404755277888, 41.01887933157143), (-62.326429325315864, 41.24209300216869), (-62.028811097852866, 41.31649755903443), (-61.63198679456888, 41.465306672765934), (-61.33436856710586, 41.465306672765934), (-61.086353377553365, 41.26689452112393), (-60.813536669045625, 41.01887933157143), (-60.44151388471686, 40.57245199037693), (-60.06949110038811, 40.10122313022718), (-59.72226983501463, 39.75400186485368), (-59.15183489904386, 39.62999427007743), (-58.755010595759856, 39.53078819425643), (-58.234178697699626, 39.60519275112218), (-58.23417869769961, 39.60519275112218), (-57.71334679963936, 39.60519275112218), (-57.34132401531062, 39.60519275112218), (-57.018904268892356, 39.729200345898434), (-56.994102749937106, 40.10122313022718), (-57.06850730680287, 40.34923831977968), (-57.49013312904211, 40.52284895246643), (-57.93656047023661, 40.721261104108436), (-58.085369583968124, 40.89487173679518), (-58.283781735610106, 41.21729148321343), (-58.35818629247586, 41.490108191721184), (-58.35818629247587, 41.63891730545268), (-58.333384773520606, 41.86213097604993), (-58.13497262187861, 41.961337051870935), (-57.83735439441562, 41.961337051870935), (-57.46533161008686, 42.010940089781435), (-57.06850730680286, 41.83732945709468), (-56.795690598295124, 41.614115786497436), (-56.448469332921604, 41.39090211590018), (-56.101248067548106, 41.192489964258186), (-55.828431359040366, 40.99407781261618)]
    # lons = [point[0] for point in points]
    # lats = [point[1] for point in points]

    # ax1.plot(lons, lats, color='red', transform=transform['data'], zorder=1000)
    # ax2.plot(lons, lats, color='red', transform=transform['data'], zorder=1000)

    # points = plt.ginput(n=150, timeout=0)  # You can change n to the number of points you want to select

    # # Print the selected points
    # print("Selected points:", points)
    # plt.show()

    # Save the figure. Using fig to savefig allows us to delete any
    # figure handles so that we can reuse the figure.
    # export_fig(save_dir_final, sname, dpi=dpi)
    fig.savefig(sfname, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
    _register(sfname)

    plt.close()

from pyproj import Geod
geod = Geod(ellps='WGS84')

# from matplotlib.patches import Polygon
from shapely.geometry import Polygon

def plot_model_region_scott(ds, region,
                      bathy=None,
                      argo=None,
                      gliders=None,
                      currents=dict(bool=False),
                      transform=dict(
                          map=proj['map'],
                          data=proj['data']
                          ),
                      legend=True,
                      model='rtofs',
                      path_save=os.getcwd(),
                      dpi=150,
                      t0=None):
    """

    :param lon: longitude
    :param lat: latitude
    :param variable: data variable you want to plot
    :param kwargs:
    :return:
    """
    region_name = region["name"]
    extent = region["extent"]
    time = pd.to_datetime(ds.time.values)

    # Create subdirectory for region
    region_file_str = '_'.join(region_name.lower().split(' '))
    path_save_region = path_save / 'regions' / region_file_str

    if not isinstance(gliders, pd.DataFrame):
        gliders = pd.DataFrame()
    
    if not isinstance(argo, pd.DataFrame):
        argo = pd.DataFrame()

    # Iterate through the region dictionary. This dict contains information
    # on what variables and depths to plot. 
    # for key, values in region["variables"].items():
    # Create subdirectory for variable under region directory
    var_str = 'Currents'
    depth = 0

    da = ds.sel(depth=depth, method='nearest')
    # Select variable and depth to plot
    # print(ds[k].name)
    u = da['u']
    v = da['v']

    # Create subdirectory for depth under variable subdirectory
    save_dir_final = path_save_region / f"currents_0m" / time.strftime('%Y/%m')
    os.makedirs(save_dir_final, exist_ok=True)

    # Create a string for the title of the plot
    title_time = time.strftime("%Y-%m-%d %H:%M:%S")
    title = f"{model.upper()} - {var_str} ({depth} m) - {title_time}\n"

    # if not gliders.empty or not argo.empty:
    #         title += f'Assets ({str(t0)} to {str(time)})'

    # Create a file name to save the plot as
    sname = f'{model}-currents_0m-{time.strftime("%Y-%m-%dT%H%M%SZ")}'
    save_file = save_dir_final / f"{sname}.png"

    # Create a map figure and serialize it if one doesn't already exist
    region_name = "_".join(region["name"].split(' ')).lower()
    path_maps = path_save / "mapfigs"
    os.makedirs(path_maps, exist_ok=True)
    sfig = (path_maps / f"{region_name}_fig.pkl")

    # if not sfig.exists():
        # Create an empty projection within set extent
    fig, ax = create(extent, proj=transform['map'])

    # Add bathymetry
    if bathy:
        add_bathymetry(ax,
                        bathy.longitude.values, 
                        bathy.latitude.values, 
                        bathy.elevation.values,
                        levels=(-1000, -100),
                        zorder=1.5)

    lon1 = -86.7878500
    lat1 = 21.4719000
    ax.plot(lon1, lat1, 'o', color='lime', markeredgecolor='black', transform=transform['data'], zorder=2000)
    radius_km = 233  # Radius in kilometers
    angles = [0, 155]  # Angles in degrees (clockwise from north)
    # Calculate the polygon points
    polygon_points = []
    for angle in np.linspace(angles[0], angles[1], num=100):
        lon_dest, lat_dest, _ = geod.fwd(lon1, lat1, angle, radius_km * 1000)
        polygon_points.append((lon_dest, lat_dest))

    # Add the origin point to close the polygon
    polygon_points.append((lon1, lat1))
    polygon = Polygon(polygon_points)

    ax.add_geometries([polygon], crs=ccrs.PlateCarree(), facecolor='red', edgecolor='black', alpha=0.5)
    
    lon2 = -86.8676667
    lat2 = 20.8679333
    angles = [36, 152]  # Angles in degrees (clockwise from north)
    ax.plot(lon2, lat2, 'o', color='lime', markeredgecolor='black', transform=transform['data'], zorder=2000)
    # Calculate the polygon points
    polygon_points = []
    for angle in np.linspace(angles[0], angles[1], num=100):
        lon_dest, lat_dest, _ = geod.fwd(lon2, lat2, angle, radius_km * 1000)
        polygon_points.append((lon_dest, lat_dest))

    # Add the origin point to close the polygon
    polygon_points.append((lon2, lat2))
    polygon = Polygon(polygon_points)
    ax.add_geometries([polygon], crs=ccrs.PlateCarree(), facecolor='blue', edgecolor='black', alpha=0.5)
    

    #     save_fig(fig, path_maps, f"{region_name}_fig.pkl")       
    # else:
    #     fig = load_fig(sfig)
    #     ax = fig.axes[0]
                        
    rargs = {}
    rargs['argo'] = argo
    rargs['gliders'] = gliders
    rargs['transform'] = transform['data']  
    plot_regional_assets(ax, **rargs)

    cargs = {}
    cargs['vmin'] = 0
    cargs['vmax'] = 2.0
    cargs['transform'] = transform['data']
    cargs['cmap'] = cmocean.cm.speed
    cargs['levels'] = np.arange(0, 2.1, .1)
    cargs['extend'] = 'both'

    try:
        cargs.pop('vmin'), cargs.pop('vmax')
    except KeyError:
        pass

    ang, spd = uv2spdir(u, v)
    
    # If the xarray DataArray contains data, let's contour the data.
    h = ax.contourf(da['lon'], da['lat'], spd, **cargs)

    currents = dict(
        bool=True,
        depths = [0, 150],
        limits = [0, 1.5, .1],
        coarsen=dict(rtofs=5, gofs=6),
        kwargs=dict(
            ptype="streamplot",
            color="black",
            density=3
            )
    )
    
    map_add_currents(ax, da, **currents['kwargs'])

    # Create the colorbar
    axins = inset_axes(ax,  # here using axis of the lowest plot
        width="2.5%",  # width = 5% of parent_bbox width
        height="100%",  # height : 340% good for a (4x4) Grid
        loc='lower left',
        bbox_to_anchor=(1.05, 0., 1, 1),
        bbox_transform=ax.transAxes,
        borderpad=0
        )
    cb = plt.colorbar(h, cax=axins)
    cb.ax.tick_params(labelsize=12)
    cb.set_label(f'Speed (cm/s)', fontsize=13)

    ax.set_title(title, fontsize=16, fontweight='bold')

    # if legend:
    #     h, l = ax.get_legend_handles_labels()  # get labels and handles from ax1

    #     if (len(h) > 0) & (len(l) > 0):
    #         # Shrink current axis's height by 10% on the bottom
    #         box = ax.get_position()
    #         ax.set_position([box.x0, box.y0 + box.height * 0.1,
    #                         box.width, box.height * 0.9])

    #         # Put a legend below current axis
    #         ax.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, -0.05),
    #                 fancybox=True, shadow=True, ncol=5)
    #         legstr = f'Glider/Argo Search Window: {str(t0)} to {str(time)}'
    #         plt.figtext(0.5, -0.07, legstr, ha="center", fontsize=10, fontweight='bold')

    fig.savefig(save_file, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
    _register(save_file)
    
    # Add currents
    if currents['bool']:
        quiver_dir = save_dir_final / "currents"
        os.makedirs(quiver_dir, exist_ok=True)
        
        save_file_q = quiver_dir / f"{sname}.png"
        coarsen = currents['coarsen']
        map_add_currents(ax, da, coarsen=coarsen[model], **currents['kwargs'])
        fig.savefig(save_file_q, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
        _register(save_file_q)
    
    plt.close()


def get_active_storms(time, extent, basin, lookback_days=5, lookahead_days=1):
    """
    Detect active hurricanes/tropical storms at a given time within a map extent.
    
    Parameters:
    -----------
    time : datetime
        The time to check for active storms
    extent : list
        Map extent [lon_min, lon_max, lat_min, lat_max]
    basin : tropycal TrackDataset object
        The hurricane basin dataset (e.g., basin from tropycal)
    lookback_days : int
        How many days before 'time' to consider a storm active (default: 5)
    lookahead_days : int
        How many days after 'time' to consider a storm active (default: 1)
    
    Returns:
    --------
    list of str : Storm IDs that are active and intersect with the map extent
    """
    
    # Get the year from the time
    year = time.year
    
    # Define time window for "active" storms
    time_start = time - timedelta(days=lookback_days)
    time_end = time + timedelta(days=lookahead_days)
    
    # Get all storms for this year (and possibly previous/next year if near year boundary)
    years_to_check = [year]
    if time.month == 1 and lookback_days > 30:
        years_to_check.append(year - 1)
    if time.month == 12 and lookahead_days > 30:
        years_to_check.append(year + 1)
    
    active_storms = []
    
    for check_year in years_to_check:
        # Get all storms for this year
        try:
            season = basin.get_season(check_year)
        except:
            continue
            
        for storm_id in season.summary()['id']:
            try:
                storm = basin.get_storm(storm_id)
                
                # Get storm times
                storm_times = storm.dict['time']
                
                # Check if storm was active during our time window
                storm_start = min(storm_times)
                storm_end = max(storm_times)
                
                # Check if storm time range overlaps with our time window
                if storm_end < time_start or storm_start > time_end:
                    continue  # Storm not active during our time window
                
                # Check if storm track intersects with map extent
                storm_lons = storm.dict['lon']
                storm_lats = storm.dict['lat']
                
                # Filter to only points within our time window
                active_points = [(lon, lat) for lon, lat, t in zip(storm_lons, storm_lats, storm_times)
                                if time_start <= t <= time_end]
                
                if not active_points:
                    continue
                
                # Check if any point is within the map extent
                # Add some buffer to extent to catch storms near the boundary
                buffer = 5  # degrees
                extent_buffered = [
                    extent[0] - buffer,
                    extent[1] + buffer,
                    extent[2] - buffer,
                    extent[3] + buffer
                ]
                
                in_extent = any(
                    extent_buffered[0] <= lon <= extent_buffered[1] and
                    extent_buffered[2] <= lat <= extent_buffered[3]
                    for lon, lat in active_points
                )
                
                if in_extent:
                    active_storms.append(storm_id)
                    print(f"Found active storm: {storm.name} ({storm_id}) at {time}")
                    
            except Exception as e:
                print(f"Error processing storm {storm_id}: {e}")
                continue
    
    return active_storms


def plot_active_hurricanes(ax, time, extent, basin, linecolor='red', markersize=None,
                           lookback_days=5, lookahead_days=1, storm_ids=None,
                           boost_categories=None, boost_factor=1.5, only_categories=None):
    """
    Automatically detect and plot all active hurricanes for a given time and map extent.

    Parameters:
    -----------
    ax : matplotlib axes
        The axes to plot on
    time : datetime
        The time to check for active storms
    extent : list
        Map extent [lon_min, lon_max, lat_min, lat_max]
    basin : tropycal TrackDataset object
        The hurricane basin dataset
    linecolor : str or list
        Color(s) for the hurricane track lines
    markersize : int, optional
        Override marker size
    lookback_days : int
        How many days before 'time' to consider a storm active
    lookahead_days : int
        How many days after 'time' to consider a storm active
    storm_ids : iterable, optional
        Restrict plotting to these specific storm IDs if provided
    boost_categories : iterable of str, optional
        Storm categories (e.g. ["C4", "C5"]) to draw larger than `markersize`
    boost_factor : float
        Multiplier applied to `markersize` for categories in `boost_categories`
    only_categories : iterable of str, optional
        If given, restrict the plotted intensity markers to these storm
        categories (e.g. ["C4", "C5"]). Passed through to `plot_hurricane_track`.
    """
    # Import your existing function - adjust the import path as needed
    # from your_module import plot_hurricane_track
    
    # Get active storms
    active_storm_ids = get_active_storms(time, extent, basin, lookback_days, lookahead_days)

    if storm_ids is not None:
        target_ids = {sid.upper() for sid in storm_ids}
        active_storm_ids = [sid for sid in active_storm_ids if sid.upper() in target_ids]
    
    if not active_storm_ids:
        print(f"No active storms found at {time}")
        return
    
    # Plot each active storm
    for idx, storm_id in enumerate(active_storm_ids):
        if isinstance(linecolor, (list, tuple)):
            color = linecolor[idx % len(linecolor)]
        else:
            color = linecolor
        
        try:
            # NOTE: You need to import your plot_hurricane_track function
            # Make sure to pass the basin parameter!
            plot_hurricane_track(
                ax,
                basin=basin,  # Important: pass the basin object
                center_time=time,
                lookback_days=lookback_days,
                storm_id=storm_id,
                linecolor=color,
                markersize=markersize,
                boost_categories=boost_categories,
                boost_factor=boost_factor,
                only_categories=only_categories,
            )
        except Exception as e:
            print(f"Error plotting storm {storm_id}: {e}")


def plot_model_region_single(ds1, region,
                             bathy=None,
                             argo=None,
                             gliders=None,
                             eez=False,
                             cols=6,
                             transform=dict(map=proj['map'],
                                            data=proj['data']
                                            ),
                             path_save=os.getcwd(),
                             figsize=(11, 10),
                             dpi=150,
                             colorbar=True,
                             overwrite=False,
                             legend=True,
                             variables=None,
                             ):
    """Single-model version of plot_model_region_comparison.

    Same look as the standard two-panel comparison (title, bathymetry, argo/
    glider assets, legend strip, horizontal colorbar) but with one map.
    ``variables`` optionally restricts region['variables'] to a subset, e.g.
    {'salinity': [dict(depth=150, limits=[35.6, 37.1, .1])]}.
    """
    time = pd.to_datetime(ds1.time.data)
    extent = region['extent']
    variables = variables or region['variables']

    fig, _ = plt.subplot_mosaic(
        "R\nL",
        figsize=figsize,
        layout="constrained",
        subplot_kw={'projection': transform['map']},
        gridspec_kw={"height_ratios": [5, 1]},
    )
    ax1, ax3 = fig.axes  # map, legend

    ax1.set_extent(extent)
    add_features(ax1)
    if bathy:
        try:
            add_bathymetry(ax1,
                           bathy.longitude.values,
                           bathy.latitude.values,
                           bathy.z.values,
                           levels=(-1000, -100),
                           zorder=1.5)
        except ValueError:
            print("Bathymetry deeper than specified levels.")
    add_ticks(ax1, extent, label_left=True)

    plot_regional_assets(ax1, argo=argo, gliders=gliders, transform=transform['data'])

    ax1.set_title(f"{ds1.model} - {time}", fontsize=16, fontweight="bold")
    txt = fig.suptitle("", fontsize=22, fontweight="bold")

    h, l = ax1.get_legend_handles_labels()
    if (len(h) > 0) & (len(l) > 0):
        legend_ax = ax3.legend(h, l, ncol=cols, loc='center', fontsize=8)
        t0 = []
        if isinstance(argo, pd.DataFrame) and not argo.empty:
            t0.append(argo.index.min()[1])
        if isinstance(gliders, pd.DataFrame) and not gliders.empty:
            t0.append(gliders.index.min()[1])
        t0 = min(t0).strftime('%Y-%m-%d %H:00:00') if t0 else None
        ax3.set_title(f'Glider/Argo Search Window: {t0} to {str(time)}',
                      loc="center", fontsize=9, fontweight="bold", style='italic')
        legend_ax._legend_box.sep = 1
    ax3.set_axis_off()

    if eez:
        map_add_eez(ax1, zorder=10)

    for k, v in variables.items():
        var_str = ' '.join(k.split('_')).title()

        for item in v:
            depth = item['depth']
            print(f"Plotting {k} @ {depth}")

            try:
                rsub = ds1[k].sel(depth=depth, method='nearest')
            except Exception as e:
                print(f"ERROR: Could not select {k} @ {depth}m: {e}")
                continue

            save_dir_final = path_save / f"{k}_{depth}m" / time.strftime('%Y/%m')
            os.makedirs(save_dir_final, exist_ok=True)
            sname = (f'{"-".join(region["folder"].split("_"))}_{time.strftime("%Y-%m-%dT%H%M%SZ")}'
                     f'_{k}-{depth}m_{ds1.model.lower()}')
            save_file = save_dir_final / f"{sname}.png"

            if save_file.is_file() and not overwrite:
                print(f"{save_file} exists. Overwrite: False. Skipping.")
                continue

            txt.set_text(f"{var_str} ({depth} m)\n")

            vargs = {
                'transform': transform['data'],
                'transform_first': True,
                'cmap': cmaps(ds1[k].name),
                'extend': "both",
            }
            if 'limits' in item:
                vargs['vmin'] = item['limits'][0]
                vargs['vmax'] = item['limits'][1]
                vargs['levels'] = np.arange(vargs['vmin'], vargs['vmax'], item['limits'][2])

            if (rsub['lon'].ndim == 1) & (rsub['lat'].ndim == 1):
                rlons, rlats = np.meshgrid(rsub['lon'], rsub['lat'])
            else:
                rlons, rlats = rsub['lon'], rsub['lat']
            h1 = ax1.contourf(rlons, rlats, rsub.squeeze(), **vargs)

            if colorbar:
                cb = fig.colorbar(h1, ax=ax1, orientation="horizontal", shrink=.95, aspect=40)
                cb.ax.tick_params(labelsize=12)
                cb.set_label(f'{k.title()} ({rsub.units})', fontsize=12, fontweight="bold")

            fig.savefig(save_file, dpi=dpi, bbox_inches='tight', pad_inches=0.1)
            _register(save_file)

            try:
                h1.remove()
            except Exception:
                pass
            if colorbar:
                try:
                    cb.remove()
                except Exception:
                    pass

    plt.close(fig)
