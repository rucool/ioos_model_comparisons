"""
regions.py — per-region plot configuration (extent, folder, colorbar limits,
currents, figure size, ...).

The defaults now live in YAML, one file per region:
ioos_model_comparisons/config/regions/<key>.yml. To add or change a region,
edit/add that file — no code change. (The legacy 1,300-line function that
used to live here was converted by scripts/tools/export_regions_yaml.py, and
tests/test_region_parity.py holds this function to its exact output.)

At runtime most scripts layer MongoDB overrides on top via
db.apply_colorbar_overrides() — the /regions web editor and the colorbar
tuners write those.
"""

import logging
from collections import OrderedDict

logger = logging.getLogger(__name__)

# Keys whose values regions.py historically returned as tuples.
_TUPLE_KEYS = {"figsize"}


def _restore_tuples(obj):
    if isinstance(obj, dict):
        return {k: (tuple(v) if k in _TUPLE_KEYS and isinstance(v, list) else _restore_tuples(v))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [_restore_tuples(v) for v in obj]
    return obj


def region_config(regions=None, model=None):
    """
    Return the configuration dict for a region.

    :param regions: a region key ('gom') or a list of keys (['gom']). With
        several keys, the one defined last (file `order`) wins, as before.
    :param model: unused; kept for call-site compatibility.
    :return: OrderedDict with name, folder, extent, figure, sea_surface_height,
        eez, variables and, when configured, currents / salinity_max /
        ocean_heat_content.
    """
    from ioos_model_comparisons.registry import load_registry

    reg = load_registry()
    keys = reg.region_keys()
    regions = regions or ["gom"]

    if isinstance(regions, str):
        if regions in keys:
            regions = [regions]
        else:
            # Legacy behaviour: `key in "string"` substring matching. Kept so an
            # odd caller doesn't break, but flagged — pass an exact key.
            hits = [k for k in keys if k in regions]
            if hits:
                logger.warning("region_config(%r): not a region key; matched %r by "
                               "substring (legacy behaviour) — pass an exact key", regions, hits[-1])
            regions = hits

    hits = [k for k in keys if k in regions]
    if not hits:
        raise ValueError(
            f"Unknown region {regions!r}: no matching region is defined in "
            f"ioos_model_comparisons/config/regions/ (check spelling; keys use "
            f"underscores, e.g. 'mexico_pacific')."
        )
    return OrderedDict(_restore_tuples(reg.region_defaults(hits[-1])))


def currents_depth_average(currents):
    """(min_depth, max_depth) of the region's depth-averaged currents map, or
    None. Configured as currents.depth_average.range in the region YAML."""
    if not currents or not currents.get("bool"):
        return None
    dav = currents.get("depth_average")
    if not dav or not dav.get("range"):
        return None
    lo, hi = dav["range"]
    return int(lo), int(hi)


def currents_plot_depths(currents):
    """Depth tokens of every currents map a region gets: its configured depths
    (ints) plus, when depth_average is set, a "<min>-<max>" string. Each token
    names its files: currents_{token}m/..._currents-{token}m_<m1>-vs-<m2>.png."""
    if not currents or not currents.get("bool"):
        return []
    tokens = list(currents.get("depths") or [])
    rng = currents_depth_average(currents)
    if rng:
        tokens.append(f"{rng[0]}-{rng[1]}")
    return tokens
