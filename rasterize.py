import os
import re
import glob
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import geopandas as gpd
import rasterio
from exactextract import exact_extract
from shapely.ops import unary_union
import pandas as pd

# =====================================================================
# CONFIG - only edit this block when switching neighbourhood
# =====================================================================
NEIGHBOURHOOD = "archipelbuurt"            # folder / file prefix
NEIGHBOURHOOD_NAME = "Archipelbuurt"       # name as in the boundary file

NEIGHBOURHOODS = {
    "archipelbuurt": "Archipelbuurt",
    "belgisch": "Belgisch Park",
    "benoordenhout": "Benoordenhout",
    "bezuidenhout": "Bezuidenhout",
    "binckhorst": "Binckhorst",
    "bohemen": "Bohemen en Meer en Bos",
    "bomenbuurt": "Bomen- en Bloemenbuurt",
    "bouwlust": "Bouwlust",
    "centrum": "Centrum",
    "duindorp": "Duindorp",
    "duinoord": "Duinoord",
    "forepark": "Forepark",
    "geuzenkwartier": "Geuzen- en Statenkwartier",
    "groentemarkt": "Groente- en Fruitmarkt",
    "haagsebos": "Haagse Bos",
    "hoornwijk": "Hoornwijk",
    "kijkduin": "Kijkduin en Ockenburgh",
    "kraayenstein": "Kraayenstein en Vroondaal",
    "laakkwartier": "Laakkwartier en Spoorwijk",
    "leidschenveen": "Leidschenveen",
    "leyenburg": "Leyenburg",
    "loosduinen": "Loosduinen",
    "mariahoeve": "Mariahoeve en Marlot",
    "moerwijk": "Moerwijk",
    "morgenstond": "Morgenstond",
    "oostduinen": "Oostduinen",
    "regentessekwartier": "Regentessekwartier",
    "rustenburg": "Rustenburg en Oostbroek",
    "scheveningen": "Scheveningen",
    "schildersbuurt": "Schildersbuurt",
    "stationsbuurt": "Stationsbuurt",
    "transvaalkwartier": "Transvaalkwartier",
    "valkenboskwartier": "Valkenboskwartier",
    "stolkpark": "Van Stolkpark en Scheveningse Bosjes",
    "vogelwijk": "Vogelwijk",
    "vruchtenbuurt": "Vruchtenbuurt",
    "waldeck": "Waldeck",
    "wateringse": "Wateringse Veld",
    "westbroekpark": "Westbroekpark en Duttendel",
    "willemspark": "Willemspark",
    "ypenburg": "Ypenburg",
    "zeeheldenkwartier": "Zeeheldenkwartier",
    "zorgvliet": "Zorgvliet",
    "zuiderpark": "Zuiderpark",
    }
SKIP_EXISTING = True  # if True, skip rasterization if the output file already exists

BASE = r"C:\Floor\Documenten\ENV-year-2\Thesis\Data"
NBH_DIR = os.path.join(BASE, NEIGHBOURHOOD)

# Neighbourhood-specific inputs
CITY_GRID_PATH = os.path.join(BASE, "den_haag_grid_land_only.gpkg")
TREES_PATH  = os.path.join(NBH_DIR, f"{NEIGHBOURHOOD}_alle_boom_features.gpkg")
# TREES_LAI_PATH = os.path.join(NBH_DIR, f"{NEIGHBOURHOOD}_alle_boom_features.gpkg")
OUTPUT_PATH = os.path.join(NBH_DIR, f"master_grid_{NEIGHBOURHOOD}.gpkg")

# BUILDINGS_PATH = os.path.join(BASE, "2023_3d_hoogtestatistieken_gebouwen.gpkg")   # building footprints (BGT/BAG panden), polygons
# BUILDINGS_LAYER = None                                         # layer name if the gpkg has several

# Building height (optional): a gpkg with building footprints AND heights, e.g. the 3D BAG gpkg
# (3dbag.nl/en/download) or PDOK "3D Basisvoorziening - 2D gebouwen met hoogte-attributen".
# The plain BAG has no height. None = skip building_height_* completely.
# BUILDING_HEIGHT_PATH = os.path.join(BASE, "2023_3d_hoogtestatistieken_gebouwen.gpkg")          # e.g. os.path.join(BASE, "3dbag_den_haag.gpkg")
# BUILDING_HEIGHT_LAYER = None
# BUILDING_HEIGHT_COL = None           # ready-made height above ground in m, if the file has one; else the two below are used
# BUILDING_ROOF_COL = "rf_h_roof_70p"   # 3D BAG roof elevation in m NAP (70th percentile; use b3_h_dak_max for the highest point)
# BUILDING_GROUND_COL = "rf_h_ground"  # 3D BAG ground elevation in m NAP; height = roof - ground
# BUILDING_QUALITY_COL = "rf_success"          # e.g. "b3_kwaliteitsindicator": keep only buildings where it is True
# BUILDING_EXCLUDE_COL = "rf_is_glass_roof"
# BUILDING_MIN_HEIGHT, BUILDING_MAX_HEIGHT = 2.0, 200.0   # heights outside this range are treated as errors

# City-wide inputs
BOUNDARIES_PATH = os.path.join(BASE, "wijken_denhaag.gpkg")   # <- adjust
BOUNDARIES_NAME_COL = "name"                               # <- adjust
COAST_PATH = os.path.join(BASE, "den_haag_coastline.gpkg")
ECOSTRESS_DIR = os.path.join(BASE, "ECOSTRESS_whole", "ECOSTRESS_sharp", "sharp")
KNMI_PATH = os.path.join(BASE, "weer_data_knmi.txt")
KNMI_STATION = 260  # De Bilt
NL_TZ = ZoneInfo("Europe/Amsterdam")

# City-wide grids that already hold percentages per cell.
# {file: {column in that file: column name in the output}}
CITY_GRIDS = {
    os.path.join(BASE, "den_haag_grid_schaduw_percentages.gpkg"): {
        "percentage_groene_schaduw":  "percentage_green_shadow",   # <- check names in QGIS
        "percentage_grijze_schaduw":  "percentage_grey_shadow",
        "percentage_combined_schaduw": "percentage_combined_shadow",
    },
    os.path.join(BASE, "den_haag_grid_verharding_onverharding_water.gpkg"): {  # <- adjust filename
        "percentage_verharding": "percentage_paved",           # <- adjust column names
        "percentage_onverhard":  "percentage_unpaved",
        "percentage_water":      "percentage_water",
    },
    os.path.join(BASE, "den_haag_grid_sky_view_factor_water.gpkg"): {
        "svf_mean": "sky_view_factor",
    },
    os.path.join(BASE, "den_haag_grid_albedo.gpkg"): {
        "_mean": "albedo",
    },
}

METRIC_CRS = "EPSG:28992"  # RD New (meters)

# Distance-to-water: a cell counts as "water" when its water percentage is
# larger than WATER_MIN_PCT (0 = any water at all). Taken from the city-wide grid.
WATER_GRID_PATH = os.path.join(BASE, "den_haag_grid_verharding_onverharding_water.gpkg")
WATER_COLUMN = "percentage_water"
WATER_MIN_PCT = 0.0
_WATER_CELLS_CACHE = {}   # water cells are loaded once and reused for every neighbourhood

GREEN_PATH = os.path.join(BASE, "SGH.gpkg")

# =====================================================================
# HELPERS
# =====================================================================
def set_neighbourhood(prefix, name):
    """Re-point all neighbourhood-specific paths. The functions read these
    globals at call time, so this is all that is needed to switch."""
    global NEIGHBOURHOOD, NEIGHBOURHOOD_NAME, NBH_DIR
    global TREES_PATH, TREES_LAI_PATH, OUTPUT_PATH
    NEIGHBOURHOOD, NEIGHBOURHOOD_NAME = prefix, name
    NBH_DIR = os.path.join(BASE, prefix)
    TREES_PATH = os.path.join(NBH_DIR, f"{prefix}_alle_boom_features.gpkg")
    TREES_LAI_PATH = TREES_PATH
    OUTPUT_PATH = os.path.join(NBH_DIR, f"master_grid_{prefix}.gpkg")

def to_raster_crs(gdf, raster_path):
    """Return a copy of gdf in the raster's CRS (original is left untouched)."""
    with rasterio.open(raster_path) as src:
        raster_crs = src.crs
    return gdf if gdf.crs == raster_crs else gdf.to_crs(raster_crs)


def load_grid_for_neighbourhood():
    """Take whole cells from the uncut city-wide grid whose centroid lies in
    the neighbourhood. Each cell is assigned to exactly one neighbourhood."""
    grid = gpd.read_file(CITY_GRID_PATH)
    if grid.crs is None:
        raise ValueError("Grid has no CRS defined.")
    grid = grid.to_crs(METRIC_CRS)
    grid["grid_id"] = grid.index   # same id for a cell in every run

    bounds = gpd.read_file(BOUNDARIES_PATH).to_crs(METRIC_CRS)
    nbh = bounds[bounds[BOUNDARIES_NAME_COL] == NEIGHBOURHOOD_NAME]
    if nbh.empty:
        raise ValueError(
            f"'{NEIGHBOURHOOD_NAME}' not found in '{BOUNDARIES_NAME_COL}'. "
            f"Examples: {bounds[BOUNDARIES_NAME_COL].unique()[:10]}"
        )
    nbh_geom = unary_union(nbh.geometry)

    # cheap bounding-box prefilter, then the exact centroid test
    minx, miny, maxx, maxy = nbh_geom.bounds
    grid = grid.cx[minx:maxx, miny:maxy]
    grid = grid[grid.geometry.centroid.within(nbh_geom)].copy().reset_index(drop=True)

    # sanity check: whole cells should all have (almost) the same area
    print(f"{len(grid)} cells for {NEIGHBOURHOOD_NAME}; "
          f"cell areas (m2): {grid.geometry.area.round(0).unique()[:5]}")
    return grid


def add_distance_to_sea(grid):
    coast = gpd.read_file(COAST_PATH)
    if coast.empty:
        raise ValueError("Coastline GeoPackage is empty.")
    coast = coast.to_crs(grid.crs)
    coastline_geom = unary_union(coast.geometry)

    dist = grid.geometry.centroid.distance(coastline_geom)
    grid["dist_to_sea_m"] = np.round(dist, 2)
    grid["dist_to_sea_km"] = np.round(grid["dist_to_sea_m"] / 1000.0, 3)
    return grid

def load_water_cells():
    """City-wide cells whose water percentage is > WATER_MIN_PCT (cached).
    Uses the whole city, not just the neighbourhood, so water in the next
    neighbourhood (or just across a border) is found too."""
    if "cells" not in _WATER_CELLS_CACHE:
        city = gpd.read_file(WATER_GRID_PATH)
        if WATER_COLUMN not in city.columns:
            raise KeyError(f"'{WATER_COLUMN}' not in {os.path.basename(WATER_GRID_PATH)}. "
                           f"Available: {list(city.columns)}")
        city = city.to_crs(METRIC_CRS)
        water = city.loc[city[WATER_COLUMN] > WATER_MIN_PCT, ["geometry"]].reset_index(drop=True)
        if water.empty:
            raise ValueError(f"No cells with {WATER_COLUMN} > {WATER_MIN_PCT}.")
        print(f"  {len(water)} water cells ({WATER_COLUMN} > {WATER_MIN_PCT}) of {len(city)} city cells")
        _WATER_CELLS_CACHE["cells"] = water
    return _WATER_CELLS_CACHE["cells"]


def add_distance_to_water(grid):
    """Distance (m) from each cell centroid to the nearest water cell.
    A cell that itself contains water gets 0."""
    water = load_water_cells().to_crs(grid.crs)

    pts = gpd.GeoDataFrame(
        {"grid_id": grid["grid_id"].values},
        geometry=grid.geometry.centroid.values,
        crs=grid.crs,
    )
    joined = gpd.sjoin_nearest(pts, water, how="left", distance_col="_d")
    dist = joined.groupby("grid_id")["_d"].min()   # ties can duplicate rows

    grid["dist_to_water_m"] = grid["grid_id"].map(dist).round(2)
    grid["dist_to_water_km"] = (grid["dist_to_water_m"] / 1000.0).round(3)
    return grid

def distance_to_green(grid, green_path=GREEN_PATH, layer=None):
    """Distance (m) from each cell centroid to the nearest polygon in the green gpkg.
    A cell whose centroid lies inside a polygon gets 0."""
    if grid.crs is None or grid.crs.is_geographic:
        raise ValueError("Grid must be in a CRS with meters (e.g. EPSG:28992).")

    green = gpd.read_file(green_path, layer=layer).to_crs(grid.crs)
    green = green[green.geometry.notna() & ~green.geometry.is_empty][["geometry"]]

    pts = gpd.GeoDataFrame(geometry=grid.geometry.centroid, crs=grid.crs)
    joined = gpd.sjoin_nearest(pts, green, how="left", distance_col="_d")
    dist = joined["_d"].groupby(level=0).min().reindex(grid.index)

    grid["dist_to_green_m"] = dist.round(2)
    grid["dist_to_green_km"] = (dist / 1000.0).round(3)
    return grid

def add_citywide_grid_attributes(grid, path, column_map):
    """Copy attributes from a city-wide grid to our cells, using the
    city-wide cell that contains each cell's centroid."""
    city = gpd.read_file(path)
    missing_cols = [c for c in column_map if c not in city.columns]
    if missing_cols:
        raise KeyError(f"Columns {missing_cols} not in {os.path.basename(path)}. "
                       f"Available: {list(city.columns)}")
    city = city[list(column_map) + ["geometry"]].to_crs(grid.crs)

    pts = gpd.GeoDataFrame(
        {"grid_id": grid["grid_id"].values},
        geometry=grid.geometry.centroid.values,
        crs=grid.crs,
    )
    joined = gpd.sjoin(pts, city, how="left", predicate="within")
    # a centroid exactly on a shared edge can match two cells: keep the first
    joined = joined.drop_duplicates("grid_id").set_index("grid_id")

    for old, new in column_map.items():
        grid[new] = grid["grid_id"].map(joined[old]).round(2)

    n_missing = grid[list(column_map.values())[0]].isna().sum()
    if n_missing:
        print(f"  Warning: {n_missing} cells found no match in {os.path.basename(path)}")
    return grid

# def add_building_coverage(grid, buildings_path=BUILDINGS_PATH, layer=BUILDINGS_LAYER):
#     """building_coverage: % of each cell covered by building footprints.
#     paved_other: percentage_paved minus building_coverage, i.e. paved ground without roofs
#     (needs percentage_paved, so call this after the city-wide grid attributes).
#     Together with percentage_unpaved these add up to ~100%: use building_coverage + paved_other
#     in a model, NOT together with percentage_paved (it is their sum)."""
#     # only read the buildings that overlap this neighbourhood (reprojected automatically)
#     bld = gpd.read_file(buildings_path, layer=layer, bbox=grid.geometry)
#     bld = bld.to_crs(grid.crs)
#     bld = bld[bld.geometry.notna() & ~bld.geometry.is_empty & bld.geom_type.isin(["Polygon", "MultiPolygon"])]
#     bld["geometry"] = bld.geometry.make_valid()

#     cell_area = grid.geometry.area
#     if bld.empty:
#         print("  WARNING: no buildings found in this neighbourhood -> building_coverage = 0")
#         grid["building_coverage"] = 0.0
#     else:
#         # merge touching/overlapping footprints, so no area is counted twice
#         merged = gpd.GeoDataFrame(
#             geometry=gpd.GeoSeries([unary_union(list(bld.geometry))], crs=grid.crs).explode(index_parts=False),
#             crs=grid.crs)
#         inter = gpd.overlay(merged, grid[["grid_id", "geometry"]], how="intersection", keep_geom_type=True)
#         built = inter.geometry.area.groupby(inter["grid_id"]).sum()
#         grid["building_coverage"] = (grid["grid_id"].map(built).fillna(0.0) / cell_area * 100).clip(0, 100).round(2)
#         print(f"  building_coverage: mean {grid['building_coverage'].mean():.1f}%, "
#               f"{(grid['building_coverage'] > 0).mean():.0%} of the cells have buildings")

#     if "percentage_paved" in grid.columns:
#         other = grid["percentage_paved"] - grid["building_coverage"]
#         n_neg = int((other < -1).sum())          # buildings cover clearly more than the paved share
#         if n_neg:
#             print(f"  note: paved_other < 0 in {n_neg} cells ({n_neg / len(grid):.1%}); clipped to 0. "
#                   f"Buildings and the paving data may come from different sources.")
#         grid["paved_other"] = other.clip(lower=0).round(2)
#     return grid


# def add_building_height(grid, path=BUILDING_HEIGHT_PATH, layer=BUILDING_HEIGHT_LAYER):
#     """building_height_mean: mean building height (m above ground) over the BUILT area of the cell,
#     weighted by footprint area; NaN where the cell has no buildings.
#     building_height_cell: the same height averaged over the WHOLE cell (0 without buildings), i.e. the
#     building volume per m2 of ground. Has no missing values, but correlates strongly with building_coverage."""
#     if path is None:
#         return grid
#     bld = gpd.read_file(path, layer=layer, bbox=grid.geometry).to_crs(grid.crs)

#     need = [BUILDING_HEIGHT_COL] if BUILDING_HEIGHT_COL else [BUILDING_ROOF_COL, BUILDING_GROUND_COL]
#     need += [c for c in (BUILDING_QUALITY_COL, BUILDING_EXCLUDE_COL) if c]
#     missing = [c for c in need if c not in bld.columns]
#     if missing:
#         raise KeyError(f"{missing} not in {os.path.basename(path)}. Available: {list(bld.columns)}. "
#                        f"Set BUILDING_HEIGHT_COL, or BUILDING_ROOF_COL and BUILDING_GROUND_COL.")

#     height = (pd.to_numeric(bld[BUILDING_HEIGHT_COL], errors="coerce") if BUILDING_HEIGHT_COL
#               else pd.to_numeric(bld[BUILDING_ROOF_COL], errors="coerce")
#                    - pd.to_numeric(bld[BUILDING_GROUND_COL], errors="coerce"))
#     ok = (bld.geometry.notna() & ~bld.geometry.is_empty
#           & bld.geom_type.isin(["Polygon", "MultiPolygon"])
#           & height.between(BUILDING_MIN_HEIGHT, BUILDING_MAX_HEIGHT))
#     if BUILDING_QUALITY_COL:
#         ok &= bld[BUILDING_QUALITY_COL].fillna(False).astype(bool)
#     if BUILDING_EXCLUDE_COL:
#         ok &= ~bld[BUILDING_EXCLUDE_COL].fillna(False).astype(bool)
#     print(f"  building heights: {int(ok.sum())} of {len(bld)} buildings usable "
#           f"(median {height[ok].median():.1f} m, max {height[ok].max():.0f} m)")

#     blds = gpd.GeoDataFrame({"h": height[ok].to_numpy()},
#                             geometry=bld.geometry[ok].make_valid().to_numpy(), crs=grid.crs)
#     inter = gpd.overlay(blds, grid[["grid_id", "geometry"]], how="intersection", keep_geom_type=True)
#     inter["area"] = inter.geometry.area
#     inter["area_h"] = inter["area"] * inter["h"]
#     g = inter.groupby("grid_id")[["area", "area_h"]].sum()

#     cell_area = grid.geometry.area
#     grid["building_height_mean"] = grid["grid_id"].map(g["area_h"] / g["area"]).round(2)
#     grid["building_height_cell"] = (grid["grid_id"].map(g["area_h"]).fillna(0.0) / cell_area).round(2)
#     return grid

def add_tree_features(grid):
    trees = gpd.read_file(TREES_PATH).to_crs(grid.crs)
    trees = trees[trees.intersects(grid.unary_union)].copy()  # speed-up
    trees["orig_area"] = trees.geometry.area

    inter = gpd.overlay(trees, grid[["grid_id", "geometry"]], how="intersection")
    ratio = inter.geometry.area / inter["orig_area"]

    inter["crown_volume"] = inter["crown_volume"] * ratio
    inter["crown_projection_area"] = inter["crown_area"] * ratio
    inter["biomass"] = inter["biomass"] * ratio

    cols = ["crown_volume", "crown_projection_area", "biomass"]
    sums = inter.groupby("grid_id")[cols].sum().round(2).reset_index()

    grid = grid.merge(sums, on="grid_id", how="left")
    grid[cols] = grid[cols].fillna(0)
    return grid

# def add_cell_pai_ret(grid, lai_path=None):
#   """Bereken per 20x20 m gridcel het gemiddelde van pai_ret over de hele cel (inclusief open ruimte)."""
#   lai_path = lai_path or TREES_LAI_PATH
#   grid = grid.copy()
#   grid["_cell_area"] = grid.geometry.area

#   trees_lai = gpd.read_file(lai_path).to_crs(grid.crs)
#   if "pai_ret" not in trees_lai.columns:
#     raise KeyError(f"'pai_ret' niet gevonden in {lai_path}.")

#   grid_union = grid.geometry.unary_union
#   trees_lai = trees_lai[
#       trees_lai["pai_ret"].notna() & trees_lai.intersects(grid_union)
#   ].copy()

#   if trees_lai.empty:
#     grid["pai"] = 0.0
#     return grid.drop(columns=["_cell_area"])

#   inter = gpd.overlay(
#       trees_lai[["pai_ret", "geometry"]],
#       grid[["grid_id", "_cell_area", "geometry"]],
#       how="intersection",
#   )
#   inter["inter_area"] = inter.geometry.area
#   inter = inter[inter["inter_area"] > 0].copy()

#   if inter.empty:
#     grid["pai"] = 0.0
#     return grid.drop(columns=["_cell_area"])

#   inter["weighted_pai"] = inter["pai_ret"] * inter["inter_area"]
#   weighted_sum = inter.groupby("grid_id")["weighted_pai"].sum()

#   grid["pai"] = (
#       (grid["grid_id"].map(weighted_sum).fillna(0.0) / grid["_cell_area"])
#       .round(2)
#   )
#   return grid.drop(columns=["_cell_area"])

def load_knmi_heatwave_lookup(knmi_path=KNMI_PATH, station=KNMI_STATION):
  """Geeft een dict terug: {'YYYY-MM-DD': 'heatwave' | 'no_heatwave'} voor De Bilt (260)."""
  header_cols = None
  with open(knmi_path, "r", encoding="utf-8", errors="replace") as f:
    for line in f:
      stripped = line.lstrip("#").strip()
      if stripped.startswith("STN") and "YYYYMMDD" in stripped:
        header_cols = [c.strip() for c in stripped.split(",")]
        break

  if header_cols:
    knmi = pd.read_csv(
        knmi_path,
        comment="#",
        header=None,
        names=header_cols,
        skipinitialspace=True,
    )
  else:
    knmi = pd.read_csv(knmi_path, comment="#", skipinitialspace=True)

  knmi.columns = [c.strip() for c in knmi.columns]
  knmi["STN"] = pd.to_numeric(knmi["STN"], errors="coerce")
  knmi = knmi[knmi["STN"] == station].copy()

  if knmi.empty:
    raise ValueError(
        f"Station {station} (De Bilt) niet gevonden in {knmi_path}."
    )

  knmi["date"] = pd.to_datetime(
      knmi["YYYYMMDD"].astype(str).str.strip(), format="%Y%m%d"
  )
  knmi["tx_c"] = pd.to_numeric(knmi["TX"], errors="coerce") / 10.0
  knmi = knmi.sort_values("date").reset_index(drop=True)

  knmi["is_summer"] = knmi["tx_c"] >= 25.0
  knmi["is_heatwave"] = 0

  run_id = 0
  run_ids = []
  for is_sum in knmi["is_summer"].fillna(False):
    if is_sum:
      run_ids.append(run_id)
    else:
      run_ids.append(-1)
      run_id += 1

  knmi["spell_id"] = run_ids

  for _, grp in knmi[knmi["spell_id"] >= 0].groupby("spell_id"):
    is_consecutive = grp["date"].diff().dropna().eq(pd.Timedelta(days=1)).all()
    if is_consecutive and len(grp) >= 5 and (grp["tx_c"] >= 30.0).sum() >= 3:
      knmi.loc[grp.index, "is_heatwave"] = 1

  return {
      row["date"].strftime("%Y-%m-%d"): (
          "heatwave" if int(row["is_heatwave"]) == 1 else "no_heatwave"
      )
      for _, row in knmi.iterrows()
  }
    
def determine_time_of_day(column_name):
  """Determine the time of day based on the hour in the given LST column."""
  if not column_name.startswith("LST_") or " " not in column_name:
    return None

  time_str = column_name.split(" ", 1)[1]
  hour = int(time_str.split(":")[0])

  if 0 <= hour < 6:
    return "night"
  elif 6 <= hour < 12:
    return "morning"
  elif 12 <= hour < 18:
    return "afternoon"
  else:
    return "evening"

def add_ecostress(grid):
  tif_files = sorted(glob.glob(os.path.join(ECOSTRESS_DIR, "*.tif")))
  if not tif_files:
    raise FileNotFoundError(f"No .tif files in {ECOSTRESS_DIR}")

  heatwave_lookup = load_knmi_heatwave_lookup()

  pts = to_raster_crs(grid, tif_files[0]).geometry.centroid
  coords = list(zip(pts.x, pts.y))

  new_cols = {}
  meta_rows = []

  for i, tif_path in enumerate(tif_files, 1):
    m = re.search(r"\d{8}T\d{6}", os.path.basename(tif_path))
    if m:
      # 1. Lees timestamp uit bestandsnaam als UTC en zet om naar lokale tijd
      dt_utc = datetime.strptime(m.group(0), "%Y%m%dT%H%M%S").replace(
          tzinfo=timezone.utc
      )
      dt_nl = dt_utc.astimezone(NL_TZ)

      col = f"LST_{dt_nl:%Y-%m-%d %H:%M:%S}"
      date_str = dt_nl.strftime("%Y-%m-%d")
      hw_label = heatwave_lookup.get(date_str, "unknown")
    else:
      dt_utc = None
      dt_nl = None
      col = f"LST_{i}"
      date_str = None
      hw_label = "unknown"

    tod_label = determine_time_of_day(col)
    print(f"[{i}/{len(tif_files)}] {col} | {tod_label} | {hw_label}")

    with rasterio.open(tif_path) as src:
      vals = np.array([v[0] for v in src.sample(coords)], dtype="float64")
      if src.nodata is not None:
        vals[vals == src.nodata] = np.nan

    new_cols[col] = np.round(vals - 273.15, 2)
    meta_rows.append({
        "column": col,
        "filename": os.path.basename(tif_path),
        "datetime_utc": dt_utc.isoformat() if dt_utc else None,
        "datetime_nl": dt_nl.isoformat() if dt_nl else None,
        "date_nl": date_str,
        "time_of_day": tod_label,
        "heatwave": hw_label,
    })

  grid = grid.join(pd.DataFrame(new_cols, index=grid.index))
  meta_df = pd.DataFrame(meta_rows)

  meta_path = os.path.splitext(OUTPUT_PATH)[0] + "_ecostress_labels.csv"
  meta_df.to_csv(meta_path, index=False)

  tod_groups = {"night": [], "morning": [], "afternoon": [], "evening": []}
  for row in meta_rows:
    if row["time_of_day"] in tod_groups:
      tod_groups[row["time_of_day"]].append(row["column"])

  for tod, cols in tod_groups.items():
    grid[f"LST_Mean_{tod}"] = (
        grid[cols].mean(axis=1).round(2) if cols else np.nan
    )

  hw_groups = {"heatwave": [], "no_heatwave": []}
  for row in meta_rows:
    if row["heatwave"] in hw_groups:
      hw_groups[row["heatwave"]].append(row["column"])

  for hw, cols in hw_groups.items():
    grid[f"LST_Mean_{hw}"] = (
        grid[cols].mean(axis=1).round(2) if cols else np.nan
    )

  return grid

# =====================================================================
# MAIN
# =====================================================================
def run_neighbourhood(prefix, name):
    set_neighbourhood(prefix, name)

    grid = load_grid_for_neighbourhood()
    grid = add_distance_to_sea(grid)
    grid = add_distance_to_water(grid)
    grid = distance_to_green(grid)
    for path, column_map in CITY_GRIDS.items():
        grid = add_citywide_grid_attributes(grid, path, column_map)
    # grid = add_building_coverage(grid)
    # grid = add_building_height(grid)
    grid = add_tree_features(grid)
    # grid = add_cell_pai_ret(grid)
    grid = add_ecostress(grid)

    grid.to_file(OUTPUT_PATH, driver="GPKG")
    print(f"Saved {len(grid)} cells to {OUTPUT_PATH}")

if __name__ == "__main__":
    import traceback
    failed = []
    for i, (prefix, name) in enumerate(NEIGHBOURHOODS.items(), 1):
        print(f"\n===== [{i}/{len(NEIGHBOURHOODS)}] {name} =====")
        out = os.path.join(BASE, prefix, f"master_grid_{prefix}.gpkg")
        if SKIP_EXISTING and os.path.exists(out):
            print("  output exists, skipping")
            continue
        try:
            run_neighbourhood(prefix, name)
        except Exception:
            traceback.print_exc()          # one failure doesn't stop the rest
            failed.append(name)

    parts = [gpd.read_file(os.path.join(BASE, p, f"master_grid_{p}.gpkg")) for p in NEIGHBOURHOODS]
    master = pd.concat(parts, ignore_index=True)
    master.to_file(os.path.join(BASE, "master_grid_denhaag_whole.gpkg"), driver="GPKG")

    print("\nDone." + (f" Failed: {failed}" if failed else " All succeeded."))