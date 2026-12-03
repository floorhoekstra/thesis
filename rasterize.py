import os
import re
import glob
from datetime import datetime

import numpy as np
import geopandas as gpd
import rasterio
from exactextract import exact_extract
from shapely.ops import unary_union

# =====================================================================
# CONFIG - only edit this block when switching neighbourhood
# =====================================================================
NEIGHBOURHOOD = "valkenboskwartier"            # folder / file prefix
NEIGHBOURHOOD_NAME = "Valkenboskwartier"       # name as in the boundary file

BASE = r"C:\Floor\Documenten\ENV-year-2\Thesis\Data"
NBH_DIR = os.path.join(BASE, NEIGHBOURHOOD)

# Neighbourhood-specific inputs
CITY_GRID_PATH = os.path.join(BASE, "den_haag_grid_land_only.gpkg")
TREES_PATH  = os.path.join(NBH_DIR, f"{NEIGHBOURHOOD}_met_lai.gpkg")
TREES_LAI_PATH = os.path.join(NBH_DIR, f"{NEIGHBOURHOOD}_met_lai.gpkg")
OUTPUT_PATH = os.path.join(NBH_DIR, f"master_grid_{NEIGHBOURHOOD}.gpkg")

# City-wide inputs
BOUNDARIES_PATH = os.path.join(BASE, "wijken_denhaag.gpkg")   # <- adjust
BOUNDARIES_NAME_COL = "name"                               # <- adjust
COAST_PATH = os.path.join(BASE, "den_haag_coastline.gpkg")
ECOSTRESS_DIR = os.path.join(BASE, "ECOSTRESS_whole", "ECOSTRESS_sharp", "sharp")

# City-wide grids that already hold percentages per cell.
# {file: {column in that file: column name in the output}}
CITY_GRIDS = {
    os.path.join(BASE, "den_haag_grid_schaduw_percentages.gpkg"): {
        "percentage_groene_schaduw":  "percentage_green_shadow",   # <- check names in QGIS
        "percentage_grijze_schaduw":  "percentage_grey_shadow",
        "percentage_combined_schaduw": "percentage_combined_shadow",
    },
    os.path.join(BASE, "den_haag_grid_verharding_onverharding_water.gpkg"): {  # <- adjust filename
        "percentage_verharding": "percentage_verharding",           # <- adjust column names
        "percentage_onverhard":  "percentage_onverhard",
        "percentage_water":      "percentage_water",
    },
    os.path.join(BASE, "hague_grid_svf_buildings.gpkg"): {
        "svf_dtm_bag_mean": "sky_view_factor",
    },
}

METRIC_CRS = "EPSG:28992"  # RD New (meters)


# =====================================================================
# HELPERS
# =====================================================================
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


def add_tree_features(grid):
    trees = gpd.read_file(TREES_PATH).to_crs(grid.crs)
    trees = trees[trees.intersects(grid.unary_union)].copy()  # speed-up
    trees["orig_area"] = trees.geometry.area

    inter = gpd.overlay(trees, grid[["grid_id", "geometry"]], how="intersection")
    ratio = inter.geometry.area / inter["orig_area"]

    inter["tree_volume"] = inter["measured_cv_m3"] * ratio
    inter["crown_projection_area"] = inter["measured_ca_m2"] * ratio
    inter["biomass"] = inter["model_agb_kg_bermudez"] * ratio

    cols = ["tree_volume", "crown_projection_area", "biomass"]
    sums = inter.groupby("grid_id")[cols].sum().round(2).reset_index()

    grid = grid.merge(sums, on="grid_id", how="left")
    grid[cols] = grid[cols].fillna(0)
    return grid

def add_cell_pai_ret(grid, lai_path=TREES_LAI_PATH):
  """Bereken per 20x20 m gridcel het gemiddelde van pai_ret over de hele cel (inclusief open ruimte)."""
  grid = grid.copy()
  grid["_cell_area"] = grid.geometry.area

  trees_lai = gpd.read_file(lai_path).to_crs(grid.crs)
  if "pai_ret" not in trees_lai.columns:
    raise KeyError(f"'pai_ret' niet gevonden in {lai_path}.")

  grid_union = grid.geometry.unary_union
  trees_lai = trees_lai[
      trees_lai["pai_ret"].notna() & trees_lai.intersects(grid_union)
  ].copy()

  if trees_lai.empty:
    grid["pai"] = 0.0
    return grid.drop(columns=["_cell_area"])

  inter = gpd.overlay(
      trees_lai[["pai_ret", "geometry"]],
      grid[["grid_id", "_cell_area", "geometry"]],
      how="intersection",
  )
  inter["inter_area"] = inter.geometry.area
  inter = inter[inter["inter_area"] > 0].copy()

  if inter.empty:
    grid["pai"] = 0.0
    return grid.drop(columns=["_cell_area"])

  inter["weighted_pai"] = inter["pai_ret"] * inter["inter_area"]
  weighted_sum = inter.groupby("grid_id")["weighted_pai"].sum()

  grid["pai"] = (
      (grid["grid_id"].map(weighted_sum).fillna(0.0) / grid["_cell_area"])
      .round(2)
  )
  return grid.drop(columns=["_cell_area"])
    
def determine_time_of_day(column_name):
    """Determine the time of day based on the hour in the given LST column."""
    if not column_name.startswith("LST_"):
        return None

    time_str = column_name.split(" ")[1]
    hour = int(time_str.split(":")[0])

    if 0 <= hour < 6:
        return "Night"
    elif 6 <= hour < 12:
        return "Morning"
    elif 12 <= hour < 18:
        return "Afternoon"
    else:
        return "Evening"

def add_ecostress(grid):
    tif_files = sorted(glob.glob(os.path.join(ECOSTRESS_DIR, "*.tif")))
    if not tif_files:
        raise FileNotFoundError(f"No .tif files in {ECOSTRESS_DIR}")

    pts = to_raster_crs(grid, tif_files[0]).geometry.centroid
    coords = list(zip(pts.x, pts.y))

    new_cols = {}
    for i, tif_path in enumerate(tif_files, 1):
        m = re.search(r"\d{8}T\d{6}", os.path.basename(tif_path))
        if m:
            dt = datetime.strptime(m.group(0), "%Y%m%dT%H%M%S")
            col = f"LST_{dt:%Y-%m-%d %H:%M:%S}"
        else:
            col = f"LST_{i}"
        print(f"[{i}/{len(tif_files)}] {col}")

        with rasterio.open(tif_path) as src:
            vals = np.array([v[0] for v in src.sample(coords)], dtype="float64")
            if src.nodata is not None:
                vals[vals == src.nodata] = np.nan
        new_cols[col] = np.round(vals - 273.15, 2)  # Kelvin -> Celsius (NaN stays NaN)

    grid = grid.join(gpd.pd.DataFrame(new_cols, index=grid.index))

    # Gemiddelde LST per dagdeel (inclusief LST_Mean_Afternoon)
    tod_cols = {"Night": [], "Morning": [], "Afternoon": [], "Evening": []}
    for col in new_cols.keys():
        tod = determine_time_of_day(col)
        if tod:
            tod_cols[tod].append(col)

    for tod, cols in tod_cols.items():
        if cols:
            grid[f"LST_Mean_{tod}"] = grid[cols].mean(axis=1).round(2)
        else:
            grid[f"LST_Mean_{tod}"] = np.nan

    return grid
        


# =====================================================================
# MAIN
# =====================================================================
if __name__ == "__main__":
    grid = load_grid_for_neighbourhood()

    grid = add_distance_to_sea(grid)
    print("Distance to sea added.")

    for path, column_map in CITY_GRIDS.items():
        grid = add_citywide_grid_attributes(grid, path, column_map)
    print("Land cover and shadow features added.")

    grid = add_tree_features(grid)
    print("Tree features added.")

    grid = add_cell_pai_ret(grid)
    print("Mean pai per grid cell added.")

    grid = add_ecostress(grid)
    print("ECOSTRESS temperature data and time-of-day means added.")

    grid.to_file(OUTPUT_PATH, driver="GPKG")
    print(f"Saved {len(grid)} cells to {OUTPUT_PATH}")