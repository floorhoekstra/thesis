import glob
import os
import geopandas as gpd
import numpy as np
import rasterio

BASE = r"C:\Floor\Documenten\ENV-year-2\Thesis\Data"
ALBEDO_PATH = os.path.join(BASE, "sentinel_albedo.tif")
SVF_DIR = os.path.join(BASE, "svf_nl_v3_selectie")  # <- adjust to your SVF folder name


def to_raster_crs(gdf, raster_path):
  with rasterio.open(raster_path) as src:
    raster_crs = src.crs
  return gdf if gdf.crs == raster_crs else gdf.to_crs(raster_crs)


def sample_raster_at_centroids(grid, raster_path):
  pts = to_raster_crs(grid, raster_path).geometry.centroid
  coords = list(zip(pts.x, pts.y))

  with rasterio.open(raster_path) as src:
    vals = np.array([v[0] for v in src.sample(coords)], dtype="float32")
    if src.nodata is not None:
      vals[vals == src.nodata] = np.nan
  return vals


def sample_svf_folder(grid, svf_dir=SVF_DIR):
  tif_files = sorted(glob.glob(os.path.join(svf_dir, "*.tif")))
  if not tif_files:
    raise FileNotFoundError(f"No .tif files found in {svf_dir}")

  svf = np.full(len(grid), np.nan, dtype="float32")
  for tif_path in tif_files:
    vals = sample_raster_at_centroids(grid, tif_path)
    valid = np.isfinite(vals) & (vals >= 0.0) & (vals <= 1.0)
    svf[valid] = vals[valid]
  return svf


def update_gpkg_file(gpkg_path, albedo_path=ALBEDO_PATH, svf_dir=SVF_DIR):
  grid = gpd.read_file(gpkg_path).copy()

  albedo_vals = sample_raster_at_centroids(grid, albedo_path)
  svf_vals = sample_svf_folder(grid, svf_dir)

  grid["albedo"] = np.round(albedo_vals, 3)
  grid["sky_view_factor_knmi"] = np.round(svf_vals, 3)
  grid.to_file(gpkg_path, driver="GPKG")
  return len(grid)


if __name__ == "__main__":
  pattern = os.path.join(BASE, "master_grid_*.gpkg")
  gpkg_files = sorted(glob.glob(pattern))

  if not gpkg_files:
    raise FileNotFoundError(f"No matching files found for: {pattern}")

  for i, path in enumerate(gpkg_files, 1):
    n_cells = update_gpkg_file(path)
    print(f"[{i}/{len(gpkg_files)}] Updated {path} ({n_cells} cells)")