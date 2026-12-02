"""
Per-tree gap fraction (Beer-Lambert) and LAI/PAI from AHN LAZ tiles.

Reads LAZ tiles in place (chunked), keeps only returns inside the crown
polygons and accumulates counts per tree. Nothing is copied.

Install:  pip install laspy[lazrs] geopandas shapely numpy

Usage:
    python lidar_pgap.py wijk_alle_bomen.gpkg D:/AHN_tiles out_with_lai.gpkg
    (the tile folder is searched recursively for *.laz / *.las)
"""
import argparse
import glob
import os

import geopandas as gpd
import laspy
import numpy as np
import shapely
from shapely import STRtree, box

# ---------------- parameters ----------------
GROUND_CLASS = 2
EXCLUDE_CLASSES = (6, 7, 9, 18)   # building, noise, water, high noise
G = 0.5                           # leaf angle projection (spherical)
MIN_PULSES = 30                   # below this the gap fraction is unreliable
PGAP_FLOOR = 0.02                 # avoid ln(0) for fully closed crowns
CHUNK = 2_000_000
CRS = "EPSG:28992"
# --------------------------------------------


def find_tiles(folder):
    files = []
    for ext in ("*.laz", "*.las", "*.LAZ", "*.LAS"):
        files += glob.glob(os.path.join(folder, "**", ext), recursive=True)
    return sorted(set(files))


def scan_angle_deg(pts):
    names = pts.point_format.dimension_names
    if "scan_angle" in names:             # point formats 6+, 0.006 deg units
        return np.abs(np.asarray(pts.scan_angle, dtype=float) * 0.006)
    if "scan_angle_rank" in names:        # point formats 0-5, degrees
        return np.abs(np.asarray(pts.scan_angle_rank, dtype=float))
    return None


def process_tile(path, tree, acc, chunk=CHUNK):
    with laspy.open(path) as f:
        h = f.header
        tile_box = box(h.mins[0], h.mins[1], h.maxs[0], h.maxs[1])
        if len(tree.query(tile_box, predicate="intersects")) == 0:
            return False

        n = acc["n_all"].size
        for pts in f.chunk_iterator(chunk):
            cls = np.asarray(pts.classification)
            keep = ~np.isin(cls, EXCLUDE_CLASSES)
            if not keep.any():
                continue

            x = np.asarray(pts.x)[keep]
            y = np.asarray(pts.y)[keep]
            cls = cls[keep]
            rn = np.asarray(pts.return_number)[keep]
            nr = np.asarray(pts.number_of_returns)[keep]
            ang = scan_angle_deg(pts)
            ang = ang[keep] if ang is not None else np.zeros(x.size)

            pt_idx, poly_idx = tree.query(shapely.points(x, y), predicate="intersects")
            if pt_idx.size == 0:
                continue

            is_ground = cls[pt_idx] == GROUND_CLASS
            is_first = rn[pt_idx] == 1
            is_last = rn[pt_idx] == nr[pt_idx]

            def add(key, mask=None, weights=None):
                p = poly_idx if mask is None else poly_idx[mask]
                w = None if weights is None else (weights if mask is None else weights[mask])
                acc[key] += np.bincount(p, weights=w, minlength=n)

            add("n_all")
            add("n_ground", is_ground)
            add("n_first", is_first)                       # ~ number of pulses
            add("n_ground_last", is_ground & is_last)      # pulses that reached the ground
            add("cos_sum", weights=np.cos(np.radians(ang[pt_idx])))
    return True


def main(poly_path, tile_dir, out_path):
    gdf = gpd.read_file(poly_path)
    if gdf.crs is None or gdf.crs.to_string() != CRS:
        gdf = gdf.to_crs(CRS)
    gdf = gdf.reset_index(drop=True)
    tree = STRtree(gdf.geometry.values)

    n = len(gdf)
    acc = {k: np.zeros(n) for k in ("n_all", "n_ground", "n_first", "n_ground_last", "cos_sum")}

    tiles = find_tiles(tile_dir)
    print(f"{len(tiles)} tiles found, {n} polygons.")
    used = 0
    for i, t in enumerate(tiles, 1):
        hit = process_tile(t, tree, acc)
        used += int(hit)
        print(f"[{i}/{len(tiles)}] {os.path.basename(t)} {'used' if hit else 'skipped (no overlap)'}")
    print(f"{used} tiles overlapped with the polygons.")

    # ---- metrics ----
    n_all, n_first = acc["n_all"], acc["n_first"]
    with np.errstate(divide="ignore", invalid="ignore"):
        pgap_ret = acc["n_ground"] / n_all                     # return-based
        pgap_pulse = acc["n_ground_last"] / n_first            # pulse-based
        mean_cos = np.where(n_all > 0, acc["cos_sum"] / n_all, 1.0)
        k = G / mean_cos

        def to_pai(pgap, ok):
            p = np.clip(pgap, PGAP_FLOOR, 1.0)
            out = -np.log(p) / k
            return np.where(ok, out, np.nan)

        gdf["lidar_n_returns"] = n_all
        gdf["lidar_n_pulses"] = n_first
        gdf["pgap_ret"] = np.where(n_all >= MIN_PULSES, pgap_ret, np.nan).round(3)
        gdf["pgap_pulse"] = np.where(n_first >= MIN_PULSES, pgap_pulse, np.nan).round(3)
        gdf["pai_ret"] = np.round(to_pai(pgap_ret, n_all >= MIN_PULSES), 2)
        gdf["pai_pulse"] = np.round(to_pai(pgap_pulse, n_first >= MIN_PULSES), 2)

    gdf.to_file(out_path, driver="GPKG")
    print(f"Saved: {out_path}")
    print(gdf[["pgap_ret", "pgap_pulse", "pai_ret", "pai_pulse"]].describe().round(2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("polygons")
    ap.add_argument("tile_dir")
    ap.add_argument("out")
    a = ap.parse_args()
    main(a.polygons, a.tile_dir, a.out)