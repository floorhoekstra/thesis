"""Batch: .xyz-puntenwolken -> boomscheiding -> boompolygonen -> een bestand per wijk."""
import pickle
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from tree_processing.separation import FoxTree

# =====================================================================
#  INSTELLINGEN
# =====================================================================
WIJK = "valkenboskwartier"
INPUT_DIR = "Input"
OUTPUT_DIR = "Output"
MUNICIPAL_TREES_FILE = "bomen_denhaag.gpkg"   # in INPUT_DIR; optioneel

RADIUS = 2.5                # zoekstraal
VERTICAL_RESOLUTION = 1.5   # hoogte van een laag
MIN_PTS_PER_CLUSTER = 3     # minimaal aantal punten voor een boomkern

N_VISUALIZE = 0             # aantal voorbeeldbomen om te tonen (0 = geen)

PARAM_TAG = f"{RADIUS}_{VERTICAL_RESOLUTION}_{MIN_PTS_PER_CLUSTER}"
MERGED_OUTPUT_NAME = f"{WIJK}_alle_bomen_{PARAM_TAG}.gpkg"


# =====================================================================
#  Per tegel
# =====================================================================
def load_municipal_trees(path):
    if not path.exists():
        return None
    try:
        trees = gpd.read_file(path)
        print(f"{len(trees)} gemeentebomen ingeladen uit {path.name}")
        return trees
    except Exception as e:
        print(f"Fout bij het inladen van gemeentebomen ({path}): {e}")
        return None


def load_cache(cache_path):
    """Geef de gecachte FoxTree terug, of None als er geen (werkende) cache is."""
    if not cache_path.exists():
        return None
    try:
        with open(cache_path, "rb") as f:
            fox_tree = pickle.load(f)
        print(f"Cache ingeladen: {cache_path.name}")
        return fox_tree
    except Exception as e:
        print(f"Kon cache niet inladen ({e}). Er wordt opnieuw gerekend.")
        return None


def build_fox_tree(input_path, cache_path, municipal_path):
    """Lees de puntenwolk, scheid de bomen en sla het resultaat op in de cache."""
    try:
        points = np.loadtxt(input_path, usecols=(0, 1, 2))
    except Exception as e:
        print(f"Fout bij inlezen van {input_path}: {e}")
        return None
    if points.size == 0:
        print(f"Puntenwolk {input_path.name} is leeg.")
        return None
    print(f"{len(points)} punten ingeladen.")

    fox_tree = FoxTree(points, RADIUS, VERTICAL_RESOLUTION, MIN_PTS_PER_CLUSTER,
                       municipal_trees=load_municipal_trees(municipal_path))
    fox_tree.separate_trees()

    try:
        with open(cache_path, "wb") as f:
            pickle.dump(fox_tree, f)
        print(f"Resultaat opgeslagen in cache: {cache_path.name}")
    except Exception as e:
        print(f"Kon cache niet opslaan: {e}")
    return fox_tree


def process_file(input_path, output_dir, municipal_path):
    t_start = time.time()
    print(f"\nProcessing: {input_path.name}")

    stem = output_dir / f"{input_path.stem}_{PARAM_TAG}"
    cache_path = Path(f"{stem}_fox_tree_cache.pkl")
    polygons_path = Path(f"{stem}_polygons.gpkg")

    fox_tree = load_cache(cache_path) or build_fox_tree(input_path, cache_path, municipal_path)
    if fox_tree is None:
        return

    for tree_id in list(fox_tree.trees)[:N_VISUALIZE]:
        fox_tree.visualize_tree(tree_id)

    fox_tree.output_tree_polygons(str(polygons_path))
    print(f"Klaar met {input_path.name} in {time.time() - t_start:.1f} s")


# =====================================================================
#  Samenvoegen
# =====================================================================
# def drop_duplicate_trees(gdf):
#     """Verwijder bomen met identieke geometrie of identiek zwaartepunt (tegels overlappen)."""
#     gdf = gdf[~gdf.geometry.to_wkb().duplicated()]
#     return gdf[~gdf.geometry.centroid.to_wkb().duplicated()]


# def merge_polygons(output_dir):
#     files = sorted(output_dir.glob(f"{WIJK}*_{PARAM_TAG}_polygons.gpkg"))
#     if not files:
#         print("Geen polygonen-bestanden gevonden in de output directory.")
#         return

#     parts = []
#     for path in files:
#         try:
#             parts.append(gpd.read_file(path))
#         except Exception as e:
#             print(f"Kon {path.name} niet inlezen: {e}")
#     if not parts:
#         print("Geen geldige polygonen gevonden om samen te voegen.")
#         return

#     merged = pd.concat(parts, ignore_index=True)

#     n = len(merged)
#     if "measured_cv_m3" in merged.columns:
#         merged = merged[merged["measured_cv_m3"].notna() & (merged["measured_cv_m3"] > 0)]
#         print(f"Bomen zonder gemeten kroonvolume verwijderd: {n - len(merged)}")

#     n = len(merged)
#     merged = drop_duplicate_trees(merged)
#     print(f"Dubbele bomen door overlap verwijderd: {n - len(merged)}")

#     out_path = output_dir / MERGED_OUTPUT_NAME
#     merged.to_file(out_path, driver="GPKG")
#     print(f"{len(merged)} bomen opgeslagen als: {out_path}")


# =====================================================================
#  Main
# =====================================================================
def main():
    t_start = time.time()
    base = Path(__file__).resolve().parent
    input_dir, output_dir = base / INPUT_DIR, base / OUTPUT_DIR

    if not input_dir.exists():
        sys.exit(f"Input directory niet gevonden: {input_dir}")
    output_dir.mkdir(exist_ok=True)

    xyz_files = sorted(input_dir.glob("*.xyz"))
    if not xyz_files:
        sys.exit(f"Geen .xyz-bestanden in {input_dir}")
    print(f"{len(xyz_files)} bestanden te verwerken.")

    municipal_path = input_dir / MUNICIPAL_TREES_FILE
    for path in xyz_files:
        if f"_{PARAM_TAG}" in path.stem:   # outputbestand dat per ongeluk in Input staat
            continue
        process_file(path, output_dir, municipal_path)

    print("\n" + "=" * 50)
    print("Samenvoegen tot een wijkbestand...")
    print("=" * 50)
    # merge_polygons(output_dir)

    print(f"\nKlaar in {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()