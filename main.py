import os
import glob
import sys
import time
import numpy as np
import geopandas as gpd
import pickle
import pandas as pd

from tree_processing.models import CrownGrowthModel
from tree_processing.separation import FoxTree

def process_file(input_path, output_path, radius, v_res, min_pts, municipal_trees_path=None, ref_excel_path=None, growth_model=None):
    """
    Handles loading, processing, and saving for a single file with timing and Pickle caching.
    """
    file_start_time = time.time()

    # 1. Definieer het cache pad
    cache_path = output_path.replace('.xyz', '_fox_tree_cache.pkl')
    fox_tree = None

    # 2. Check of er al een gecachte status bestaat
    if os.path.exists(cache_path):
        print(f"Gecachte boomclusters gevonden! Inladen vanaf: {os.path.basename(cache_path)}")
        t_cache_start = time.time()
        try:
            with open(cache_path, "rb") as f:
                fox_tree = pickle.load(f)
            t_cache_end = time.time()
            print(f"  [Time] Cache Inladen: {t_cache_end - t_cache_start:.4f} sec (Data inlezen & scheiden overgeslagen!)")
        except Exception as e:
            print(f"Kon cache niet inladen ({e}). Er wordt opnieuw gerekend.")
            fox_tree = None

    # 3. Als er geen cache is, voer het volledige inlees- en scheidingsproces uit
    if fox_tree is None:
        try:
            t_load_start = time.time()
            points = np.loadtxt(input_path, usecols=(0, 1, 2))
            t_load_end = time.time()
        except Exception as e:
            print(f"Error loading data from {input_path}: {e}")
            return

        if points.size == 0:
            print(f"Point cloud in {input_path} is empty or invalid.")
            return

        muni_trees = None
        if municipal_trees_path and os.path.exists(municipal_trees_path):
            try:
                muni_trees = gpd.read_file(municipal_trees_path)
                print(f"Succesvol {len(muni_trees)} gemeentebomen ingeladen uit .gpkg!")
            except Exception as e:
                print(f"Fout bij het inladen van gemeentebomen .gpkg ({municipal_trees_path}): {e}")

        growth_model_inst = CrownGrowthModel(ref_excel_path) if ref_excel_path else None

        print(f"\nProcessing: {os.path.basename(input_path)}")
        print(f"Loaded {len(points)} points.")
        print(f"  [Time] Data Loading: {t_load_end - t_load_start:.4f} sec")

        # Tree Initialization & Separation
        t_process_start = time.time()
        fox_tree = FoxTree(points, radius, v_res, min_pts, municipal_trees=muni_trees, growth_model=growth_model_inst)
        fox_tree.separate_trees()
        t_process_end = time.time()
        print(f"  [Time] Tree Separation: {t_process_end - t_process_start:.4f} sec")

        # Opslaan in cache voor de volgende keer
        try:
            with open(cache_path, "wb") as f:
                pickle.dump(fox_tree, f)
            print(f"Resulaten opgeslagen in cache: {os.path.basename(cache_path)}")
        except Exception as e:
            print(f"Kon cache niet opslaan: {e}")

    # 4. Visualize a few sample trees (Draait nu supersnel uit de cache!)
    sample_tree_ids = list(fox_tree.trees.keys())[1:6]  # Visualiseer een paar bomen (bijv. 5)
    for t_id in sample_tree_ids:
        fox_tree.visualize_tree(tree_id=t_id, alpha=0.8)
        
    # 5. Output
    t_write_start = time.time()
    # fox_tree.output_trees(output_path)  # Optioneel uitgeschakeld als je alleen polygonen wilt
    fox_tree.output_tree_polygons(output_path.replace('.xyz', '_polygons.gpkg'))
    t_write_end = time.time()
    
    file_end_time = time.time()

    print(f"\n--- Timing Summary for {os.path.basename(input_path)} ---")
    print(f"  Writing Output:    {t_write_end - t_write_start:.4f} sec")
    print(f"  Total File Time:   {file_end_time - file_start_time:.4f} sec")
    print("---------------------------------------------------------")


if __name__ == "__main__":
    # =========================================================
    #                    USER PARAMETERS
    # =========================================================
    
    # Directory settings
    INPUT_DIR_NAME = "Input"
    OUTPUT_DIR_NAME = "Output"
    MUNICIPAL_TREES_FILE = "bomen_denhaag.gpkg"  # Optional: Path to municipal trees file (GPKG or CSV)
    REF_EXCEL_PATH = "additional_parameters.xlsx"  # Optional: Path to Appendix 4 reference table for crown growth model
    WIJK = "valkenboskwartier"
    
    # Algorithm parameters
    RADIUS = 2.5              # Search radius
    VERTICAL_RESOLUTION = 1.5 # Vertical slice resolution
    MIN_PTS_PER_CLUSTER = 3   # Minimum points to form a tree seed

    MERGED_OUTPUT_NAME = f"{WIJK}_alle_bomen_{RADIUS}_{VERTICAL_RESOLUTION}_{MIN_PTS_PER_CLUSTER}.gpkg"
    
    # =========================================================
    #                   MAIN EXECUTION
    # =========================================================
    
    batch_start_time = time.time()

    # 1. Setup paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(script_dir, INPUT_DIR_NAME)
    output_dir = os.path.join(script_dir, OUTPUT_DIR_NAME)
    
    # 2. Check Input Directory
    if not os.path.exists(input_dir):
        print(f"Error: Input directory '{INPUT_DIR_NAME}' not found at {input_dir}")
        sys.exit(1)
        
    # 3. Create Output Directory if it doesn't exist
    if not os.path.exists(output_dir):
        print(f"Creating output directory: {output_dir}")
        os.makedirs(output_dir)
        
    # 4. Find all .xyz files
    xyz_files = glob.glob(os.path.join(input_dir, "*.xyz"))
    
    if not xyz_files:
        print(f"No .xyz files found in {input_dir}")
        sys.exit(0)
        
    print(f"Found {len(xyz_files)} files to process.")
    
    # 5. Process loop
    for file_path in xyz_files:
        base_name = os.path.basename(file_path)
        name_root, ext = os.path.splitext(base_name)
        
        # Skip output files if they accidentally ended up in input folder
        if f"_{RADIUS}_{VERTICAL_RESOLUTION}_{MIN_PTS_PER_CLUSTER}" in name_root:
            continue

        # Construct output filename: name_radius_res_minpts.xyz
        out_filename = f"{name_root}_{RADIUS}_{VERTICAL_RESOLUTION}_{MIN_PTS_PER_CLUSTER}{ext}"
        out_full_path = os.path.join(output_dir, out_filename)
        
        process_file(file_path, out_full_path, RADIUS, VERTICAL_RESOLUTION, MIN_PTS_PER_CLUSTER, municipal_trees_path=os.path.join(input_dir, MUNICIPAL_TREES_FILE), ref_excel_path=os.path.join(input_dir, REF_EXCEL_PATH) if REF_EXCEL_PATH else None, growth_model=None)
        
    print("\n" + "="*50)
    print("Alle losse bestanden verwerkt. Bezig met samenvoegen tot één wijk-bestand...")
    print("="*50)

    # Zoek alle gegenereerde polygonen GeoPackages in de output map
    polygon_files = glob.glob(os.path.join(output_dir, f"{WIJK}*_polygons.gpkg"))

    if polygon_files:
        gdf_list = []
        for p_file in polygon_files:
            # Sla het uiteindelijke wijkbestand zelf over als dat er al stond van een vorige run
            if os.path.basename(p_file) == MERGED_OUTPUT_NAME:
                continue
            try:
                gdf = gpd.read_file(p_file)
                gdf_list.append(gdf)
            except Exception as e:
                print(f"Kon {os.path.basename(p_file)} niet inlezen voor samenvoeging: {e}")

        if gdf_list:
            # Combineer alle GeoDataFrames in één grote GeoDataFrame
            merged_gdf = pd.concat(gdf_list, ignore_index=True)

            # Remove duplicates based on geometry and attributes if necessary
            initial_count = len(merged_gdf)
            if "measured_cv_m3" in merged_gdf.columns:
                # Verwijder rijen waar geen gemeten kroonvolume uit de puntwolk is berekend
                merged_gdf = merged_gdf[merged_gdf["measured_cv_m3"].notna() & (merged_gdf["measured_cv_m3"] > 0)]
                print(f"Gemeentebomen zonder puntwolk-meting gefilterd: {initial_count - len(merged_gdf)} rijen verwijderd.")

            # Ontdubbelen op basis van geometry / centroid zoals je al deed
            initial_count_dedup = len(merged_gdf)
            merged_gdf = merged_gdf.drop_duplicates(subset=['geometry'])
            
            merged_gdf['centroid'] = merged_gdf.geometry.centroid
            merged_gdf = merged_gdf.drop_duplicates(subset=['centroid'])
            merged_gdf = merged_gdf.drop(columns=['centroid'])
            
            print(f"Dubbele bomen verwijderd door overlap: {initial_count_dedup - len(merged_gdf)} bomen gewist.")
            # Sla op in de output map
            merged_output_path = os.path.join(output_dir, MERGED_OUTPUT_NAME)
            merged_gdf.to_file(merged_output_path, driver="GPKG")
            
            print(f" Succesvol! Alle bomen samengevoegd.")
            print(f" Totaal aantal bomen in wijkbestand: {len(merged_gdf)}")
            print(f" Opgeslagen als: {merged_output_path}")
        else:
            print("Geen geldige polygonen gevonden om samen te voegen.")
    else:
        print("Geen polygonen bestanden gevonden in de output directory.")

    batch_end_time = time.time()
    print(f"\nAll tasks completed in {batch_end_time - batch_start_time:.4f} seconds.")

    
