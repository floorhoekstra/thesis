"""Top-down boomscheiding (Fox-methode) en export van boompolygonen."""
import time
from concurrent.futures import ProcessPoolExecutor

import geopandas as gpd
import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from tree_processing.models import (
    CROWN_METHOD, VOXEL_SIZE,
    agb_bermudez, crown_area, crown_polygon, crown_volume, voxel_centers,
)

UNASSIGNED = -1  # tree_id van punten die nog bij geen enkele boom horen


# =====================================================================
#  Per-boom berekening (draait in een aparte process-worker)
# =====================================================================
def _process_single_tree(args):
    """Polygoon en attributen van een boom. Krijgt alleen de punten van deze boom."""
    t_id, points, attr = args
    if len(points) < 3:
        return None

    polygon = crown_polygon(points[:, :2])
    if polygon is None:
        return None

    z = points[:, 2]
    max_z, min_z = float(z.max()), float(z.min())
    height = max_z - min_z

    age = attr.get("age_years")
    if age and float(age) > 1800:                    # plantjaar -> leeftijd
        age = time.localtime().tm_year - float(age)

    ca = crown_area(points)
    is_municipal = attr.get("is_municipal", False)
    base_info = {
        "tree_id": int(t_id),
        "num_points": int(len(points)),
        "height_m": round(height, 2),
        "max_z": round(max_z, 2),
        "species_sci": attr.get("species_scientific"),
        "age_years": age,
        "crown_diameter": round(2 * np.sqrt(polygon.area / np.pi), 2),
        "crown_area": ca,
        "crown_volume": crown_volume(points),
        "biomass": agb_bermudez(ca, height),
        "is_municipal": is_municipal,
    }

    record = dict(attr.get("muni_attributes", {})) if is_municipal else {}
    record.update(base_info)
    record["poly_type"] = "measured_municipal" if is_municipal else "measured_ahn_tree"
    record["geometry"] = polygon
    return record


# =====================================================================
#  Boomscheiding
# =====================================================================
class FoxTree:
    def __init__(self, points_array, radius, vertical_resolution,
                 min_pts_per_cluster, municipal_trees=None):
        """
        :param points_array: numpy array (N, 3) met x, y, z
        :param municipal_trees: optionele GeoDataFrame met puntgeometrie; punten
                                dichtbij een gemeenteboom worden vooraf aan die boom gekoppeld
        """
        self.radius = radius
        self.vertical_resolution = vertical_resolution
        self.min_pts_seeds = min_pts_per_cluster

        self.points_data = points_array
        self.num_pts = len(points_array)
        self.z_min = points_array[:, 2].min()
        self.z_max = points_array[:, 2].max()

        self.tree_ids = np.full(self.num_pts, UNASSIGNED, dtype=int)
        self.parsed_pt_indices = []   # indices van alle reeds toegewezen punten
        self.next_tree_id = 0
        self.trees = {}               # tree_id -> lijst met puntindices
        self.tree_attributes = {}     # tree_id -> soort, leeftijd, gemeente-attributen

        if municipal_trees is not None and len(municipal_trees) > 0:
            self.seed_municipal_trees(municipal_trees)

    # ---------------------------------------------------------------
    def seed_municipal_trees(self, municipal_trees, search_radius=2.5):
        """Koppel punten binnen `search_radius` (m, xy) van een gemeenteboom aan een eigen tree_id."""
        print(f"Pre-seeding met {len(municipal_trees)} gemeentebomen...")
        kdtree_2d = cKDTree(self.points_data[:, :2])
        muni_xy = np.column_stack((municipal_trees.geometry.x, municipal_trees.geometry.y))
        neighbours = kdtree_2d.query_ball_point(muni_xy, r=search_radius)

        seeded = 0
        for i, pt_indices in enumerate(neighbours):
            free = [idx for idx in pt_indices if self.tree_ids[idx] == UNASSIGNED]
            if not free:
                continue

            row = municipal_trees.iloc[i]
            t_id = self.next_tree_id
            self.next_tree_id += 1

            self.tree_attributes[t_id] = {
                "species_scientific": row.get("Boomsoort wetenschappelijk", row.get("BOOMSOORT")),
                "age_years": row.get("Leeftijd", row.get("PLANTJAAR")),
                "is_municipal": True,
                "muni_attributes": row.drop("geometry").to_dict(),
            }
            self.trees[t_id] = list(free)
            self.tree_ids[free] = t_id
            self.parsed_pt_indices.extend(free)
            seeded += 1

        print(f"{seeded} gemeentebomen gekoppeld aan AHN-puntclusters.")

    # ---------------------------------------------------------------
    def get_pts_in_layer(self, lower_z, higher_z):
        """Indices van punten met lower_z < z <= higher_z."""
        z = self.points_data[:, 2]
        return np.where((z > lower_z) & (z <= higher_z))[0].tolist()

    def cluster_points(self, radius, pt_indices):
        """Cluster punten die binnen `radius` van elkaar liggen (BFS/radiuszoek, zoals de C++ versie)."""
        clusters = []
        if not pt_indices:
            return clusters

        layer_points = self.points_data[pt_indices]
        kdtree = cKDTree(layer_points)

        visited = set()   # globale puntindices die in een cluster zitten
        pushed = set()    # lokale indices die al op de stack hebben gestaan

        for start in range(len(pt_indices)):
            if pt_indices[start] in visited:
                continue

            cluster = []
            stack = [start]
            pushed.add(start)

            while stack:
                local_idx = stack.pop()
                global_idx = pt_indices[local_idx]

                if global_idx not in visited:
                    cluster.append(global_idx)
                    visited.add(global_idx)

                for nb in kdtree.query_ball_point(layer_points[local_idx], radius):
                    if nb not in pushed:
                        stack.append(nb)
                        pushed.add(nb)

            if len(cluster) >= self.min_pts_seeds:
                clusters.append(cluster)

        return clusters

    def assign_pts_to_trees(self, new_pt_ids, radius):
        """Wijs punten toe aan de dichtstbijzijnde reeds toegewezen boom.
        Geeft de punten terug die NIET zijn toegewezen."""
        if not self.parsed_pt_indices:
            return new_pt_ids

        parsed_tree = cKDTree(self.points_data[self.parsed_pt_indices])
        distances, nearest = parsed_tree.query(self.points_data[new_pt_ids], k=1)

        rest = []
        for pt_id, dist, nn in zip(new_pt_ids, distances, nearest):
            if dist < radius:
                tree_id = self.tree_ids[self.parsed_pt_indices[nn]]
                self.tree_ids[pt_id] = tree_id
                self.trees.setdefault(tree_id, []).append(pt_id)
                self.parsed_pt_indices.append(pt_id)
            else:
                rest.append(pt_id)
        return rest

    def generate_tree_clusters(self, pt_clusters):
        """Geef elk nieuw cluster een eigen tree_id."""
        for cluster in pt_clusters:
            t_id = self.next_tree_id
            self.next_tree_id += 1
            self.trees[t_id] = list(cluster)
            self.tree_ids[cluster] = t_id

    def separate_trees(self):
        print("Starting Top-Down Separation...")
        t_start = time.time()

        # Zijn er al gemeentebomen geseed, dan is de bovenste laag geen startlaag meer
        is_top_layer = len(self.parsed_pt_indices) == 0
        layer_idx = 0
        curr_height = self.z_max

        while curr_height >= self.z_min:
            lower = curr_height - self.vertical_resolution
            layer_ids = self.get_pts_in_layer(lower, curr_height)
            pt_ids = [pid for pid in layer_ids if self.tree_ids[pid] == UNASSIGNED]

            if pt_ids:
                t_layer = time.time()

                if is_top_layer:
                    rest_pts = pt_ids
                else:
                    # Eerst toewijzen aan bestaande bomen, herhalen tot er niets meer bijkomt
                    rest_pts = pt_ids
                    while True:
                        before = len(self.parsed_pt_indices)
                        rest_pts = self.assign_pts_to_trees(rest_pts, self.radius)
                        if len(self.parsed_pt_indices) == before:
                            break

                # Wat overblijft vormt nieuwe bomen
                clusters = self.cluster_points(self.radius, rest_pts) if rest_pts else []
                self.generate_tree_clusters(clusters)
                for cluster in clusters:
                    self.parsed_pt_indices.extend(cluster)
                if is_top_layer and clusters:
                    is_top_layer = False

                print(f"Layer {layer_idx}: [{lower:.2f} - {curr_height:.2f}] m, "
                      f"{len(pt_ids)} pts, {time.time() - t_layer:.2f} s")

            curr_height -= self.vertical_resolution
            layer_idx += 1

        print(f"Total separation time: {time.time() - t_start:.2f} s")

    # ---------------------------------------------------------------
    #  Export
    # ---------------------------------------------------------------
    def output_trees(self, filename):
        """Schrijf puntenwolk naar XYZ: TreeID X Y Z R G B (willekeurige kleur per boom)."""
        print(f"Writing output to {filename}...")
        try:
            with open(filename, "w") as f:
                for t_id, indices in self.trees.items():
                    r, g, b = np.random.randint(0, 255, size=3)
                    for x, y, z in self.points_data[indices]:
                        f.write(f"{t_id} {x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n")
            print("Finished writing file.")
        except IOError as e:
            print(f"Error writing file: {e}")

    def output_tree_polygons(self, filename, crs="EPSG:28992"):
        """Exporteer boompolygonen met attributen naar GeoPackage (parallel)."""
        print(f"Polygonen genereren voor {len(self.trees)} bomen -> {filename}")
        t_start = time.time()

        # Elke worker krijgt alleen de punten en attributen van zijn eigen boom
        tasks = (
            (t_id, self.points_data[indices], self.tree_attributes.get(t_id, {}))
            for t_id, indices in self.trees.items()
        )
        with ProcessPoolExecutor() as executor:
            records = [r for r in executor.map(_process_single_tree, tasks, chunksize=64)
                       if r is not None]

        if not records:
            print("Geen geldige boompolygonen gegenereerd.")
            return

        gdf = gpd.GeoDataFrame(records, crs=crs)
        gdf.to_file(filename, driver="GPKG")
        print(f"{len(gdf)} polygonen opgeslagen ({time.time() - t_start:.2f} s)")

    def visualize_tree(self, tree_id):
        """Toon puntenwolk en kroonvorm (convex hull of voxels, zie CROWN_METHOD) in PyVista."""
        import pyvista as pv

        if tree_id not in self.trees:
            print(f"Boom ID {tree_id} niet gevonden!")
            return

        points = np.unique(self.points_data[self.trees[tree_id]], axis=0)
        if len(points) < 4:
            print(f"Boom {tree_id} heeft te weinig unieke punten ({len(points)}).")
            return

        volume = crown_volume(points)
        print(f"Boom {tree_id} | volume: {volume} m3 ({CROWN_METHOD})")

        mesh = None
        try:
            if CROWN_METHOD == "convex_hull":
                simplices = ConvexHull(points - points.mean(axis=0)).simplices
                faces = np.c_[np.full(len(simplices), 3), simplices].ravel()
                mesh = pv.PolyData(points, faces)
            else:
                mesh = pv.PolyData(voxel_centers(points)).glyph(
                    geom=pv.Cube(), scale=False, orient=False, factor=VOXEL_SIZE)
        except Exception as e:
            print(f"Kon geen kroonvorm maken voor boom {tree_id}: {e}")

        plotter = pv.Plotter(window_size=[1024, 768])
        plotter.add_title(f"Tree ID: {tree_id} | Volume: {volume} m3 ({CROWN_METHOD})")
        plotter.add_mesh(pv.PolyData(points), color="#2ecc71", point_size=5,
                         render_points_as_spheres=True, label="Point cloud")
        if mesh is not None:
            plotter.add_mesh(mesh, color="#3498db", opacity=0.45, show_edges=True,
                             edge_color="#1b4f72", label=CROWN_METHOD)
        plotter.add_legend()
        plotter.add_axes()
        plotter.show_grid()
        plotter.show()