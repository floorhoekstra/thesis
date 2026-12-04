"""Kroonmetingen en biomassa op basis van de puntenwolk van een boom.

CROWN_METHOD bepaalt hoe kroonoppervlak, -volume en -polygoon worden bepaald:
  "convex_hull"  : 2D/3D convex hull (geen parameters; bovengrens, want holtes tellen mee)
  "voxel"        : aantal bezette voxels (onderschat bij ijle puntenwolken)
  "voxel_filled" : per xy-kolom alle voxels tussen laagste en hoogste punt gevuld
"""
import numpy as np
from scipy.spatial import ConvexHull
from shapely.geometry import MultiPoint, MultiPolygon, Polygon, box
from shapely.ops import unary_union

# --- Instellingen ---------------------------------------------------------
CROWN_METHOD = "convex_hull"   # "convex_hull", "voxel" of "voxel_filled"
VOXEL_SIZE = 0.5               # ribbe van een voxel in meter (alleen voor voxel-methodes)

# Bermudez et al., 2026: AGB = exp(a) * (CA * H) ** b
BERMUDEZ_A = 3.0863
BERMUDEZ_B = 0.8127

if CROWN_METHOD not in ("convex_hull", "voxel", "voxel_filled"):
    raise ValueError(f"Onbekende CROWN_METHOD: {CROWN_METHOD}")


# --- Hulpfuncties voor voxels ---------------------------------------------
def _unique_points(points, ndim, min_points):
    """Unieke punten (eerste `ndim` kolommen), of None bij te weinig punten."""
    pts = np.unique(np.asarray(points, dtype=float)[:, :ndim], axis=0)
    return pts if len(pts) >= min_points else None


def _voxel_index(pts, size):
    """Voxelindex per punt, geankerd op het minimum van de boom."""
    return np.floor((pts - pts.min(axis=0)) / size).astype(int)


def _column_extent(idx):
    """Per bezette (x, y)-kolom: laagste en hoogste bezette z-index."""
    cols, inverse = np.unique(idx[:, :2], axis=0, return_inverse=True)
    inverse = inverse.ravel()
    lo = np.full(len(cols), np.iinfo(int).max)
    hi = np.full(len(cols), -1)
    np.minimum.at(lo, inverse, idx[:, 2])
    np.maximum.at(hi, inverse, idx[:, 2])
    return cols, lo, hi


def _filled_voxels(idx):
    """Alle voxels tussen laagste en hoogste bezette voxel per kolom."""
    cols, lo, hi = _column_extent(idx)
    xy = np.repeat(cols, hi - lo + 1, axis=0)
    z = np.concatenate([np.arange(a, b + 1) for a, b in zip(lo, hi)])
    return np.column_stack([xy, z])


# --- Metingen -------------------------------------------------------------
def crown_area(points):
    """Kroonoppervlak (m2): 2D convex hull, of bezette xy-cellen bij voxel-methodes."""
    xy = _unique_points(points, ndim=2, min_points=3)
    if xy is None:
        return 0.0
    try:
        if CROWN_METHOD == "convex_hull":
            area = ConvexHull(xy - xy.mean(axis=0)).volume   # in 2D is .volume de oppervlakte
        else:
            area = len(np.unique(_voxel_index(xy, VOXEL_SIZE), axis=0)) * VOXEL_SIZE ** 2
        return round(float(area), 2)
    except Exception:       # bijv. alle punten op een lijn
        return 0.0


def crown_volume(points):
    """Kroonvolume (m3): 3D convex hull, of aantal voxels * voxelvolume."""
    pts = _unique_points(points, ndim=3, min_points=4)
    if pts is None:
        return 0.0
    try:
        if CROWN_METHOD == "convex_hull":
            volume = ConvexHull(pts - pts.mean(axis=0)).volume
        else:
            idx = _voxel_index(pts, VOXEL_SIZE)
            if CROWN_METHOD == "voxel":
                n_voxels = len(np.unique(idx, axis=0))
            else:
                _, lo, hi = _column_extent(idx)
                n_voxels = int((hi - lo + 1).sum())
            volume = n_voxels * VOXEL_SIZE ** 3
        return round(float(volume), 2)
    except Exception:       # bijv. alle punten in een vlak
        return 0.0


def crown_polygon(xy):
    """2D kroonpolygoon: convex hull, of de vereniging van bezette voxelcellen
    (bij meerdere delen het grootste deel). Geeft None als er geen polygoon is."""
    xy = _unique_points(xy, ndim=2, min_points=3)
    if xy is None:
        return None

    if CROWN_METHOD == "convex_hull":
        poly = MultiPoint(xy).convex_hull
    else:
        cells = np.unique(_voxel_index(xy, VOXEL_SIZE), axis=0)
        x0, y0 = xy.min(axis=0)
        s = VOXEL_SIZE
        poly = unary_union([box(x0 + i * s, y0 + j * s, x0 + (i + 1) * s, y0 + (j + 1) * s)
                            for i, j in cells])
        if isinstance(poly, MultiPolygon):
            poly = max(poly.geoms, key=lambda p: p.area)

    return poly if isinstance(poly, Polygon) and poly.area > 0 else None


def voxel_centers(points):
    """Middelpunten van de voxels van een boom (voor visualisatie), in oorspronkelijke coordinaten."""
    pts = np.unique(np.asarray(points, dtype=float)[:, :3], axis=0)
    idx = _voxel_index(pts, VOXEL_SIZE)
    idx = _filled_voxels(idx) if CROWN_METHOD == "voxel_filled" else np.unique(idx, axis=0)
    return pts.min(axis=0) + (idx + 0.5) * VOXEL_SIZE


def agb_bermudez(crown_area_m2, height_m):
    """Bovengrondse biomassa (kg) uit kroonoppervlak en boomhoogte."""
    if crown_area_m2 is None or height_m is None:
        return None
    try:
        agb = np.exp(BERMUDEZ_A) * (crown_area_m2 * height_m) ** BERMUDEZ_B
        if np.isnan(agb):
            return None
        return max(0.0, round(float(agb), 2))
    except Exception:
        return None


class CrownGrowthModel:
    """Leeg restant: oude *_fox_tree_cache.pkl bestanden verwijzen nog naar
    deze klasse. Mag weg zodra alle caches opnieuw zijn aangemaakt."""