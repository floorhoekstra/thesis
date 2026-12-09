"""
lst_analysis.py - Land Surface Temperature (LST) analysis per neighbourhood.

Replaces plots.ipynb and relevant_statistics.ipynb.

Quick start (notebook / IPython)
--------------------------------
    from lst_analysis import Study
    study = Study.from_files()                    # loads all neighbourhoods once

    study.plot_lst_maps()                         # everything selected (default: all)
    study.plot_lst_maps(hoods="Zorgvliet", tods="Afternoon")
    study.plot_relationships(hoods=["Duindorp", "Zorgvliet"], tods=["Night", "Afternoon"])

    study.select(hoods="Valkenboskwartier", tods="Night")   # change the default selection
    study.plot_anomaly_maps()                               # now uses the new selection

Quick start (command line)
--------------------------
    python lst_analysis.py --list
    python lst_analysis.py --hoods Zorgvliet Duindorp --tods Night Afternoon --plots maps relationships
    python lst_analysis.py --hoods all --tods all --plots models --save figures/

Time series / clustering (one neighbourhood, ideally one time of day):
    study.plot_spaghetti("Schildersbuurt", "Afternoon", color_by="percentage_verharding")
    study.plot_choose_k("Schildersbuurt", "Afternoon")
    res = study.cluster_series("Schildersbuurt", "Afternoon", method="kmeans", k=6)
    study.plot_clusters(res); study.cluster_summary(res); study.plot_cluster_drivers(res)

Selection rules (every plot method accepts `hoods=` and `tods=`):
    None / "all"          -> everything
    "Zorgvliet"           -> a single neighbourhood
    ["Zorgvliet", "Duindorp"] -> several
Names are case-insensitive. Statistical plots/models pool the selected
neighbourhoods; maps always show one panel per neighbourhood.
"""
from __future__ import annotations

import argparse
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# =============================================================================
# CONFIGURATION  - the only place you should need to edit paths / defaults
# =============================================================================
DATA_DIR = Path("C:/Floor/Documenten/ENV-year-2/Thesis/Data")

# name -> path relative to DATA_DIR
# NOTE: in relevant_statistics.ipynb Valkenboskwartier pointed at the file
# *without* "_2"; plots.ipynb used "_2". Check which one you want.
NEIGHBORHOOD_FILES = {
    # "Geuzenkwartier": "geuzenkwartier/master_grid_geuzenkwartier.gpkg",
    # "Scheveningen": "scheveningen/master_grid_scheveningen.gpkg",
    # "Duinoord": "duinoord/master_grid_duinoord.gpkg",
    # "Duindorp": "duindorp/master_grid_duindorp.gpkg",
    # "Regentessekwartier": "regentessekwartier/master_grid_regentessekwartier.gpkg",
    # "Bomenbuurt": "bomenbuurt/master_grid_bomenbuurt.gpkg",
    # "Vogelwijk": "vogelwijk/master_grid_vogelwijk.gpkg",
    # "Rustenburg": "rustenburg/master_grid_rustenburg.gpkg",
    # "Transvaalkwartier": "transvaalkwartier/master_grid_transvaalkwartier.gpkg",
    # "Zeeheldenkwartier": "zeeheldenkwartier/master_grid_zeeheldenkwartier.gpkg",
    # "Centrum": "centrum/master_grid_centrum.gpkg",
    # "Groentemarkt": "groentemarkt/master_grid_groentemarkt.gpkg",
    # "Stationsbuurt": "stationsbuurt/master_grid_stationsbuurt.gpkg",
    # "Schildersbuurt": "schildersbuurt/master_grid_schildersbuurt.gpkg",
    # "Valkenboskwartier": "valkenboskwartier/master_grid_valkenboskwartier.gpkg",
    # "Zorgvliet": "zorgvliet/master_grid_zorgvliet.gpkg",
    "Den_Haag": "master_grid_denhaag_zonder_water.gpkg",
}
CRS = "EPSG:28992"  # Amersfoort / RD New

# Time-of-day blocks (6 h each, by hour in the "LST_<date> <HH:MM...>" column name)
TIME_OF_DAY_ORDER = ["Morning", "Afternoon", "Evening", "Night"]
TOD_COLORS = {"Morning": "#ed8936", "Afternoon": "#c53030", "Evening": "#805ad5", "Night": "#1a365d"}

# Columns used for the driver maps and the predictor-vs-LST plots
DRIVER_COLUMNS = ["crown_volume", "percentage_verharding", "sky_view_factor_knmi", "dist_to_sea_m", "albedo"]
# Columns used in the MLR / GAM models
MODEL_PREDICTORS = ["crown_volume", "percentage_verharding", "sky_view_factor_knmi", "dist_to_sea_m", "albedo"]

# column -> (axis label, colormap for maps)
COLUMN_INFO = {
    "crown_volume": ("Tree crown volume (m³)", "Greens"),
    "percentage_verharding": ("Impervious surface (%)", "Greys"),
    "percentage_combined_shadow": ("Combined shadow (%)", "Greys"),
    "dist_to_sea_m": ("Distance to sea (m)", "Greys"),
    "dist_to_sea_km": ("Distance to sea (km)", "Greys"),
    "sky_view_factor_knmi": ("Sky view factor (KNMI)", "Greys"),
    "pai": ("Plant area index", "Greens"),
    "albedo": ("Albedo", "Greys"),
}

# =============================================================================
# SMALL HELPERS
# =============================================================================


def time_of_day(column_name: str) -> str | None:
    """'LST_2023-07-01 13:45:00' -> 'Afternoon'. Returns None for non-overpass columns."""
    if not isinstance(column_name, str) or not column_name.startswith("LST_"):
        return None
    if column_name.startswith("LST_Mean_") or " " not in column_name:
        return None
    try:
        hour = int(column_name.split(" ", 1)[1].strip().split(":")[0])
    except (IndexError, ValueError):
        return None
    if 0 <= hour < 6:
        return "Night"
    if 6 <= hour < 12:
        return "Morning"
    if 12 <= hour < 18:
        return "Afternoon"
    if 18 <= hour < 24:
        return "Evening"
    return None


def overpass_columns(df: pd.DataFrame) -> dict[str, str]:
    """{column: time_of_day} for every individual overpass LST column."""
    return {c: t for c in df.columns if (t := time_of_day(c)) is not None}


def add_tod_means(df):
    """Add LST_Mean_<ToD> columns (mean over all overpasses in that block). Idempotent."""
    groups: dict[str, list[str]] = {t: [] for t in TIME_OF_DAY_ORDER}
    for col, tod in overpass_columns(df).items():
        groups[tod].append(col)
    for tod, cols in groups.items():
        name = f"LST_Mean_{tod}"
        df[name] = df[cols].apply(pd.to_numeric, errors="coerce").mean(axis=1) if cols else np.nan
    return df


def add_distance_columns(df):
    """Make sure both dist_to_sea_m and dist_to_sea_km exist (the notebooks used both)."""
    if "dist_to_sea_m" in df.columns and "dist_to_sea_km" not in df.columns:
        df["dist_to_sea_km"] = pd.to_numeric(df["dist_to_sea_m"], errors="coerce") / 1000
    elif "dist_to_sea_km" in df.columns and "dist_to_sea_m" not in df.columns:
        df["dist_to_sea_m"] = pd.to_numeric(df["dist_to_sea_km"], errors="coerce") * 1000
    return df


def _num(df, col) -> pd.Series:
    """Column as float (NaN where unparsable); all-NaN series if the column is missing."""
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def _label(col: str) -> str:
    return COLUMN_INFO.get(col, (col, "Greys"))[0]


def _binned_mean(x, y, n_bins=15, strategy="quantile", min_count=5):
    """Mean of x and y per bin (bins with fewer than `min_count` points are dropped)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) == 0 or np.all(x == x[0]):
        return np.array([]), np.array([])
    if strategy == "quantile":
        edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(x.min(), x.max(), n_bins + 1)
    if len(edges) < 2:
        return np.array([]), np.array([])
    idx = np.digitize(x, edges[1:-1], right=True)
    bx, by = [], []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() >= min_count:
            bx.append(x[m].mean())
            by.append(y[m].mean())
    return np.array(bx), np.array(by)


def _rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def _r2(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


@dataclass
class ModelResult:
    tod: str
    target: str
    X: pd.DataFrame
    y: pd.Series
    mlr: object  # statsmodels results
    gam: object  # pygam LinearGAM
    mlr_pred: np.ndarray
    gam_pred: np.ndarray


@dataclass
class TSData:
    """Per-cell LST time series for one neighbourhood (rows = grid cells, columns = overpass times)."""
    raw: pd.DataFrame   # filled series in degC (or degC relative to the neighbourhood median if relative=True)
    norm: pd.DataFrame  # after demean / zscore / none - this is what gets clustered
    hood: str
    tods: list
    relative: bool
    normalize: str


@dataclass
class ClusterResult:
    data: TSData
    labels: pd.Series        # index = grid cell; 0 = largest cluster ...; -1 = DBSCAN noise
    centroids: pd.DataFrame  # clusters x times (in the units of data.norm)
    method: str
    params: dict


# =============================================================================
# THE STUDY OBJECT
# =============================================================================


class Study:
    def __init__(self, grids: dict, save_dir: str | Path | None = None, show: bool = True):
        """grids: {neighbourhood name: GeoDataFrame}. Use Study.from_files() normally."""
        self.grids = {}
        for name, gdf in grids.items():
            gdf = add_distance_columns(add_tod_means(gdf.copy()))
            self.grids = {}
            for name, gdf in grids.items():
                gdf = gdf.copy()
                if "albedo" in gdf.columns:
                    alb = pd.to_numeric(gdf["albedo"], errors="coerce")
                    # Keep physically plausible snow-free albedo; set clouds / artifacts to NaN
                    gdf["albedo"] = alb.where((alb > 0) & (alb <= 0.5), np.nan)
                gdf = add_distance_columns(add_tod_means(gdf))
                self.grids[name] = gdf
        self.hoods = list(self.grids)
        self.tods = list(TIME_OF_DAY_ORDER)
        self.save_dir = Path(save_dir) if save_dir else None
        self.show = show
        self.models: dict[str, ModelResult] = {}
        self._last_hoods = list(self.grids)
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_files(cls, data_dir=DATA_DIR, files=NEIGHBORHOOD_FILES, **kwargs) -> "Study":
        import geopandas as gpd  # imported here so the module also imports without geopandas

        grids = {}
        for name, rel in files.items():
            path = Path(data_dir) / rel
            if not path.exists():
                warnings.warn(f"{name}: file not found, skipping ({path})")
                continue
            grids[name] = gpd.read_file(path).to_crs(CRS)
        if not grids:
            raise FileNotFoundError(f"No neighbourhood files found under {data_dir}")
        return cls(grids, **kwargs)

    # ---------------------------------------------------------------- selection
    def select(self, hoods=None, tods=None):
        """Change the default selection used when a plot method gets no hoods=/tods=."""
        self.hoods = self._resolve(hoods, list(self.grids), "neighbourhood")
        self.tods = self._resolve(tods, TIME_OF_DAY_ORDER, "time of day")
        return self

    def _resolve(self, sel, universe, kind):
        if sel is None:
            return list(self.hoods if kind == "neighbourhood" else self.tods)
        if isinstance(sel, str):
            sel = [sel]
        if any(s.lower() == "all" for s in sel):
            return list(universe)
        lookup = {u.lower(): u for u in universe}
        out = []
        for s in sel:
            if s.lower() not in lookup:
                raise ValueError(f"Unknown {kind} '{s}'. Options: {universe}")
            out.append(lookup[s.lower()])
        return [u for u in universe if u in out]  # keep canonical order

    def _h(self, hoods):
        self._last_hoods = self._resolve(hoods, list(self.grids), "neighbourhood")
        return self._last_hoods

    def _t(self, tods):
        return self._resolve(tods, TIME_OF_DAY_ORDER, "time of day")

    def _present(self, cols, hoods):
        """Keep only columns that exist in every selected neighbourhood."""
        ok = [c for c in cols if all(c in self.grids[h].columns for h in hoods)]
        missing = [c for c in cols if c not in ok]
        if missing:
            warnings.warn(f"Skipping columns not present in all selected neighbourhoods: {missing}")
        return ok

    def _finish(self, fig, name):
        if self.save_dir:
            tag = "all" if len(self._last_hoods) == len(self.grids) else "-".join(self._last_hoods)
            fig.savefig(self.save_dir / f"{name}__{tag}.png", dpi=200, bbox_inches="tight")
        if self.show:
            plt.show()
        else:
            plt.close(fig)

    @staticmethod
    def _title_suffix(hoods, tods):
        return f"{', '.join(hoods)} | {', '.join(tods)}"

    # -------------------------------------------------------------- data tables
    def pooled(self, hoods=None, cols=()) -> pd.DataFrame:
        """Selected neighbourhoods stacked into one plain DataFrame (numeric, with 'neighborhood')."""
        hoods = self._h(hoods)
        parts = []
        for h in hoods:
            g = self.grids[h]
            d = pd.DataFrame({c: _num(g, c) for c in cols})
            d["neighborhood"] = h
            parts.append(d)
        return pd.concat(parts, ignore_index=True)

    def long_table(self, hoods=None, tods=None, use="mean", predictors=()) -> pd.DataFrame:
        """One row per (cell, time-of-day[, overpass]) with columns: lst, time_of_day, neighborhood, predictors.

        use="mean"     -> one row per cell and time-of-day (LST_Mean_<ToD>)
        use="overpass" -> one row per cell and individual satellite overpass
        """
        hoods, tods = self._h(hoods), self._t(tods)
        parts = []
        for h in hoods:
            g = self.grids[h]
            if use == "mean":
                cols = {f"LST_Mean_{t}": t for t in tods if f"LST_Mean_{t}" in g.columns}
            else:
                cols = {c: t for c, t in overpass_columns(g).items() if t in tods}
            if not cols:
                continue
            base = pd.DataFrame({p: _num(g, p) for p in predictors})
            lst = pd.DataFrame({c: _num(g, c) for c in cols})
            wide = pd.concat([base, lst], axis=1)
            long = wide.melt(id_vars=list(predictors), value_vars=list(cols), var_name="source", value_name="lst")
            long["time_of_day"] = long["source"].map(cols)
            long["neighborhood"] = h
            parts.append(long)
        if not parts:
            raise ValueError("No LST data for this selection.")
        return pd.concat(parts, ignore_index=True).dropna(subset=list(predictors) + ["lst"])

    # =========================================================================
    # MAPS
    # =========================================================================
    def _map_grid(self, hoods, specs, suptitle, name, cell=(4.2, 3.8), legend_handles=None):
        """Generic map figure.
        1 spec  -> one panel per neighbourhood (2-column wrap), one shared colourbar.
        n specs -> rows = neighbourhoods, columns = specs, one colourbar per column.
        spec keys: values(h)->Series, title, cmap, label, [vmin, vmax, norm, extend, categorical]
        """
        single = len(specs) == 1
        if single:
            n = len(hoods)
            ncols = 1 if n == 1 else 2
            nrows = math.ceil(n / ncols)
            fig, axes = plt.subplots(
                nrows, ncols, figsize=(cell[0] * ncols + 1.5, cell[1] * nrows + 0.8),
                squeeze=False, constrained_layout=True,
            )
            cells = [(axes[i // ncols][i % ncols], hoods[i], specs[0], i // ncols, i % ncols) for i in range(n)]
            for j in range(n, nrows * ncols):
                axes[j // ncols][j % ncols].set_axis_off()
        else:
            fig, axes = plt.subplots(
                len(hoods), len(specs), figsize=(cell[0] * len(specs) + 0.5, cell[1] * len(hoods) + 1.4),
                squeeze=False, constrained_layout=True,
            )
            cells = [(axes[r][c], hoods[r], specs[c], r, c) for r in range(len(hoods)) for c in range(len(specs))]

        # shared colour limits per spec (2nd-98th percentile unless fixed)
        for sp in specs:
            if sp.get("categorical") or sp.get("norm") is not None or (sp.get("vmin") is not None and sp.get("vmax") is not None):
                continue
            vals = pd.concat([sp["values"](h).dropna() for h in hoods], ignore_index=True)
            if len(vals):
                sp["vmin"], sp["vmax"] = float(vals.quantile(0.02)), float(vals.quantile(0.98))

        for ax, h, sp, r, c in cells:
            vals = sp["values"](h)
            gdf = self.grids[h]
            if vals.notna().sum() == 0:
                gdf.plot(ax=ax, color="lightgrey", linewidth=0)
            else:
                kw = dict(norm=sp["norm"]) if sp.get("norm") is not None else dict(vmin=sp["vmin"], vmax=sp["vmax"])
                gdf.assign(_v=vals).plot(
                    column="_v", ax=ax, cmap=sp["cmap"], linewidth=0,
                    missing_kwds={"color": "lightgrey"}, **kw,
                )
            ax.set_aspect("equal")
            ax.set_axis_off()
            if single:
                ax.set_title(h, fontsize=11, fontweight="bold")
            else:
                if r == 0:
                    ax.set_title(sp["title"], fontsize=11, fontweight="bold", pad=8)
                if c == 0:
                    ax.text(-0.05, 0.5, h, transform=ax.transAxes, ha="right", va="center",
                            fontsize=11, fontweight="bold")

        # colourbars
        if legend_handles is None:
            if single:
                sp = specs[0]
                sm = plt.cm.ScalarMappable(cmap=sp["cmap"], norm=sp.get("norm") or Normalize(sp["vmin"], sp["vmax"]))
                sm.set_array([])
                cb = fig.colorbar(sm, ax=[a for a, *_ in cells], location="right", shrink=0.85, pad=0.02,
                                  extend=sp.get("extend", "neither"))
                cb.set_label(sp["label"])
            else:
                for c, sp in enumerate(specs):
                    sm = plt.cm.ScalarMappable(cmap=sp["cmap"], norm=sp.get("norm") or Normalize(sp["vmin"], sp["vmax"]))
                    sm.set_array([])
                    cb = fig.colorbar(sm, ax=axes[:, c], location="bottom", fraction=0.03, pad=0.02,
                                      shrink=0.85, extend=sp.get("extend", "neither"))
                    cb.set_label(sp["label"], fontsize=8.5)
                    cb.ax.tick_params(labelsize=8.5)
        else:
            fig.legend(handles=legend_handles, loc="lower center", ncol=len(legend_handles),
                       frameon=False, bbox_to_anchor=(0.5, -0.04), fontsize=9.5)

        fig.suptitle(suptitle, fontsize=13, fontweight="bold")
        self._finish(fig, name)

    def plot_lst_maps(self, hoods=None, tods=None, cmap="inferno"):
        """Mean LST per time of day: rows = neighbourhoods, columns = time of day."""
        hoods, tods = self._h(hoods), self._t(tods)
        specs = [dict(values=lambda h, c=f"LST_Mean_{t}": _num(self.grids[h], c),
                      title=f"{t} mean LST", cmap=cmap, label=f"{t} mean LST (°C)") for t in tods]
        self._map_grid(hoods, specs, "Mean LST by time of day", f"lst_maps_{'-'.join(tods)}")

    def plot_driver_maps(self, hoods=None, drivers=None):
        """Spatial drivers (tree volume, impervious %, shadow, distance to sea)."""
        hoods = self._h(hoods)
        drivers = self._present(drivers or DRIVER_COLUMNS, hoods)
        specs = [dict(values=lambda h, c=c: _num(self.grids[h], c), title=_label(c),
                      cmap=COLUMN_INFO.get(c, (c, "Greys"))[1], label=_label(c)) for c in drivers]
        self._map_grid(hoods, specs, "Spatial drivers", "driver_maps")

    def plot_anomaly_maps(self, hoods=None, tods=None, reference="all", vmax=3.5):
        """LST minus the time-of-day mean. reference='all' uses the mean over ALL neighbourhoods
        (so a single-neighbourhood plot stays comparable); 'selected' uses only the selected ones."""
        hoods, tods = self._h(hoods), self._t(tods)
        ref_hoods = list(self.grids) if reference == "all" else hoods
        specs = []
        for t in tods:
            col = f"LST_Mean_{t}"
            ref = pd.concat([_num(self.grids[h], col).dropna() for h in ref_hoods]).mean()
            specs.append(dict(values=lambda h, c=col, m=ref: _num(self.grids[h], c) - m,
                              title=f"{t} ΔLST\n(mean = {ref:.1f} °C)", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                              extend="both", label="Difference from mean (°C; red = warmer)"))
        self._map_grid(hoods, specs, f"LST relative to the {reference}-neighbourhood mean",
                       f"anomaly_maps_{'-'.join(tods)}")

    def plot_hotspots(self, hoods=None, tods=None, q=0.20):
        """Hottest / coolest q-fraction of cells (per neighbourhood and time of day)."""
        hoods, tods = self._h(hoods), self._t(tods)
        cmap = ListedColormap(["#2b6cb0", "#f7fafc", "#c53030"])
        norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], cmap.N)

        def classify(h, col):
            v = _num(self.grids[h], col)
            lo, hi = v.quantile(q), v.quantile(1 - q)
            cat = pd.Series(np.nan, index=v.index)
            cat[v.notna()] = 0.0
            cat[v.notna() & (v <= lo)] = -1.0
            cat[v.notna() & (v >= hi)] = 1.0
            return cat

        specs = [dict(values=lambda h, c=f"LST_Mean_{t}": classify(h, c), title=t, cmap=cmap, norm=norm,
                      categorical=True, label="") for t in tods]
        handles = [
            Patch(facecolor="#c53030", label=f"Warmest {int(q * 100)}% (hot spot)"),
            Patch(facecolor="#f7fafc", edgecolor="#cbd5e0", label=f"Middle {int((1 - 2 * q) * 100)}%"),
            Patch(facecolor="#2b6cb0", label=f"Coolest {int(q * 100)}% (cool spot)"),
            Patch(facecolor="lightgrey", label="No data"),
        ]
        self._map_grid(hoods, specs, f"Hot & cool cells (top/bottom {int(q * 100)}%)",
                       f"hotspots_{'-'.join(tods)}", legend_handles=handles)

    def animate_overpasses(self, tod="Afternoon", hoods=None, path="lst_anomalies.mp4", fps=3):
        """Animation of individual overpasses (anomaly vs. that time-of-day mean). Needs ffmpeg for mp4
        (use a .gif path to use pillow instead)."""
        from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

        hoods = self._h(hoods)
        cols = sorted({c for h in hoods for c, t in overpass_columns(self.grids[h]).items() if t == tod},
                      key=lambda c: pd.to_datetime(c[4:], errors="coerce"))
        anoms = {h: pd.DataFrame({c: _num(self.grids[h], c) - _num(self.grids[h], f"LST_Mean_{tod}")
                                  for c in cols if c in self.grids[h].columns}) for h in hoods}
        vmax = max(float(np.nanmax(np.abs(a.to_numpy()))) for a in anoms.values())
        vmax = math.ceil(vmax * 10) / 10 or 5.0
        n = len(hoods)
        ncols = 1 if n == 1 else 2
        fig, axes = plt.subplots(math.ceil(n / ncols), ncols, figsize=(6 * ncols, 5 * math.ceil(n / ncols)),
                                 squeeze=False, constrained_layout=True)
        flat = axes.ravel()
        for ax in flat[n:]:
            ax.set_axis_off()
        for ax, h in zip(flat, hoods):
            x0, y0, x1, y1 = self.grids[h].total_bounds
            ax.set_xlim(x0, x1), ax.set_ylim(y0, y1)
            ax.set_aspect("equal"), ax.set_axis_off(), ax.set_title(h, fontweight="bold")
        sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=Normalize(-vmax, vmax))
        sm.set_array([])
        fig.colorbar(sm, ax=list(flat[:n]), location="right", shrink=0.85).set_label(f"{tod} LST anomaly (°C)")
        title = fig.suptitle("", fontweight="bold")

        def update(i):
            title.set_text(f"{tod} LST anomaly - {cols[i][4:]}")
            for ax, h in zip(flat, hoods):
                for coll in list(ax.collections):
                    coll.remove()
                if cols[i] in anoms[h].columns:
                    self.grids[h].assign(_a=anoms[h][cols[i]]).plot(
                        column="_a", ax=ax, cmap="RdBu_r", vmin=-vmax, vmax=vmax, linewidth=0,
                        missing_kwds={"color": "lightgrey"})

        anim = FuncAnimation(fig, update, frames=len(cols), interval=400)
        anim.save(path, writer=PillowWriter(fps=fps) if str(path).endswith(".gif") else FFMpegWriter(fps=fps))
        plt.close(fig)
        print(f"Saved {path}")

    # =========================================================================
    # DISTRIBUTIONS, RELATIONSHIPS, CORRELATIONS
    # =========================================================================
    def plot_lst_distributions(self, hoods=None, tods=None):
        """Boxplots of mean LST per neighbourhood, one box per time of day."""
        hoods, tods = self._h(hoods), self._t(tods)
        df = self.long_table(hoods, tods, use="mean")
        fig, ax = plt.subplots(figsize=(2.2 * len(hoods) + 3, 5))
        sns.boxplot(data=df, x="neighborhood", y="lst", hue="time_of_day", order=hoods, hue_order=tods,
                    palette=TOD_COLORS, fliersize=2, linewidth=1, ax=ax)
        ax.set_xlabel("")
        ax.set_ylabel("Mean LST (°C)")
        ax.set_title("LST distribution per neighbourhood", fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(title="Time of day", frameon=False)
        self._finish(fig, "lst_distributions")

    def _draw_xy(self, ax, df, x, y, group_col, colors, scatter=True, bins=True, n_bins=15,
                 bin_strategy="quantile", min_bin_count=5, max_points=20000):
        groups = [(None, "#555555")] if group_col is None else list(colors.items())
        for key, color in groups:
            part = df if key is None else df[df[group_col] == key]
            if part.empty:
                continue
            if scatter:
                p = part.sample(max_points, random_state=0) if len(part) > max_points else part
                ax.scatter(p[x], p[y], s=8, alpha=0.18 if bins else 0.5, color=color, edgecolors="none", zorder=1)
            if bins:
                bx, by = _binned_mean(part[x], part[y], n_bins, bin_strategy, min_bin_count)
                if len(bx):
                    ax.plot(bx, by, color=color, marker="o", ms=5, lw=2, mec="white", mew=0.6, zorder=3)
        ax.grid(alpha=0.25)

    def _group_colors(self, color_by, df, hoods, tods):
        if color_by == "tod":
            return "time_of_day", {t: TOD_COLORS[t] for t in tods}
        if color_by == "neighborhood":
            pal = sns.color_palette("tab10", len(hoods))
            return "neighborhood", dict(zip(hoods, pal))
        return None, {}

    def plot_relationships(self, hoods=None, tods=None, predictors=None, use="mean", color_by="tod",
                           scatter=True, bins=True, n_bins=15, bin_strategy="quantile", min_bin_count=5):
        """LST vs. each predictor (one panel per predictor), pooled over the selected neighbourhoods.

        use:      "mean" (LST_Mean_<ToD>) or "overpass" (every individual satellite overpass)
        color_by: "tod" | "neighborhood" | None  (use "neighborhood" with ONE time of day)
        """
        hoods, tods = self._h(hoods), self._t(tods)
        preds = self._present(predictors or DRIVER_COLUMNS, hoods)
        df = self.long_table(hoods, tods, use, preds)
        group_col, colors = self._group_colors(color_by, df, hoods, tods)

        fig, axes = plt.subplots(1, len(preds), figsize=(4.2 * len(preds), 4.8), sharey=True,
                                 squeeze=False, constrained_layout=True)
        for ax, col in zip(axes[0], preds):
            self._draw_xy(ax, df, col, "lst", group_col, colors, scatter, bins, n_bins, bin_strategy, min_bin_count)
            ax.set_xlabel(_label(col))
        axes[0][0].set_ylabel("Land surface temperature (°C)")

        handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c, ms=8, label=k) for k, c in colors.items()]
        if bins:
            handles.append(Line2D([0], [0], color="#333", marker="o", ms=5, lw=2,
                                  label=f"Binned mean ({n_bins} {bin_strategy} bins)"))
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
                   bbox_to_anchor=(0.5, 1.06))
        fig.suptitle(f"LST vs. predictors ({use}) - {self._title_suffix(hoods, tods)}",
                     fontsize=12, fontweight="bold", y=1.13)
        self._finish(fig, f"relationships_{use}")

    def plot_tree_vs_paving(self, hoods=None, x="percentage_verharding", y="crown_volume",
                            scatter=True, bins=True, n_bins=10):
        """Tree crown volume vs. paved area, coloured per neighbourhood, with binned means."""
        hoods = self._h(hoods)
        df = self.pooled(hoods, [x, y]).dropna()
        _, colors = self._group_colors("neighborhood", df, hoods, [])
        fig, ax = plt.subplots(figsize=(8, 5.5))
        self._draw_xy(ax, df, x, y, "neighborhood", colors, scatter, bins, n_bins, "uniform")
        ax.set_xlabel(_label(x))
        ax.set_ylabel(_label(y))
        ax.set_title(f"{_label(y)} vs. {_label(x)}", fontweight="bold")
        ax.legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor=c, ms=8, label=k)
                           for k, c in colors.items()], title="Neighbourhood", frameon=False)
        self._finish(fig, "tree_vs_paving")

    def correlation_table(self, hoods=None, x="percentage_verharding", y="crown_volume") -> pd.DataFrame:
        """Pearson & Spearman between x and y per neighbourhood (+ pooled row if more than one)."""
        from scipy import stats

        hoods = self._h(hoods)
        df = self.pooled(hoods, [x, y]).dropna()
        rows = []
        for name, d in [(h, df[df.neighborhood == h]) for h in hoods] + ([("ALL (pooled)", df)] if len(hoods) > 1 else []):
            if len(d) < 3:
                continue
            r, rp = stats.pearsonr(d[x], d[y])
            rho, sp = stats.spearmanr(d[x], d[y])
            rows.append(dict(neighborhood=name, n=len(d), pearson_r=r, pearson_p=rp, spearman_rho=rho, spearman_p=sp))
        out = pd.DataFrame(rows)
        print(f"\nCorrelation: {x} vs {y}")
        print(out.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        return out

    def plot_correlation_heatmap(self, hoods=None, tods=None, predictors=None, method="spearman"):
        """Correlation matrix of predictors and LST (mean over the selected times of day)."""
        hoods, tods = self._h(hoods), self._t(tods)
        preds = self._present(predictors or MODEL_PREDICTORS, hoods)
        df = self.pooled(hoods, preds)
        wide = pd.concat(
            [pd.DataFrame({t: _num(self.grids[h], f"LST_Mean_{t}") for t in tods}) for h in hoods], ignore_index=True)
        df = pd.concat([df.drop(columns="neighborhood"), wide.add_prefix("LST_")], axis=1).dropna()
        fig, ax = plt.subplots(figsize=(1.0 * df.shape[1] + 3, 1.0 * df.shape[1] + 2))
        sns.heatmap(df.corr(method=method), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        ax.set_title(f"{method.title()} correlation - {self._title_suffix(hoods, tods)}", fontweight="bold")
        self._finish(fig, "correlation_heatmap")

    # =========================================================================
    # MODELS (MLR + GAM)
    # =========================================================================
    def fit_models(self, hoods=None, tods=None, predictors=None, n_splines=20, lam_grid=None):
        """Fit MLR (statsmodels) and GAM (pygam) per time of day on the pooled selection.
        Results are stored in self.models and returned."""
        import statsmodels.api as sm
        from pygam import LinearGAM, s

        hoods, tods = self._h(hoods), self._t(tods)
        preds = self._present(predictors or MODEL_PREDICTORS, hoods)
        lam_grid = np.logspace(-3, 3, 20) if lam_grid is None else lam_grid
        self.models = {}
        self._model_meta = dict(hoods=hoods, predictors=preds)
        for tod in tods:
            target = f"LST_Mean_{tod}"
            df = self.pooled(hoods, preds + [target]).dropna()
            if len(df) < 10 * len(preds):
                warnings.warn(f"{tod}: only {len(df)} complete rows - skipping model.")
                continue
            X, y = df[preds].astype(float), df[target].astype(float)
            mlr = sm.OLS(y, sm.add_constant(X)).fit()
            terms = s(0, n_splines=n_splines)
            for i in range(1, X.shape[1]):
                terms = terms + s(i, n_splines=n_splines)
            gam = LinearGAM(terms).gridsearch(X.to_numpy(), y.to_numpy(), lam=lam_grid, progress=False)
            self.models[tod] = ModelResult(
                tod, target, X, y, mlr, gam,
                mlr_pred=mlr.predict(sm.add_constant(X)).to_numpy(), gam_pred=gam.predict(X.to_numpy()))
        return self.models

    def _need_models(self, **kw):
        if not self.models:
            self.fit_models(**kw)

    def model_report(self, hoods=None, tods=None, predictors=None, refit=True):
        """Prints & returns metrics, VIF, standardised MLR betas and GAM term importance."""
        from statsmodels.stats.outliers_influence import variance_inflation_factor
        import statsmodels.api as sm

        if refit or not self.models:
            self.fit_models(hoods, tods, predictors)
        preds = self._model_meta["predictors"]
        metrics, betas, imp = [], {}, {}
        for tod, m in self.models.items():
            metrics += [
                dict(time_of_day=tod, model="MLR", RMSE=_rmse(m.y, m.mlr_pred), R2=_r2(m.y, m.mlr_pred)),
                dict(time_of_day=tod, model="GAM", RMSE=_rmse(m.y, m.gam_pred), R2=_r2(m.y, m.gam_pred),
                     explained_deviance=m.gam.statistics_["pseudo_r2"]["explained_deviance"]),
            ]
            betas[tod] = m.mlr.params.drop("const") * m.X.std(ddof=1) / m.y.std(ddof=1)
            imp[tod] = pd.Series({c: m.gam.partial_dependence(term=i, X=m.X.to_numpy()).std() / m.y.std()
                                  for i, c in enumerate(preds)})
        first = next(iter(self.models.values()))
        Xc = sm.add_constant(first.X)
        vif = pd.Series([variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])], index=preds, name="VIF")
        out = dict(metrics=pd.DataFrame(metrics), vif=vif, std_betas=pd.DataFrame(betas), gam_importance=pd.DataFrame(imp))
        print(f"\nModels pooled over: {', '.join(self._model_meta['hoods'])}")
        for k, v in out.items():
            print(f"\n=== {k} ===")
            print(v.round(3).to_string() if hasattr(v, "to_string") else v)
        return out

    @staticmethod
    def _effect(m: ModelResult, i: int, col: str, n_grid=200):
        """Centred effect of predictor i on a grid, for GAM (with 95% CI) and MLR."""
        X = m.X
        x = X[col].to_numpy()
        c = m.gam.partial_dependence(term=i, X=X.to_numpy()).mean()
        grid = np.linspace(x.min(), x.max(), n_grid)
        XX = np.tile(X.mean().to_numpy(), (n_grid, 1))
        XX[:, i] = grid
        gam_grid, ci = m.gam.partial_dependence(term=i, X=XX, width=0.95)
        mlr_grid = m.mlr.params[col] * (grid - x.mean())
        off = m.y.mean()
        return grid, gam_grid - c + off, ci - c + off, mlr_grid + off

    def plot_effects(self, hoods=None, tods=None, predictors=None, overlay=True, show_ci=False,
                     show_points=True, max_points=15000):
        """Model effects on LST.
        overlay=True  -> one figure, one panel per predictor, colour = time of day (GAM solid, MLR dashed)
        overlay=False -> one figure per time of day with raw points, GAM (+CI) and MLR
        """
        self._need_models(hoods=hoods, tods=tods, predictors=predictors)
        preds = self._model_meta["predictors"]
        rng = np.random.default_rng(42)

        if overlay:
            fig, axes = plt.subplots(1, len(preds), figsize=(4.2 * len(preds), 5), sharey=True,
                                     squeeze=False, constrained_layout=True)
            for i, col in enumerate(preds):
                ax = axes[0][i]
                for tod, m in self.models.items():
                    color = TOD_COLORS[tod]
                    if show_points:
                        idx = rng.choice(len(m.X), min(len(m.X), max_points), replace=False)
                        ax.scatter(m.X[col].to_numpy()[idx], m.y.to_numpy()[idx], s=8, alpha=0.05,
                                   color=color, edgecolors="none")
                    g, gam_l, ci, mlr_l = self._effect(m, i, col)
                    if show_ci:
                        ax.fill_between(g, ci[:, 0], ci[:, 1], color=color, alpha=0.15)
                    ax.plot(g, gam_l, color=color, lw=2.6)
                    ax.plot(g, mlr_l, color=color, lw=2, ls="--")
                ax.set_title(f"Effect of {_label(col)}", fontsize=11, fontweight="bold")
                ax.set_xlabel(_label(col))
                ax.grid(alpha=0.25)
            axes[0][0].set_ylabel("LST (°C)")
            handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=TOD_COLORS[t], ms=8, label=t)
                       for t in self.models]
            handles += [Line2D([0], [0], color="#333", lw=2.4, label="GAM"),
                        Line2D([0], [0], color="#333", lw=2, ls="--", label="MLR")]
            fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 1.06))
            fig.suptitle(f"Time-of-day comparison: GAM vs. MLR - {', '.join(self._model_meta['hoods'])}",
                         fontsize=13, fontweight="bold", y=1.12)
            self._finish(fig, "effects_overlay")
            return

        for tod, m in self.models.items():
            fig, axes = plt.subplots(1, len(preds), figsize=(4.2 * len(preds), 4.6), sharey=True,
                                     squeeze=False, constrained_layout=True)
            for i, col in enumerate(preds):
                ax = axes[0][i]
                if show_points:
                    idx = rng.choice(len(m.X), min(len(m.X), max_points), replace=False)
                    ax.scatter(m.X[col].to_numpy()[idx], m.y.to_numpy()[idx], s=10, alpha=0.15, color="gray",
                               edgecolors="none", label="Measured")
                g, gam_l, ci, mlr_l = self._effect(m, i, col)
                if show_ci:
                    ax.fill_between(g, ci[:, 0], ci[:, 1], color="darkorange", alpha=0.25, label="GAM 95% CI")
                ax.plot(g, gam_l, color="darkorange", lw=2.5, label="GAM")
                ax.plot(g, mlr_l, color="crimson", lw=2, ls="--", label="MLR")
                ax.set_xlabel(_label(col))
                ax.grid(alpha=0.25)
            axes[0][0].set_ylabel("LST (°C)")
            axes[0][-1].legend(loc="upper right", frameon=False)
            fig.suptitle(f"Feature effects on LST - {tod} ({', '.join(self._model_meta['hoods'])})",
                         fontsize=13, fontweight="bold")
            self._finish(fig, f"effects_{tod}")


    # =========================================================================
    # TIME SERIES: SPAGHETTI PLOTS AND CLUSTERING  (single neighbourhood)
    # Follows Kuschnerus et al. (2021, ESurf 9, 89-103): demean each cell's series, cluster the
    # raw series with k-means / Ward agglomerative (Euclidean) or DBSCAN (correlation distance),
    # describe each cluster by its mean series (centroid) and map the labels.
    # =========================================================================
    def _one_hood(self, hood=None) -> str:
        if hood is None:
            hood = "Schildersbuurt" if "Schildersbuurt" in self.grids else self.hoods[0]
        h = self._h(hood)
        if len(h) != 1:
            raise ValueError("The time-series tools work on ONE neighbourhood at a time, e.g. hood='Schildersbuurt'.")
        return h[0]

    def time_series(self, hood=None, tods=None, min_valid=0.6, fill="interp", relative=False,
                    normalize="demean", verbose=True) -> TSData:
        """Build the cell x overpass matrix.

        tods       time-of-day blocks to include. Use ONE block for clustering: mixing day and night
                   overpasses puts the diurnal cycle in every series and it will dominate the clusters.
        min_valid  drop overpasses where fewer than this fraction of cells have data (clouds etc.)
        fill       "interp": linear interpolation in time for remaining gaps; "drop": keep only cells
                   with a complete series (what the paper does - neither distance handles gaps)
        relative   subtract the neighbourhood median of each overpass first. Removes the weather signal
                   all cells share (hot vs. cool day) so you see how cells differ from each other.
        normalize  "demean" (paper), "zscore" (== correlation distance; shape only, ignores amplitude), "none"
        """
        hood = self._one_hood(hood)
        g, tods = self.grids[hood], self._t(tods)
        cols = [c for c, tod in overpass_columns(g).items() if tod in tods]
        if not cols:
            raise ValueError(f"No overpass columns for {hood} / {tods}.")
        ts = pd.DataFrame({c: _num(g, c) for c in cols})
        ts.columns = pd.to_datetime([c[4:] for c in cols], errors="coerce")
        ts = ts.loc[:, ts.columns.notna()]
        ts = ts.loc[:, ~ts.columns.duplicated()].sort_index(axis=1)
        n_over, n_cells = ts.shape[1], len(ts)
        ts = ts.loc[:, (ts.notna().mean() >= min_valid).to_numpy()]
        if ts.shape[1] < 3:
            raise ValueError(f"Only {ts.shape[1]} overpasses with >= {min_valid:.0%} valid cells; lower min_valid.")
        n_kept = ts.shape[1]
        if relative:
            ts = ts.sub(ts.median(axis=0), axis=1)
        if fill == "interp":
            ts = ts.T.interpolate(method="time", limit_direction="both").T
        ts = ts.dropna()
        if ts.empty:
            raise ValueError("No cell has a usable time series; lower min_valid or use fill='interp'.")
        raw = ts
        if normalize == "demean":
            norm = raw.sub(raw.mean(axis=1), axis=0)
        elif normalize == "zscore":
            sd = raw.std(axis=1, ddof=0)
            raw = raw[sd > 1e-9]
            norm = raw.sub(raw.mean(axis=1), axis=0).div(sd[sd > 1e-9], axis=0)
        elif normalize == "none":
            norm = raw.copy()
        else:
            raise ValueError("normalize must be 'demean', 'zscore' or 'none'")
        if verbose:
            print(f"{hood} [{', '.join(tods)}]: {n_kept}/{n_over} overpasses kept (>= {min_valid:.0%} valid cells), "
                  f"{len(raw)}/{n_cells} cells with a usable series.")
        return TSData(raw, norm, hood, tods, relative, normalize)

    @staticmethod
    def _xcoords(times, x_mode):
        return np.arange(len(times)) if x_mode == "index" else mdates.date2num(times.to_pydatetime())

    @staticmethod
    def _style_time_axis(ax, times, x_mode):
        if x_mode == "date":
            loc = mdates.AutoDateLocator()
            ax.xaxis.set_major_locator(loc)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        else:  # equally spaced overpasses, labelled with their dates (good for irregular acquisitions)
            step = max(1, len(times) // 8)
            ticks = np.arange(0, len(times), step)
            ax.set_xticks(ticks)
            ax.set_xticklabels([times[i].strftime("%d %b %y") for i in ticks], rotation=45, ha="right")

    @staticmethod
    def _lines(ax, x, Y, color, alpha=0.15, lw=0.6):
        ax.add_collection(LineCollection([np.column_stack([x, y]) for y in Y], colors=color,
                                         alpha=alpha, linewidths=lw))
        ax.autoscale_view()

    def plot_spaghetti(self, hood=None, tods=None, n_lines=1000, color_by=None, relative=False,
                       normalize="demean", show_raw=True, x="date", min_valid=0.6, fill="interp",
                       band=(10, 90), seed=0):
        """Spaghetti plot: one thin line per grid cell, plus median and percentile band over cells.

        color_by  optional column (e.g. 'percentage_verharding', 'crown_volume') used to colour the
                  lines - if clusters exist you should see the colours separate into bundles.
        show_raw  left panel = series as measured, right panel = after `normalize`
        x         "date" (true time axis) or "index" (equally spaced overpasses, better for sparse dates)
        """
        d = self.time_series(hood, tods, min_valid, fill, relative, normalize)
        idx = d.raw.index
        rng = np.random.default_rng(seed)
        sel = rng.choice(len(idx), min(n_lines, len(idx)), replace=False)
        ylab = "LST relative to neighbourhood median (°C)" if relative else "LST (°C)"
        panels = []
        if show_raw or normalize == "none":
            panels.append(("As measured" + (" (relative)" if relative else ""), d.raw, ylab))
        if normalize != "none":
            nice = {"demean": "Demeaned (change pattern only)", "zscore": "Z-scored (shape only)"}[normalize]
            panels.append((nice, d.norm, "LST anomaly (°C)" if normalize == "demean" else "z-score"))

        if color_by:
            cv = _num(self.grids[d.hood], color_by).reindex(idx)
            lo, hi = float(cv.quantile(0.02)), float(cv.quantile(0.98))
            cnorm, cmap = Normalize(lo, hi), plt.get_cmap("viridis")
            line_colors, alpha = cmap(cnorm(cv.iloc[sel].fillna(lo).to_numpy())), 0.35
        else:
            line_colors, alpha = "#4a5568", 0.15

        times = d.raw.columns
        xv = self._xcoords(times, x)
        fig, axes = plt.subplots(1, len(panels), figsize=(7.5 * len(panels), 4.8), squeeze=False,
                                 constrained_layout=True)
        for ax, (title, frame, yl) in zip(axes[0], panels):
            Y = frame.to_numpy()
            self._lines(ax, xv, Y[sel], line_colors, alpha)
            lo_b, hi_b = np.percentile(Y, band, axis=0)
            ax.fill_between(xv, lo_b, hi_b, color="orange", alpha=0.3, zorder=3,
                            label=f"{band[0]}-{band[1]}th percentile of cells")
            ax.plot(xv, np.median(Y, axis=0), color="black", lw=2.2, marker="o", ms=3, zorder=4,
                    label="Median of cells")
            ax.set_title(title, fontweight="bold")
            ax.set_ylabel(yl)
            ax.grid(alpha=0.25)
            self._style_time_axis(ax, times, x)
        axes[0][0].legend(frameon=False, loc="upper left", fontsize=8.5)
        if color_by:
            sm = plt.cm.ScalarMappable(norm=cnorm, cmap=cmap)
            sm.set_array([])
            fig.colorbar(sm, ax=axes[0].tolist(), shrink=0.85, pad=0.02).set_label(_label(color_by))
        fig.suptitle(f"{d.hood}: LST of {len(sel)} of {len(idx)} cells | {', '.join(d.tods)}",
                     fontsize=13, fontweight="bold")
        self._finish(fig, f"spaghetti_{d.hood}")

    def cluster_series(self, hood=None, tods=None, method="kmeans", k=6, eps=0.05, min_samples=30,
                       relative=False, normalize="demean", min_valid=0.6, fill="interp",
                       random_state=0) -> ClusterResult:
        """Cluster the per-cell time series.

        method "kmeans"        k clusters, Euclidean distance (paper: k = 6 or 10)
               "agglomerative" Ward linkage, k clusters; deterministic, but O(n^2) memory
               "dbscan"        correlation distance, eps / min_samples (paper: 0.05 / 30); finds
                               outliers, leaves many cells as noise (-1), k is ignored
        Clusters are numbered by size (0 = largest). Prefer ONE time of day per call.
        """
        from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans

        d = self.time_series(hood, tods, min_valid, fill, relative, normalize)
        X = d.norm.to_numpy()
        method = method.lower()
        if method == "kmeans":
            lab = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state).fit_predict(X)
            params = dict(k=k)
        elif method in ("agglomerative", "agg", "ward"):
            if len(X) > 10000:
                warnings.warn(f"{len(X)} cells: agglomerative clustering may run out of memory (the paper hit this too).")
            lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
            method, params = "agglomerative", dict(k=k)
        elif method == "dbscan":
            lab = DBSCAN(eps=eps, min_samples=min_samples, metric="correlation").fit_predict(X)
            params = dict(eps=eps, min_samples=min_samples)
        else:
            raise ValueError("method must be 'kmeans', 'agglomerative' or 'dbscan'")

        s = pd.Series(lab, index=d.norm.index)
        order = s[s >= 0].value_counts().index
        remap = {old: new for new, old in enumerate(order)}
        remap[-1] = -1
        s = s.map(remap)
        res = ClusterResult(d, s, d.norm.groupby(s).mean(), method, params)
        n_cl = int((s >= 0).sum())
        print(f"{method} {params}: {s[s >= 0].nunique()} clusters, {n_cl / len(s):.1%} of cells clustered"
              + (f", {int((s < 0).sum())} noise" if (s < 0).any() else ""))
        return res

    def cluster_summary(self, res: ClusterResult, drivers=None) -> pd.DataFrame:
        """One row per cluster: size, mean LST, within-cluster spread, amplitude and mean driver values.
        spread    = mean over time of the std across cells of the cluster (lower = tighter bundle)
        amplitude = max - min of the centroid series"""
        g = self.grids[res.data.hood]
        drivers = [c for c in (drivers or default_cluster_drivers()) if c in g.columns]
        rows = []
        for c, idx in res.labels.groupby(res.labels).groups.items():
            sub = res.data.norm.loc[idx]
            row = dict(cluster="noise" if c < 0 else c, n_cells=len(idx),
                       pct_area=100 * len(idx) / len(res.labels),
                       mean_LST=float(res.data.raw.loc[idx].to_numpy().mean()),
                       spread=float(sub.std(axis=0).mean()),
                       amplitude=float(np.ptp(sub.mean(axis=0).to_numpy())))
            for col in drivers:
                row[col] = float(_num(g, col).loc[idx].mean())
            rows.append(row)
        out = pd.DataFrame(rows)
        out["_o"] = out["cluster"].map(lambda v: 10**6 if v == "noise" else v)
        out = out.sort_values("_o").drop(columns="_o").reset_index(drop=True)
        print(out.round(2).to_string(index=False))
        return out

    @staticmethod
    def _cluster_colors(n):
        pal = plt.get_cmap("tab10" if n <= 10 else "tab20")
        return {i: pal(i % pal.N) for i in range(n)}

    def plot_clusters(self, res: ClusterResult, x="date", max_lines=150, ncols=2, seed=0):
        """Left: map of the cluster labels. Right: one panel per cluster with its member series (thin)
        and the centroid (thick black), all on the same y-axis (as in Fig. 7 of the paper)."""
        d, rng = res.data, np.random.default_rng(seed)
        g = self.grids[d.hood]
        ids = sorted(c for c in res.centroids.index if c >= 0)
        panels = ids + ([-1] if (res.labels < 0).any() else [])
        colors = self._cluster_colors(max(len(ids), 1))
        noise_c, missing_c = "#9e9e9e", "#eeeeee"
        n = len(panels)
        ncols = min(ncols, n)
        nrows = math.ceil(n / ncols)

        fig = plt.figure(figsize=(6 + 4.6 * ncols, max(5.0, 2.7 * nrows) + 1.0), constrained_layout=True)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.55 * ncols + 0.5])
        ax_map = fig.add_subplot(gs[0])
        lab_full = res.labels.reindex(g.index)
        cell_colors = [missing_c if pd.isna(v) else (noise_c if v < 0 else colors[int(v)]) for v in lab_full]
        g.plot(ax=ax_map, color=cell_colors, linewidth=0)
        ax_map.set_aspect("equal")
        ax_map.set_axis_off()
        sizes = res.labels.value_counts()
        handles = [Patch(facecolor=colors[c], label=f"Cluster {c} ({100 * sizes[c] / len(res.labels):.0f}%)") for c in ids]
        if (res.labels < 0).any():
            handles.append(Patch(facecolor=noise_c, label=f"Noise ({100 * sizes[-1] / len(res.labels):.0f}%)"))
        handles.append(Patch(facecolor=missing_c, edgecolor="#ccc", label="No usable series"))
        ax_map.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False,
                      fontsize=8.5)
        ax_map.set_title(f"{d.hood}: cluster map", fontweight="bold")

        sub = gs[1].subgridspec(nrows, ncols)
        times = d.norm.columns
        xv = self._xcoords(times, x)
        first = None
        for i, c in enumerate(panels):
            ax = fig.add_subplot(sub[i // ncols, i % ncols], sharey=first)
            first = first or ax
            members = d.norm.index[res.labels.to_numpy() == c]
            pick = rng.choice(len(members), min(max_lines, len(members)), replace=False)
            col = noise_c if c < 0 else colors[c]
            self._lines(ax, xv, d.norm.loc[members[pick]].to_numpy(), col, alpha=0.25)
            ax.plot(xv, res.centroids.loc[c].to_numpy(), color="black", lw=2.2)
            ax.set_title(("Noise" if c < 0 else f"Cluster {c}") + f"  (n = {len(members)})", fontsize=10,
                         fontweight="bold", color="black")
            ax.grid(alpha=0.25)
            self._style_time_axis(ax, times, x)
            if i % ncols == 0:
                ax.set_ylabel({"demean": "LST anomaly (°C)", "zscore": "z-score", "none": "LST (°C)"}[d.normalize])
        fig.suptitle(f"{d.hood}: {res.method} {res.params} | {', '.join(d.tods)}"
                     + (" | relative to neighbourhood median" if d.relative else ""),
                     fontsize=13, fontweight="bold")
        self._finish(fig, f"clusters_{res.method}_{d.hood}")

    def plot_cluster_drivers(self, res: ClusterResult, drivers=None):
        """Boxplots of the spatial drivers per cluster - do the temporal clusters mean something physically?"""
        g = self.grids[res.data.hood]
        drivers = [c for c in (drivers or default_cluster_drivers()) if c in g.columns]
        ids = sorted(c for c in res.labels.unique() if c >= 0)
        order = ids + ([-1] if (res.labels < 0).any() else [])
        colors = self._cluster_colors(max(len(ids), 1))
        fig, axes = plt.subplots(1, len(drivers), figsize=(3.6 * len(drivers), 4.4), squeeze=False,
                                 constrained_layout=True)
        for ax, col in zip(axes[0], drivers):
            v = _num(g, col).reindex(res.labels.index)
            data = [v[res.labels == c].dropna().to_numpy() for c in order]
            bp = ax.boxplot(data, patch_artist=True, showfliers=False)
            for patch, c in zip(bp["boxes"], order):
                patch.set_facecolor("#9e9e9e" if c < 0 else colors[c])
                patch.set_alpha(0.8)
            for m in bp["medians"]:
                m.set_color("black")
            ax.set_xticks(range(1, len(order) + 1))
            ax.set_xticklabels(["noise" if c < 0 else str(c) for c in order])
            ax.set_xlabel("Cluster")
            ax.set_title(_label(col), fontsize=10, fontweight="bold")
            ax.grid(axis="y", alpha=0.25)
        fig.suptitle(f"{res.data.hood}: drivers per cluster ({res.method})", fontsize=13, fontweight="bold")
        self._finish(fig, f"cluster_drivers_{res.data.hood}")

    def plot_choose_k(self, hood=None, tods=None, ks=range(2, 13), sample=3000, relative=False,
                      normalize="demean", min_valid=0.6, fill="interp"):
        """Elbow (within-cluster sum of squares) and silhouette score for k-means.
        The paper found neither gives a clear answer - treat this as a guide, and compare k visually."""
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score

        d = self.time_series(hood, tods, min_valid, fill, relative, normalize)
        X, ks = d.norm.to_numpy(), list(ks)
        inertia, sil = [], []
        for k in ks:
            km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
            inertia.append(km.inertia_)
            sil.append(silhouette_score(X, km.labels_, sample_size=min(sample, len(X)), random_state=0))
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        axes[0].plot(ks, inertia, marker="o")
        axes[0].set_ylabel("Within-cluster sum of squares")
        axes[1].plot(ks, sil, marker="o", color="crimson")
        axes[1].set_ylabel("Silhouette score (higher = better separated)")
        for ax in axes:
            ax.set_xlabel("k")
            ax.grid(alpha=0.25)
        fig.suptitle(f"{d.hood}: choosing k ({', '.join(d.tods)})", fontsize=13, fontweight="bold")
        self._finish(fig, f"choose_k_{d.hood}")


# =============================================================================
# COMMAND LINE
# =============================================================================
def _one(study, hoods):
    return hoods[0] if len(hoods) == 1 else ("Schildersbuurt" if "Schildersbuurt" in study.grids else hoods[0])


def _cluster_cli(study, hood, tods):
    res = study.cluster_series(hood, tods)
    study.cluster_summary(res)
    study.plot_clusters(res)
    study.plot_cluster_drivers(res)


PLOTS = {
    "maps": lambda s, h, t: s.plot_lst_maps(h, t),
    "anomaly": lambda s, h, t: s.plot_anomaly_maps(h, t),
    "hotspots": lambda s, h, t: s.plot_hotspots(h, t),
    "drivers": lambda s, h, t: s.plot_driver_maps(h),
    "boxplot": lambda s, h, t: s.plot_lst_distributions(h, t),
    "relationships": lambda s, h, t: s.plot_relationships(h, t),
    "tree_vs_paving": lambda s, h, t: (s.plot_tree_vs_paving(h), s.correlation_table(h)),
    "heatmap": lambda s, h, t: s.plot_correlation_heatmap(h, t),
    "models": lambda s, h, t: (s.model_report(h, t), s.plot_effects(h, t, overlay=True)),
    # time-series tools work on ONE neighbourhood (Schildersbuurt unless exactly one is selected)
    "spaghetti": lambda s, h, t: s.plot_spaghetti(_one(s, h), t[:1]),
    "choose_k": lambda s, h, t: s.plot_choose_k(_one(s, h), t[:1]),
    "clusters": lambda s, h, t: _cluster_cli(s, _one(s, h), t[:1]),
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hoods", nargs="+", default=["all"], help="neighbourhood names or 'all'")
    p.add_argument("--tods", nargs="+", default=["all"], help="Morning Afternoon Evening Night or 'all'")
    p.add_argument("--plots", nargs="+", default=["maps", "relationships"], choices=list(PLOTS) + ["all"])
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--save", default=None, help="folder to save PNGs in")
    p.add_argument("--no-show", action="store_true", help="don't open windows (use with --save)")
    p.add_argument("--list", action="store_true", help="list neighbourhoods / plots and exit")
    a = p.parse_args(argv)

    if a.list:
        print("Neighbourhoods:", ", ".join(NEIGHBORHOOD_FILES))
        print("Times of day:  ", ", ".join(TIME_OF_DAY_ORDER))
        print("Plots:         ", ", ".join(PLOTS))
        return
    study = Study.from_files(a.data_dir, save_dir=a.save, show=not a.no_show)
    hoods, tods = study._h(a.hoods), study._t(a.tods)
    for name in (PLOTS if "all" in a.plots else a.plots):
        print(f"-> {name}")
        PLOTS[name](study, hoods, tods)


if __name__ == "__main__":
    main()
