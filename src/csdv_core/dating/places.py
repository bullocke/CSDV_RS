"""csdv_core.dating.places: what is measured in a unit, and where.

A unit has a grid of 10 m cells in its UTM zone (NDVI) and one of 20 m over it
(NBR, cloud mask, forest). Three things lie on it: the patches of the unit, the
stable forest (forest in every mapped year and never near a patch of any
interval), and the controls, outlines of real patches moved onto stable forest.
The controls tell how noisy each scene is, and how often the method finds a
loss where the map shows none.

Inputs: the patch layer and the unit's ``forest.tif`` (one band per mapped
year, 1 is forest). Outputs: a frame of places and sparse matrices that sum a
raster over every place.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from csdv_core.config import load_dating

logger = logging.getLogger(__name__)

__all__ = [
    "PlaceGrid",
    "control_places",
    "load_patches",
    "make_grid",
    "place_matrices",
    "stable_forest",
]

#: The grid reaches this far past the forest raster, for patches on the edge.
MARGIN_M = 600


@dataclass(frozen=True)
class PlaceGrid:
    """The 10 m grid of a unit, with an even number of rows and columns."""

    epsg: int
    x0: int
    y1: int
    width: int
    height: int

    def affine(self, scale: int) -> Any:
        """Transform of the grid at 10 or 20 m."""
        from rasterio import Affine

        return Affine(scale, 0, self.x0, 0, -scale, self.y1)

    def shape(self, scale: int) -> tuple[int, int]:
        """Rows and columns at 10 or 20 m."""
        return self.height * 10 // scale, self.width * 10 // scale

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """West, south, east, north in metres."""
        return (
            self.x0,
            self.y1 - 10 * self.height,
            self.x0 + 10 * self.width,
            self.y1,
        )

    def lonlat(self) -> tuple[float, float, float, float]:
        """The same box in degrees."""
        from rasterio.warp import transform_bounds

        return transform_bounds(f"EPSG:{self.epsg}", "EPSG:4326", *self.bounds)


def make_grid(forest_path: Path | str) -> PlaceGrid:
    """Grid of the unit that a forest raster covers."""
    import rasterio
    from rasterio.warp import transform_bounds

    with rasterio.open(forest_path) as src:
        west, _, east, _ = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
        epsg = 32601 + int(((west + east) / 2 + 180) // 6)
        b = transform_bounds(src.crs, f"EPSG:{epsg}", *src.bounds)
    x0, y0 = (20 * int((v - MARGIN_M) // 20) for v in b[:2])
    x1, y1 = (20 * int((v + MARGIN_M) // 20 + 1) for v in b[2:])
    return PlaceGrid(epsg, x0, y1, (x1 - x0) // 10, (y1 - y0) // 10)


def load_patches(layer_path: Path | str, grid: PlaceGrid) -> Any:
    """Patches of every interval that touch the grid, in its CRS."""
    import pyogrio
    from rasterio.warp import transform_bounds

    crs = pyogrio.read_info(layer_path)["crs"]
    box = transform_bounds(f"EPSG:{grid.epsg}", crs, *grid.bounds)
    keep = ["patch_id", "unit", "interval", "date_a", "date_b", "area_ha"]
    frame = pyogrio.read_dataframe(layer_path, bbox=box, columns=keep)
    for name in ("date_a", "date_b"):
        frame[name] = frame[name].astype(str).str[:10]
    return frame.to_crs(grid.epsg).reset_index(drop=True)


def stable_forest(forest_path: Path | str, patches: Any, grid: PlaceGrid) -> np.ndarray:
    """Forest in every mapped year and never near a patch, at 20 m."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import rasterize
    from rasterio.warp import reproject
    from scipy.ndimage import binary_dilation

    shape, to = grid.shape(20), grid.affine(20)
    out = np.ones(shape, bool)
    with rasterio.open(forest_path) as src:
        for band in range(1, src.count + 1):
            part = np.full(shape, 255, "uint8")
            reproject(
                rasterio.band(src, band),
                part,
                dst_transform=to,
                dst_crs=f"EPSG:{grid.epsg}",
                src_nodata=255,
                dst_nodata=255,
                resampling=Resampling.nearest,
            )
            out &= part == 1
    if len(patches):
        flagged = rasterize(
            patches.geometry, shape, transform=to, all_touched=True
        ).astype(bool)
        out &= ~binary_dilation(flagged, iterations=2)
    return out


def control_places(own: Any, forest: np.ndarray, grid: PlaceGrid) -> Any:
    """Outlines of the unit's patches moved onto stable forest, with their dates.

    Returns:
        Frame with the columns of the patches. ``patch_id`` is ``control_000``
        and on. Fewer than asked for where the forest has no room.
    """
    import geopandas as gpd
    from rasterio.features import rasterize
    from shapely.affinity import translate

    cfg = load_dating().places
    rng, to, rows = np.random.default_rng(cfg.seed), grid.affine(20), []
    spots, small = np.argwhere(forest), own[own.area_ha < cfg.control_max_ha]
    if not len(spots) or not len(small):
        return own.iloc[:0].copy()
    for _ in range(cfg.controls * 30):
        row = small.iloc[rng.integers(len(small))]
        r, c = spots[rng.integers(len(spots))]
        x, y = to * (c + 0.5, r + 0.5)
        middle = row.geometry.centroid
        shape = translate(row.geometry, x - middle.x, y - middle.y)
        x0, y0, x1, y1 = shape.bounds
        c0, r0 = (int(v) for v in ~to * (x0, y1))
        c1, r1 = (int(v) + 1 for v in ~to * (x1, y0))
        if min(c0, r0) < 0 or r1 > forest.shape[0] or c1 > forest.shape[1]:
            continue
        inside = rasterize(
            [shape],
            (r1 - r0, c1 - c0),
            transform=to * to.translation(c0, r0),
            all_touched=True,
        ).astype(bool)
        if forest[r0:r1, c0:c1][inside].mean() > 0.95:
            rows.append(
                row.to_dict()
                | {"patch_id": f"control_{len(rows):03d}", "geometry": shape}
            )
        if len(rows) == cfg.controls:
            break
    if not rows:
        return own.iloc[:0].copy()
    return gpd.GeoDataFrame(rows, crs=own.crs)


def place_matrices(shapes: Any, forest: np.ndarray, grid: PlaceGrid) -> dict[str, Any]:
    """Sparse matrices, places by cells: patch at 10 and 20 m, ring at 20 m.

    The ring is the stable forest beside the patch. In farmland there may be
    none within reach, and the nearest stable forest takes its place.
    """
    from rasterio.features import rasterize
    from scipy import sparse
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree

    cfg = load_dating().places
    wood = np.argwhere(forest)
    if not len(wood):
        raise ValueError("No stable forest in the unit, so no patch can be compared")
    tree = cKDTree((wood + 0.5) * 20)
    found: dict[str, tuple[list, list]] = {k: ([], []) for k in ("p10", "p20", "ring")}

    def add(key: str, i: int, flat: np.ndarray) -> None:
        found[key][0].append(np.full(len(flat), i))
        found[key][1].append(flat)

    for i, s in enumerate(shapes):
        x0, y0, x1, y1 = s.bounds
        for key, scale, pad in (("p10", 10, 0), ("p20", 20, cfg.ring_far_m)):
            rows, cols = grid.shape(scale)
            c0 = max(int((x0 - pad - grid.x0) // scale), 0)
            c1 = min(int((x1 + pad - grid.x0) // scale) + 1, cols)
            r0 = max(int((grid.y1 - y1 - pad) // scale), 0)
            r1 = min(int((grid.y1 - y0 + pad) // scale) + 1, rows)
            if c1 <= c0 or r1 <= r0:
                continue
            at, size = grid.affine(scale), (r1 - r0, c1 - c0)
            at = at * at.translation(c0, r0)
            mask = rasterize([s], size, transform=at).astype(bool)
            if mask.sum() < 4:
                mask = rasterize([s], size, transform=at, all_touched=True).astype(bool)
            r, c = np.nonzero(mask)
            add(key, i, (r + r0) * cols + c + c0)
            if key == "p10":
                continue
            away = distance_transform_edt(~mask) * 20
            near = forest[r0:r1, c0:c1] & (away > cfg.gap_m)
            ring = near & (away <= cfg.ring_m)
            if max(ring.sum(), near.sum()) >= cfg.ring_min_cells:
                r, c = np.nonzero(ring if ring.sum() >= cfg.ring_min_cells else near)
                add("ring", i, (r + r0) * cols + c + c0)
                continue
            centre = (grid.y1 - (y0 + y1) / 2, (x0 + x1) / 2 - grid.x0)
            _, nearest = tree.query(centre, k=min(600, len(wood)))
            r, c = wood[np.atleast_1d(nearest)].T
            inside = (r >= r0) & (r < r1) & (c >= c0) & (c < c1)
            good = np.ones(len(r), bool)
            good[inside] = away[r[inside] - r0, c[inside] - c0] > cfg.gap_m
            add("ring", i, (r[good] * cols + c[good])[: 2 * cfg.ring_min_cells])
    out = {}
    for key, (i, j) in found.items():
        rows, cols = grid.shape(10 if key == "p10" else 20)
        i = np.concatenate(i) if i else np.empty(0, int)
        j = np.concatenate(j) if j else np.empty(0, int)
        out[key] = sparse.csr_matrix(
            (np.ones(len(i), "float32"), (i, j)), shape=(len(shapes), rows * cols)
        )
    return out
