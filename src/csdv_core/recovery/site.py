"""csdv_core.recovery.site: the setting of a patch, from maps that change slowly.

The Site Context tab of the disturbance protocol asks for terrain, soil,
climate, land cover and the distance to streams, roads and other land uses,
once per patch. None of it needs a height model. The functions here take
arrays and geometries that a caller has read and return one value per patch.

Three kinds of summary cover the tab:

* **Over the pixels of a patch** (:func:`zonal_mean`, :func:`zonal_majority`,
  :func:`zonal_share`, :func:`zonal_counts`). A pixel belongs to a patch when
  its centre lies inside. A patch that holds no pixel centre, as happens on a
  coarse grid, takes the pixel under a point inside it.
* **Distance from the edge of a patch** to mapped lines or polygons
  (:func:`nearest_distance`) or to the nearest pixel of some classes
  (:func:`distance_to_mask`).
* **Around a patch** (:func:`ring_share`): the share of a mask in a ring.

Soil map units are a fourth case (:func:`soil_summary`): the pixels of a patch
are counted by map unit and joined to a table of map unit properties.

Inputs: geometries in the CRS of the array's transform, arrays in memory.
Outputs: NumPy arrays or DataFrames with one entry per geometry. No file is
read or written here.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "distance_to_mask",
    "nearest_distance",
    "patch_pixels",
    "ring_share",
    "soil_summary",
    "zonal_counts",
    "zonal_majority",
    "zonal_mean",
    "zonal_share",
]


def patch_pixels(
    geom: Any, transform: Any, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Rows and columns of the pixels of a grid that belong to a geometry.

    Args:
        geom: A polygon in the CRS of ``transform``.
        transform: Affine transform of the grid.
        shape: ``(rows, columns)`` of the grid.

    Returns:
        ``(rows, cols)`` of the pixels whose centre lies inside the geometry.
        Where there is none, the one pixel under a point inside the geometry.
        Both are empty when the geometry lies off the grid.
    """
    from rasterio.features import geometry_mask
    from rasterio.windows import Window, from_bounds
    from rasterio.windows import transform as window_transform

    empty = np.zeros(0, dtype=np.int64)
    window = from_bounds(*geom.bounds, transform=transform)
    row0 = max(int(np.floor(window.row_off)), 0)
    col0 = max(int(np.floor(window.col_off)), 0)
    row1 = min(int(np.ceil(window.row_off + window.height)), shape[0])
    col1 = min(int(np.ceil(window.col_off + window.width)), shape[1])
    if row1 > row0 and col1 > col0:
        inside = geometry_mask(
            [geom],
            out_shape=(row1 - row0, col1 - col0),
            transform=window_transform(
                Window(col0, row0, col1 - col0, row1 - row0), transform
            ),
            invert=True,
        )
        rows, cols = np.nonzero(inside)
        if rows.size:
            return rows + row0, cols + col0
    point = geom.representative_point()
    col, row = ~transform * (point.x, point.y)
    row, col = int(np.floor(row)), int(np.floor(col))
    if 0 <= row < shape[0] and 0 <= col < shape[1]:
        return np.array([row]), np.array([col])
    return empty, empty


def zonal_mean(geoms: Iterable[Any], array: np.ndarray, transform: Any) -> np.ndarray:
    """Mean of an array over the pixels of each geometry.

    Args:
        geoms: Polygons in the CRS of ``transform``.
        array: 2-D array, NaN where there is no value.
        transform: Affine transform of the array.

    Returns:
        float64 array, NaN where a geometry has no pixel with a value.
    """
    out = []
    for geom in geoms:
        rows, cols = patch_pixels(geom, transform, array.shape)
        values = array[rows, cols].astype(float)
        values = values[np.isfinite(values)]
        out.append(float(values.mean()) if values.size else float("nan"))
    return np.asarray(out, dtype=float)


def zonal_counts(
    geom: Any, array: np.ndarray, transform: Any, *, nodata: int | None = None
) -> dict[int, int]:
    """Pixels of a geometry by the integer code they hold.

    Args:
        geom: A polygon in the CRS of ``transform``.
        array: 2-D integer array of codes.
        transform: Affine transform of the array.
        nodata: Code that is not counted.

    Returns:
        Code to pixel count, empty when the geometry has no counted pixel.
    """
    rows, cols = patch_pixels(geom, transform, array.shape)
    codes, counts = np.unique(array[rows, cols], return_counts=True)
    return {
        int(code): int(count)
        for code, count in zip(codes, counts, strict=True)
        if nodata is None or int(code) != nodata
    }


def zonal_majority(
    geoms: Iterable[Any],
    array: np.ndarray,
    transform: Any,
    *,
    nodata: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The most frequent code in each geometry, and its share.

    Args:
        geoms: Polygons in the CRS of ``transform``.
        array: 2-D integer array of codes.
        transform: Affine transform of the array.
        nodata: Code that is not counted.

    Returns:
        ``(code, share)``. The code is -1 and the share NaN where a geometry
        has no counted pixel. Of two codes with the same count the lower wins.
    """
    codes, shares = [], []
    for geom in geoms:
        counts = zonal_counts(geom, array, transform, nodata=nodata)
        if not counts:
            codes.append(-1)
            shares.append(float("nan"))
            continue
        top = min(counts, key=lambda code: (-counts[code], code))
        codes.append(top)
        shares.append(counts[top] / sum(counts.values()))
    return np.asarray(codes, dtype=np.int64), np.asarray(shares, dtype=float)


def zonal_share(geoms: Iterable[Any], mask: np.ndarray, transform: Any) -> np.ndarray:
    """Share of the pixels of each geometry that a boolean mask marks.

    Returns:
        float64 array, NaN where a geometry lies off the grid.
    """
    out = []
    for geom in geoms:
        rows, cols = patch_pixels(geom, transform, mask.shape)
        out.append(float(mask[rows, cols].mean()) if rows.size else float("nan"))
    return np.asarray(out, dtype=float)


def nearest_distance(geoms: Sequence[Any], targets: Sequence[Any]) -> np.ndarray:
    """Shortest distance from each geometry to the nearest of some targets.

    Args:
        geoms: Geometries in a projected CRS.
        targets: Lines, polygons or points in the same CRS.

    Returns:
        Distance in the units of the CRS, zero where they intersect and NaN
        when there is no target.
    """
    import shapely

    geoms = np.asarray(list(geoms), dtype=object)
    out = np.full(len(geoms), np.nan)
    targets = np.asarray(list(targets), dtype=object)
    if len(targets) == 0 or len(geoms) == 0:
        return out
    tree = shapely.STRtree(targets)
    (index, _), distance = tree.query_nearest(
        geoms, return_distance=True, all_matches=False
    )
    out[index] = distance
    return out


def distance_to_mask(
    geoms: Iterable[Any], mask: np.ndarray, transform: Any
) -> np.ndarray:
    """Distance from each geometry to the nearest marked pixel of a grid.

    The distance is measured between pixel centres, from the pixels of the
    geometry, so it is exact to about one pixel. Zero where the geometry
    holds a marked pixel.

    Args:
        geoms: Polygons in the CRS of ``transform``.
        mask: Boolean array of the target pixels.
        transform: Affine transform of the array, square pixels.

    Returns:
        Distance in the units of the CRS. NaN where the mask is empty or a
        geometry lies off the grid.
    """
    from scipy.ndimage import distance_transform_edt

    geoms = list(geoms)
    if not mask.any():
        return np.full(len(geoms), np.nan)
    field = distance_transform_edt(~mask) * abs(transform.a)
    out = []
    for geom in geoms:
        rows, cols = patch_pixels(geom, transform, mask.shape)
        out.append(float(field[rows, cols].min()) if rows.size else float("nan"))
    return np.asarray(out, dtype=float)


def ring_share(
    geoms: Iterable[Any],
    mask: np.ndarray,
    transform: Any,
    *,
    ring_m: float,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    """Share of a mask in the ring of a given width around each geometry.

    Args:
        geoms: Polygons in the CRS of ``transform``.
        mask: Boolean array, such as forest.
        transform: Affine transform of the array.
        ring_m: Width of the ring outside the geometry.
        valid: Pixels that count. Default: all.

    Returns:
        float64 array, NaN where the ring holds no counted pixel.
    """
    out = []
    for geom in geoms:
        ring = geom.buffer(ring_m).difference(geom)
        rows, cols = patch_pixels(ring, transform, mask.shape)
        if valid is not None and rows.size:
            keep = valid[rows, cols]
            rows, cols = rows[keep], cols[keep]
        out.append(float(mask[rows, cols].mean()) if rows.size else float("nan"))
    return np.asarray(out, dtype=float)


def soil_summary(
    geoms: Iterable[Any],
    mukey: np.ndarray,
    transform: Any,
    units: Any,
    *,
    nodata: int = 0,
) -> Any:
    """Soil properties of each geometry from a grid of soil map units.

    Args:
        geoms: Polygons in the CRS of ``transform``.
        mukey: 2-D integer array of map unit keys.
        transform: Affine transform of the array.
        units: DataFrame indexed by map unit key with ``drainage_class`` and
            ``parent_material`` (text), ``awc_cm`` (available water capacity
            of the profile) and ``hydric_pct`` (percent of the map unit that
            is hydric soil). Keys of the grid that it lacks count as unknown.
        nodata: Key of pixels without a map unit.

    Returns:
        DataFrame, one row per geometry: ``soil_drainage_class`` and
        ``parent_material`` (the class with the largest area), ``awc_cm``
        (area-weighted mean over the map units that have a value),
        ``hydric_frac`` (area-weighted share) and ``soil_known_frac`` (share
        of the geometry's pixels whose map unit is in ``units``).
    """
    import pandas as pd

    rows = []
    for geom in geoms:
        counts = zonal_counts(geom, mukey, transform, nodata=nodata)
        row: dict[str, Any] = {
            "soil_drainage_class": None,
            "parent_material": None,
            "awc_cm": float("nan"),
            "hydric_frac": float("nan"),
            "soil_known_frac": float("nan"),
        }
        if counts:
            area = pd.Series(counts, dtype=float)
            known = units.reindex(area.index)
            has = known.notna().any(axis=1).to_numpy()
            row["soil_known_frac"] = float(area[has].sum() / area.sum())
            for column in ("drainage_class", "parent_material"):
                by_class = area.groupby(known[column].to_numpy(), dropna=True).sum()
                if len(by_class):
                    top = by_class.sort_index().idxmax()
                    name = column if column == "parent_material" else "soil_" + column
                    row[name] = str(top)
            for column, name, scale in (
                ("awc_cm", "awc_cm", 1.0),
                ("hydric_pct", "hydric_frac", 0.01),
            ):
                values = pd.to_numeric(known[column], errors="coerce").to_numpy()
                ok = np.isfinite(values)
                if ok.any():
                    weights = area.to_numpy()[ok]
                    row[name] = float(
                        np.sum(values[ok] * weights) / weights.sum() * scale
                    )
        rows.append(row)
    return pd.DataFrame(rows)
