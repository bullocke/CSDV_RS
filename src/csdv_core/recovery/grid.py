"""csdv_core.recovery.grid: the cells of a unit that its patches need.

Height models are kept per unit and year as one raster on the 0.6 m lattice
of the unit's UTM zone, cut into cells of 512 pixels (307.2 m), the block
size of the archive's tiles. Only the
cells within :data:`HALO_M` of a patch hold data. The rest of the raster is
never read from the archive and takes no space on disk (a sparse GeoTIFF
whose blocks are the cells).

Inputs: patch polygons in any CRS. Outputs: a :class:`UnitGrid` with the
cells to fetch, and windows of the unit's rasters for a box.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "CELL_M",
    "CELL_PX",
    "GSD",
    "HALO_M",
    "UnitGrid",
    "box_window",
    "unit_grid",
]

#: Pixel size of the height models, metres.
GSD = 0.6
#: Cell side in pixels, the block size of a unit's rasters and of the archive's
#: tiles. Smaller cells would not lower the bytes read, since a read takes
#: whole blocks of the source.
CELL_PX = 512
#: Cell side in metres.
CELL_M = CELL_PX * GSD
#: Ground around a patch that is fetched with it: the halo crown segmentation
#: needs (37.8 m under the default parameters) and the ring that gives the
#: reference of unchanged forest.
HALO_M = 60.0

Bounds = tuple[float, float, float, float]


@dataclass(frozen=True)
class UnitGrid:
    """The raster grid of one unit and the cells that hold data.

    Attributes:
        unit: Unit ID.
        epsg: EPSG code of the unit's NAD83 UTM zone.
        col0: Lattice column of the westernmost cell.
        row1: Lattice row above the northernmost cell (rows count north).
        n_cols: Cells across.
        n_rows: Cells down.
        cells: ``(col, row)`` lattice indices of the cells to fetch.
        patch_cells: The subset that a patch polygon itself touches, the cells
            crowns are segmented in.
    """

    unit: str
    epsg: int
    col0: int
    row1: int
    n_cols: int
    n_rows: int
    cells: tuple[tuple[int, int], ...]
    patch_cells: tuple[tuple[int, int], ...]

    @property
    def width(self) -> int:
        """Raster width in pixels."""
        return self.n_cols * CELL_PX

    @property
    def height(self) -> int:
        """Raster height in pixels."""
        return self.n_rows * CELL_PX

    @property
    def transform(self) -> Any:
        """Affine transform of the unit's rasters."""
        from affine import Affine

        return Affine(GSD, 0.0, self.col0 * CELL_M, 0.0, -GSD, self.row1 * CELL_M)

    def cell_bounds(self, cell: tuple[int, int]) -> Bounds:
        """``(west, south, east, north)`` of a cell in metres."""
        col, row = cell
        return (col * CELL_M, row * CELL_M, (col + 1) * CELL_M, (row + 1) * CELL_M)

    def cell_offset(self, cell: tuple[int, int]) -> tuple[int, int]:
        """``(row_off, col_off)`` of a cell's first pixel in the raster."""
        col, row = cell
        return ((self.row1 - 1 - row) * CELL_PX, (col - self.col0) * CELL_PX)

    @property
    def fetched_ha(self) -> float:
        """Area of the cells to fetch, hectares."""
        return len(self.cells) * CELL_M * CELL_M / 1e4


def _cells_of(geometries: Any) -> set[tuple[int, int]]:
    """Lattice cells that each geometry intersects."""
    from shapely.geometry import box

    out: set[tuple[int, int]] = set()
    for geom in geometries:
        if geom is None or geom.is_empty:
            continue
        west, south, east, north = geom.bounds
        for col in range(math.floor(west / CELL_M), math.floor(east / CELL_M) + 1):
            for row in range(
                math.floor(south / CELL_M), math.floor(north / CELL_M) + 1
            ):
                cell = box(
                    col * CELL_M, row * CELL_M, (col + 1) * CELL_M, (row + 1) * CELL_M
                )
                if geom.intersects(cell):
                    out.add((col, row))
    return out


def unit_grid(
    unit: str, patches: Any, epsg: int, *, halo_m: float = HALO_M
) -> UnitGrid:
    """The grid of a unit from its patches.

    Args:
        unit: Unit ID.
        patches: GeoDataFrame of the unit's patches, any CRS.
        epsg: EPSG code of the unit's UTM zone.
        halo_m: Ground around each patch that is fetched with it, metres.

    Returns:
        The grid. Its extent is the box of the cells to fetch.

    Raises:
        ValueError: If ``patches`` is empty.
    """
    if len(patches) == 0:
        raise ValueError(f"Unit {unit} has no patches")
    geoms = patches.geometry.to_crs(epsg)
    patch_cells = _cells_of(geoms)
    cells = _cells_of(geoms.buffer(halo_m))
    cols = [c for c, _ in cells]
    rows = [r for _, r in cells]
    grid = UnitGrid(
        unit=unit,
        epsg=epsg,
        col0=min(cols),
        row1=max(rows) + 1,
        n_cols=max(cols) - min(cols) + 1,
        n_rows=max(rows) - min(rows) + 1,
        cells=tuple(sorted(cells)),
        patch_cells=tuple(sorted(patch_cells)),
    )
    logger.info(
        "Unit %s: %d patches, %d cells to fetch (%.0f ha), %d with a patch",
        unit,
        len(patches),
        len(grid.cells),
        grid.fetched_ha,
        len(grid.patch_cells),
    )
    return grid


def box_window(
    grid: UnitGrid, bounds: Bounds, *, pad_px: int = 0
) -> tuple[int, int, int, int]:
    """Pixel window of a box in a unit's rasters, clipped to the raster.

    Args:
        grid: The unit's grid.
        bounds: ``(west, south, east, north)`` in metres.
        pad_px: Pixels added on every side before clipping.

    Returns:
        ``(row0, col0, row1, col1)``, half-open.
    """
    west, south, east, north = bounds
    x0 = grid.col0 * CELL_M
    y1 = grid.row1 * CELL_M
    # A bound on the lattice must not gain a pixel from floating point.
    eps = 1e-6
    col_a = math.floor((west - x0) / GSD + eps) - pad_px
    col_b = math.ceil((east - x0) / GSD - eps) + pad_px
    row_a = math.floor((y1 - north) / GSD + eps) - pad_px
    row_b = math.ceil((y1 - south) / GSD - eps) + pad_px
    return (
        int(np.clip(row_a, 0, grid.height)),
        int(np.clip(col_a, 0, grid.width)),
        int(np.clip(row_b, 0, grid.height)),
        int(np.clip(col_b, 0, grid.width)),
    )
