"""csdv_core.recovery.fetch: height models of a unit's cells, read from the archive.

For every archive year of a unit, the cells of its :class:`~.grid.UnitGrid`
are read as windows of the public height models
(:func:`csdv_core.download.naip_chm.paste_window`, which warps each tile
onto the unit's 0.6 m lattice) and written into one sparse GeoTIFF,
``<store>/<unit>/chm_<year>.tif`` (uint16 centimetres, 65535 without data,
blocks of one cell). A table beside it, ``chm_<year>.cells.csv``, names the
tile each cell came from, with its image date.

A store holds the cells of one patch layer. A layer of another model on the
same quads needs a store of its own, because its cells and the extent of its
rasters differ (:func:`matches_grid`). Cells that both layers need are copied
from the other store and not read again (``reuse``).

This is the only step that needs the internet. On CHPC it runs on the data
transfer partition. Reads are sequential, over one connection, and carry a
User-Agent that names the project.

Inputs: a grid and the unit's box in degrees. Outputs: the year rasters, the
cell tables and a :class:`YearFetch` per year.
"""

from __future__ import annotations

import csv
import logging
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from csdv_core.download.naip_chm import (
    NODATA,
    SCALE,
    ChmItem,
    items_by_year,
    paste_window,
    search_chm_items,
)
from csdv_core.recovery.grid import CELL_M, CELL_PX, GSD, UnitGrid

logger = logging.getLogger(__name__)

__all__ = [
    "USER_AGENT",
    "YearFetch",
    "cell_table",
    "fetch_unit",
    "fetch_year",
    "matches_grid",
    "read_heights",
    "year_path",
    "years_on_disk",
]

#: Sent with every read, so the archive's operators can tell whose it is.
USER_AGENT = "csdv-recovery (forest disturbance research, window reads)"
CELL_COLUMNS = [
    "col",
    "row",
    "item_id",
    "date",
    "source_gsd",
    "model",
    "n_valid",
    "n_sources",
]


@dataclass(frozen=True)
class YearFetch:
    """What one year of a unit cost to fetch.

    Attributes:
        year: NAIP program year.
        path: The year's raster.
        cells: Cells asked for.
        cells_with_data: Cells in which a tile held heights.
        seconds: Wall time of the reads, 0 when the raster was on disk.
        file_bytes: Size of the raster on disk.
        skipped: True when the raster was already on disk.
        cells_reused: Cells copied from another store and not read.
    """

    year: int
    path: Path
    cells: int
    cells_with_data: int
    seconds: float
    file_bytes: int
    skipped: bool = False
    cells_reused: int = 0


def year_path(store: Path | str, unit: str, year: int) -> Path:
    """Path of a unit's height raster of one year."""
    return Path(store) / unit / f"chm_{int(year)}.tif"


def years_on_disk(store: Path | str, unit: str) -> list[int]:
    """Years of a unit that have a raster, in order."""
    folder = Path(store) / unit
    return sorted(int(p.stem.split("_")[1]) for p in folder.glob("chm_[0-9]*.tif"))


def cell_table(store: Path | str, unit: str, year: int) -> Any:
    """The cell table of a unit and year as a DataFrame."""
    import pandas as pd

    return pd.read_csv(year_path(store, unit, year).with_suffix(".cells.csv"))


def matches_grid(
    store: Path | str, grid: UnitGrid, year: int, *, need_cells: bool = True
) -> bool:
    """Whether a raster on disk was made for this grid.

    Windows are computed from the grid, so a raster with another origin would
    be read in the wrong place, and a cell that was not fetched reads as a
    cell without data. Neither gives an error by itself.

    Args:
        store: Folder of the unit rasters.
        grid: The unit's grid, from the patches at hand.
        year: NAIP program year.
        need_cells: Ask for every cell of the grid, not only for its extent.
    """
    import rasterio

    with rasterio.open(year_path(store, grid.unit, year)) as src:
        same = (
            (src.width, src.height) == (grid.width, grid.height)
            and src.transform.almost_equals(grid.transform, precision=1e-3)
            and src.crs.to_epsg() == grid.epsg
        )
    if not same or not need_cells:
        return same
    table = cell_table(store, grid.unit, year)
    return set(grid.cells) <= set(zip(table["col"], table["row"], strict=True))


def _reusable(
    reuse: Path | str | None, grid: UnitGrid, year: int, items: Sequence[ChmItem]
) -> dict[tuple[int, int], dict[str, Any]]:
    """Rows of another store's cell table that this grid can take over.

    A cell counts when it holds heights from a tile the archive still lists.
    """
    if reuse is None or not year_path(reuse, grid.unit, year).exists():
        return {}
    import rasterio

    with rasterio.open(year_path(reuse, grid.unit, year)) as src:
        if src.crs.to_epsg() != grid.epsg:
            return {}
    known = {item.item_id for item in items}
    wanted = set(grid.cells)
    table = cell_table(reuse, grid.unit, year)
    table = table.astype(object).where(table.notna(), "")
    return {
        (int(r["col"]), int(r["row"])): {k: r[k] for k in CELL_COLUMNS}
        for r in table.to_dict("records")
        if r["n_valid"] > 0
        and r["item_id"] in known
        and (int(r["col"]), int(r["row"])) in wanted
    }


def _sources(items: Sequence[ChmItem], lonlat: tuple[float, ...]) -> list[ChmItem]:
    """Items whose tile box meets a cell's box in degrees, earliest first."""
    west, south, east, north = lonlat
    out = []
    for item in items:
        if item.bbox is not None:
            w, s, e, n = item.bbox
            if e < west or w > east or n < south or s > north:
                continue
        out.append(item)
    return sorted(out, key=lambda i: (i.date, i.item_id))


def _runs(cols: Sequence[int], max_gap: int = 1) -> list[tuple[int, int]]:
    """Runs of needed columns in one lattice row, as ``(first, last)``.

    Two needed cells with at most ``max_gap`` unneeded cells between them go
    into one run, so that one read serves both.
    """
    runs: list[tuple[int, int]] = []
    for col in sorted(cols):
        if runs and col - runs[-1][1] <= max_gap + 1:
            runs[-1] = (runs[-1][0], col)
        else:
            runs.append((col, col))
    return runs


def _paste_retry(
    src: Any, epsg: int, bounds: tuple[float, ...], attempts: int
) -> np.ndarray:
    """One source on the grid of ``bounds``, asked again after a failed read."""
    from rasterio.errors import RasterioIOError

    for attempt in range(1, attempts + 1):
        try:
            return paste_window(src, epsg, bounds)
        except RasterioIOError as error:
            if attempt == attempts:
                raise
            logger.warning(
                "Read failed (%s), attempt %d of %d", error, attempt, attempts
            )
            time.sleep(5.0 * attempt)
    raise AssertionError("unreachable")


def fetch_year(
    items: Sequence[ChmItem],
    grid: UnitGrid,
    year: int,
    store: Path | str,
    *,
    overwrite: bool = False,
    attempts: int = 3,
    user_agent: str = USER_AGENT,
    reuse: Path | str | None = None,
) -> YearFetch:
    """Read one year's cells of a unit into its sparse raster.

    The cells of each lattice row are read in runs of neighbouring cells, one
    read per run and tile, because many small reads cost far more time than
    the same blocks in one request. Where tiles overlap, the tile with the
    earliest image date fills a pixel first.

    Args:
        items: The archive's height models of that year over the unit.
        grid: The unit's grid.
        year: NAIP program year.
        store: Folder of the unit rasters.
        overwrite: Fetch again when the raster exists.
        attempts: Reads of a run before giving up.
        user_agent: User-Agent of the reads.
        reuse: Store of another patch layer. Cells it holds are copied.

    Returns:
        What the year cost. A raster already on disk is left alone.

    Raises:
        ValueError: If the raster on disk was made for other patches.
    """
    import contextlib

    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window

    path = year_path(store, grid.unit, year)
    if path.exists() and not overwrite:
        if not matches_grid(store, grid, year):
            raise ValueError(f"{path} was fetched for other patches")
        table = cell_table(store, grid.unit, year)
        return YearFetch(
            year,
            path,
            len(grid.cells),
            int((table["n_valid"] > 0).sum()),
            0.0,
            path.stat().st_size,
            skipped=True,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".tif.part")
    profile = {
        "driver": "GTiff",
        "dtype": "uint16",
        "nodata": NODATA,
        "count": 1,
        "crs": f"EPSG:{grid.epsg}",
        "transform": grid.transform,
        "width": grid.width,
        "height": grid.height,
        "tiled": True,
        "blockxsize": CELL_PX,
        "blockysize": CELL_PX,
        "compress": "deflate",
        "predictor": 2,
        "sparse_ok": True,
        "BIGTIFF": "IF_SAFER",
    }
    ordered = sorted(items, key=lambda i: (i.date, i.item_id))
    kept = _reusable(reuse, grid, year, items)
    by_row: dict[int, list[int]] = {}
    for col, row in grid.cells:
        if (col, row) not in kept:
            by_row.setdefault(row, []).append(col)
    rows: list[dict[str, Any]] = []
    start = time.perf_counter()
    env = rasterio.Env(
        GDAL_HTTP_USERAGENT=user_agent,
        GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
        GDAL_HTTP_TIMEOUT="120",
        GDAL_HTTP_CONNECTTIMEOUT="30",
    )
    with env, contextlib.ExitStack() as stack:
        dst = stack.enter_context(rasterio.open(part, "w", **profile))
        dst.update_tags(unit=grid.unit, year=str(year), units="centimetres")
        if kept:
            old = stack.enter_context(
                rasterio.open(year_path(reuse, grid.unit, year))  # type: ignore[arg-type]
            )
            x0, y1 = old.transform.c, old.transform.f
            for cell, record in kept.items():
                west, _, _, north = grid.cell_bounds(cell)
                source = Window(
                    round((west - x0) / GSD),
                    round((y1 - north) / GSD),
                    CELL_PX,
                    CELL_PX,
                )
                r0, c0 = grid.cell_offset(cell)
                dst.write(
                    old.read(1, window=source),
                    1,
                    window=Window(c0, r0, CELL_PX, CELL_PX),
                )
                rows.append(record)
        opened: dict[str, Any] = {}
        for row in sorted(by_row, reverse=True):
            needed = set(by_row[row])
            for first, last in _runs(by_row[row]):
                bounds = (
                    first * CELL_M,
                    row * CELL_M,
                    (last + 1) * CELL_M,
                    (row + 1) * CELL_M,
                )
                lonlat = transform_bounds(f"EPSG:{grid.epsg}", "EPSG:4326", *bounds)
                sources = _sources(ordered, lonlat)
                n_cells = last - first + 1
                band = np.full((CELL_PX, n_cells * CELL_PX), NODATA, dtype="uint16")
                filled = np.zeros((len(sources), n_cells), dtype=np.int64)
                for k, item in enumerate(sources):
                    empty = band == NODATA
                    if not empty.any():
                        break
                    if item.href not in opened:
                        opened[item.href] = stack.enter_context(
                            rasterio.open(item.href)
                        )
                    data = _paste_retry(opened[item.href], grid.epsg, bounds, attempts)
                    if data.shape != band.shape:
                        raise ValueError(f"Run {bounds} came back as {data.shape}")
                    fill = empty & (data != NODATA)
                    band[fill] = data[fill]
                    filled[k] = fill.reshape(CELL_PX, n_cells, CELL_PX).sum(axis=(0, 2))
                for j in range(n_cells):
                    col = first + j
                    if col not in needed:
                        continue
                    record = {
                        "col": col,
                        "row": row,
                        "item_id": "",
                        "date": "",
                        "source_gsd": "",
                        "model": "",
                        "n_valid": 0,
                        "n_sources": len(sources),
                    }
                    n_valid = int(filled[:, j].sum()) if len(sources) else 0
                    if n_valid:
                        main = sources[int(np.argmax(filled[:, j]))]
                        record.update(
                            item_id=main.item_id,
                            date=main.date,
                            source_gsd=main.source_gsd if main.source_gsd else "",
                            model=main.model,
                            n_valid=n_valid,
                        )
                        r0, c0 = grid.cell_offset((col, row))
                        dst.write(
                            band[:, j * CELL_PX : (j + 1) * CELL_PX],
                            1,
                            window=Window(c0, r0, CELL_PX, CELL_PX),
                        )
                    rows.append(record)
    rows.sort(key=lambda r: (-r["row"], r["col"]))
    seconds = time.perf_counter() - start
    with path.with_suffix(".cells.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CELL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    part.replace(path)
    done = YearFetch(
        year,
        path,
        len(grid.cells),
        sum(1 for r in rows if r["n_valid"]),
        seconds,
        path.stat().st_size,
        cells_reused=len(kept),
    )
    logger.info(
        "Unit %s, %d: %d of %d cells with data, %d of them copied, in %.0f s, "
        "%.1f MB on disk",
        grid.unit,
        year,
        done.cells_with_data,
        done.cells,
        done.cells_reused,
        seconds,
        done.file_bytes / 1e6,
    )
    return done


def fetch_unit(
    grid: UnitGrid,
    bbox_4326: tuple[float, float, float, float],
    store: Path | str,
    *,
    years: Sequence[int] | None = None,
    overwrite: bool = False,
    user_agent: str = USER_AGENT,
) -> list[YearFetch]:
    """Fetch every archive year of a unit, and write ``fetch.csv`` beside them.

    Args:
        grid: The unit's grid.
        bbox_4326: ``(west, south, east, north)`` of the grid's extent in
            degrees, the box searched for tiles.
        store: Folder of the unit rasters.
        years: Keep only these program years. Default: every year the archive
            has over the box.
        overwrite: Fetch again what is on disk.
        user_agent: User-Agent of the reads.

    Returns:
        One :class:`YearFetch` per year, in order.
    """
    by_year = items_by_year(search_chm_items(bbox_4326, years=years))
    logger.info(
        "Unit %s: archive years %s", grid.unit, ", ".join(str(y) for y in by_year)
    )
    done = [
        fetch_year(items, grid, year, store, overwrite=overwrite, user_agent=user_agent)
        for year, items in by_year.items()
    ]
    ledger = Path(store) / grid.unit / "fetch.csv"
    fresh = [d for d in done if not d.skipped]
    if fresh:
        new = not ledger.exists()
        with ledger.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(asdict(fresh[0])))
            if new:
                writer.writeheader()
            for d in fresh:
                writer.writerow({**asdict(d), "seconds": round(d.seconds, 1)})
    return done


def read_heights(dataset: Any, window: tuple[int, int, int, int]) -> np.ndarray:
    """A window of a unit raster in metres, NaN without data.

    Args:
        dataset: An open year raster.
        window: ``(row0, col0, row1, col1)``, half-open, inside the raster.

    Returns:
        float32 heights.
    """
    from rasterio.windows import Window

    r0, c0, r1, c1 = window
    raw = dataset.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
    out = raw.astype("float32") * np.float32(SCALE)
    out[raw == NODATA] = np.nan
    return out
