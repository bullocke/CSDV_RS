"""csdv_core.download.naip_chm: height models of a box from the public archive.

NAIP-CHM v1 (Morford et al. 2026, https://doi.org/10.1038/s41597-026-07549-w)
holds one 0.6 m canopy height model per NAIP tile and program year, 2007 to
2025, as cloud-optimized GeoTIFFs that are read in place over HTTP (uint16
centimetres, 65535 without data). This module finds the tiles over a box with
the archive's search service and writes, per year, one small GeoTIFF of the
box in ``<data root>/naip_chm/<site>/<year>/``, the folder
``csdv detect-disturbance`` reads. No GPU and no mosaic are needed.

The tiles keep the grid of their NAIP source, which is not the 0.6 m lattice
of the project (origins off by a fraction of a pixel, pixel widths a few
parts in 100,000 off 0.6 m). Every window is therefore warped, nearest
neighbour, onto the grid a mosaic of the same box would have
(:func:`box_grid`): the box widened by 150 m and snapped to 3 m.

The archive's model was run without the lattice tiling and the masking of
NAIP gaps that ``csdv chm-inference`` applies, so its heights are close to,
and not the same as, those made on CHPC.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import click
import numpy as np

from csdv_core.download.naip_pc import SNAP_M, grid_from_bounds, snap_bounds

logger = logging.getLogger(__name__)

#: Search service of the archive (STAC API).
STAC_SEARCH_URL = "https://data.ntsg.umt.edu/api/stac/v1/search"
COLLECTION = "naip-chm-v1"
#: Value of a pixel without a height.
NODATA = 65535
#: Pixel size of every tile of the archive, metres.
GSD = 0.6
#: Metres per stored unit.
SCALE = 0.01
USER_AGENT = "python-requests"
#: A read on a dead connection must fail, not hang.
_GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_TIMEOUT": "120",
    "GDAL_HTTP_CONNECTTIMEOUT": "30",
    "GDAL_HTTP_LOW_SPEED_TIME": "60",
    "GDAL_HTTP_LOW_SPEED_LIMIT": "1000",
}

Bounds = tuple[float, float, float, float]

__all__ = [
    "COLLECTION",
    "GSD",
    "NODATA",
    "STAC_SEARCH_URL",
    "ChmItem",
    "box_grid",
    "download_chm_year",
    "download_chm_years",
    "items_by_year",
    "paste_window",
    "read_chm_window",
    "search_chm_items",
    "utm_epsg",
]


@dataclass(frozen=True)
class ChmItem:
    """One height model of the archive.

    Attributes:
        item_id: Name of the NAIP tile and its date, e.g.
            ``m_3409625_nw_14_1_20170514``.
        year: NAIP program year.
        date: Acquisition date of the imagery, ``YYYY-MM-DD``.
        href: URL of the raster.
        epsg: EPSG code of the raster, None when the item does not say.
        model: Checkpoint that made it.
        source_gsd: Pixel size of the NAIP it was made from, metres.
        bbox: ``(west, south, east, north)`` of the tile in degrees, None when
            the item does not say.
    """

    item_id: str
    year: int
    date: str
    href: str
    epsg: int | None = None
    model: str = ""
    source_gsd: float | None = None
    bbox: Bounds | None = None


def utm_epsg(lon: float) -> int:
    """EPSG code of the NAD83 UTM zone that holds ``lon``."""
    return 26900 + int((lon + 180.0) // 6) + 1


def _get(url: str, params: dict[str, Any] | None, attempts: int, timeout: float) -> Any:
    """One page of the search as parsed JSON, asked again after a failure."""
    import requests

    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(
                url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT}
            )
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as error:
            if attempt == attempts:
                raise
            logger.warning(
                "Search failed (%s), attempt %d of %d", error, attempt, attempts
            )
            time.sleep(2.0 * attempt)
    raise AssertionError("unreachable")


def _item(feature: dict[str, Any]) -> ChmItem | None:
    """A search result as a :class:`ChmItem`, None if it lacks a field."""
    props = feature.get("properties") or {}
    asset = (feature.get("assets") or {}).get("chm") or {}
    year, when, href = props.get("naip:year"), props.get("datetime"), asset.get("href")
    if not (year and when and href):
        return None
    code = str(props.get("proj:code") or "")
    gsd = props.get("chm:source_gsd")
    box = feature.get("bbox")
    return ChmItem(
        item_id=str(feature.get("id", "")),
        year=int(year),
        date=str(when)[:10],
        href=str(href),
        epsg=int(code.split(":")[1]) if code.startswith("EPSG:") else None,
        model=str(props.get("chm:model") or ""),
        source_gsd=float(gsd) if gsd is not None else None,
        bbox=tuple(float(v) for v in box[:4]) if box and len(box) >= 4 else None,
    )


def search_chm_items(
    bbox_4326: Bounds,
    *,
    years: Sequence[int] | None = None,
    page_size: int = 200,
    attempts: int = 3,
    timeout: float = 60.0,
) -> list[ChmItem]:
    """Every height model of the archive whose tile intersects ``bbox_4326``.

    Args:
        bbox_4326: ``(west, south, east, north)`` in degrees.
        years: Keep only these program years. Default: all.
        page_size: Items asked for per request.
        attempts: Requests per page before giving up.
        timeout: Seconds per request.

    Returns:
        The items, sorted by year, date and name.
    """
    params: dict[str, Any] | None = {
        "collections": COLLECTION,
        "bbox": ",".join(f"{v:.6f}" for v in bbox_4326),
        "limit": page_size,
    }
    url = STAC_SEARCH_URL
    items: list[ChmItem] = []
    seen: set[str] = set()
    while url:
        page = _get(url, params, attempts, timeout)
        for feature in page.get("features", []):
            item = _item(feature)
            if item is not None and item.item_id not in seen:
                seen.add(item.item_id)
                items.append(item)
        following = [
            link.get("href")
            for link in page.get("links", [])
            if link.get("rel") == "next"
        ]
        # The link of the next page carries every parameter.
        url, params = (following[0] if following else None), None
    if years is not None:
        wanted = {int(y) for y in years}
        items = [item for item in items if item.year in wanted]
    return sorted(items, key=lambda i: (i.year, i.date, i.item_id))


def items_by_year(items: Sequence[ChmItem]) -> dict[int, list[ChmItem]]:
    """Group items by program year, years in order."""
    out: dict[int, list[ChmItem]] = {}
    for item in sorted(items, key=lambda i: (i.year, i.date, i.item_id)):
        out.setdefault(item.year, []).append(item)
    return out


def box_grid(bbox_4326: Bounds, epsg: int, *, pad_m: float = 150.0) -> Bounds:
    """Bounds of the 0.6 m grid of a box, as a NAIP mosaic of it would have.

    The box is widened by ``pad_m`` and snapped outward to 3 m
    (:func:`csdv_core.download.naip_pc.snap_bounds`), which puts every pixel
    corner on the 0.6 m lattice of the zone.
    """
    from rasterio.warp import transform_bounds

    utm = transform_bounds("EPSG:4326", f"EPSG:{epsg}", *bbox_4326, densify_pts=21)
    return snap_bounds(utm, snap_m=SNAP_M, pad_m=pad_m)


def paste_window(src: Any, epsg: int, bounds: Bounds) -> np.ndarray:
    """One open height raster on the 0.6 m grid of ``bounds``.

    Args:
        src: An open rasterio dataset of the archive.
        epsg: EPSG code of the grid.
        bounds: Extent of the grid, on the 0.6 m lattice.

    Returns:
        ``(rows, cols)`` uint16 in the units of the source, :data:`NODATA`
        where the raster has no height or does not reach.
    """
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    from rasterio.errors import WindowError
    from rasterio.warp import reproject, transform_bounds
    from rasterio.windows import Window, from_bounds

    grid = grid_from_bounds(bounds, GSD)
    out = np.full((grid.height, grid.width), NODATA, dtype="uint16")
    dst_crs = CRS.from_epsg(epsg)
    box = (
        bounds
        if src.crs == dst_crs
        else transform_bounds(dst_crs, src.crs, *bounds, 21)
    )
    pad = 4 * max(abs(src.transform.a), GSD)
    window = from_bounds(
        box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad, transform=src.transform
    )
    window = window.round_offsets(op="floor").round_lengths(op="ceil")
    try:
        window = window.intersection(Window(0, 0, src.width, src.height))
    except WindowError:
        return out
    data = src.read(1, window=window)
    nodata = NODATA if src.nodata is None else int(src.nodata)
    if not (data != nodata).any():
        return out
    reproject(
        source=data,
        destination=out,
        src_transform=src.window_transform(window),
        src_crs=src.crs,
        src_nodata=nodata,
        dst_transform=grid.transform,
        dst_crs=dst_crs,
        dst_nodata=NODATA,
        resampling=Resampling.nearest,
    )
    return out


def read_chm_window(
    sources: Sequence[str | Path], epsg: int, bounds: Bounds
) -> tuple[np.ndarray, list[int]]:
    """Paste height rasters onto the 0.6 m grid of ``bounds``, first source first.

    Later sources fill only pixels the earlier ones left without data.

    Args:
        sources: File paths or URLs of single-band height rasters.
        epsg: EPSG code of the grid.
        bounds: Extent of the grid, on the 0.6 m lattice.

    Returns:
        The ``(rows, cols)`` uint16 mosaic in the units of the sources, with
        :data:`NODATA` where no source has a height, and the number of pixels
        each source filled.
    """
    import rasterio

    grid = grid_from_bounds(bounds, GSD)
    out = np.full((grid.height, grid.width), NODATA, dtype="uint16")
    filled: list[int] = []
    with rasterio.Env(**_GDAL_ENV):
        for source in sources:
            empty = out == NODATA
            if not empty.any():
                filled.append(0)
                continue
            with rasterio.open(source) as src:
                block = paste_window(src, epsg, bounds)
            fill = empty & (block != NODATA)
            out[fill] = block[fill]
            filled.append(int(fill.sum()))
    return out, filled


def _existing(year_dir: Path) -> list[Path]:
    return sorted(year_dir.glob("*.tif")) if year_dir.is_dir() else []


def download_chm_year(
    bbox_4326: Bounds,
    *,
    site: str,
    year: int,
    out_root: Path | str,
    items: Sequence[ChmItem],
    epsg: int,
    pad_m: float = 150.0,
    overwrite: bool = False,
    attempts: int = 3,
) -> Path:
    """Write the height model of one year over a box.

    The file is ``<out_root>/<site>/<year>/<site>_<YYYYMMDD>_60cm_chm_v1.tif``
    with the date of the tile that fills most of the box, which is how
    ``csdv detect-disturbance`` learns the acquisition date. A sidecar
    ``<stem>.provenance.json`` lists the tiles and their dates.

    Args:
        bbox_4326: Box of the unit in degrees.
        site: Unit or site name (the folder under ``out_root``).
        year: NAIP program year.
        out_root: The ``naip_chm`` folder of the data root.
        items: The archive's items of this year over the box.
        epsg: EPSG code every year of the site is written in.
        pad_m: Widening of the box, as for a mosaic.
        overwrite: Write again when the year folder holds a raster.
        attempts: Tries of the remote reads.

    Returns:
        Path of the written (or already present) GeoTIFF.

    Raises:
        ValueError: If there is no item, or no tile holds a height in the box.
    """
    import rasterio

    year_dir = Path(out_root) / site / str(year)
    present = _existing(year_dir)
    if present and not overwrite:
        logger.info("%d: %s exists, skipping", year, present[0].name)
        return present[0]
    if not items:
        raise ValueError(f"No height model for {year} over {bbox_4326}")
    bounds = box_grid(bbox_4326, epsg, pad_m=pad_m)
    hrefs = [item.href for item in items]
    for attempt in range(1, attempts + 1):
        try:
            data, filled = read_chm_window(hrefs, epsg, bounds)
            break
        except Exception as exc:  # noqa: BLE001 - rasterio raises several types
            if attempt == attempts:
                raise
            logger.warning("%d: attempt %d failed (%s), retrying", year, attempt, exc)
            time.sleep(5.0 * attempt)
    if not any(filled):
        raise ValueError(f"The height models of {year} hold no data over {bbox_4326}")
    best = items[int(np.argmax(filled))]
    grid = grid_from_bounds(bounds, GSD)
    for old in present:
        old.unlink()
        old.with_suffix(".provenance.json").unlink(missing_ok=True)
    year_dir.mkdir(parents=True, exist_ok=True)
    path = year_dir / f"{site}_{best.date.replace('-', '')}_60cm_chm_v1.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        dtype="uint16",
        count=1,
        width=grid.width,
        height=grid.height,
        crs=f"EPSG:{epsg}",
        transform=grid.transform,
        nodata=NODATA,
        compress="deflate",
        predictor=2,
        tiled=True,
        blockxsize=512,
        blockysize=512,
    ) as dst:
        # No scale tag: like the height models made on CHPC, the file is read
        # as centimetres because it is an integer raster.
        dst.write(data, 1)
    dates = Counter(item.date for item, n in zip(items, filled, strict=True) if n)
    provenance = {
        "source": "naip-chm-v1",
        "search": STAC_SEARCH_URL,
        "site": site,
        "year": year,
        "bbox_4326": list(bbox_4326),
        "epsg": epsg,
        "bounds": list(bounds),
        "date": best.date,
        "dates": sorted(dates),
        "valid_share": float((data != NODATA).mean()),
        "items": [
            {
                "id": item.item_id,
                "date": item.date,
                "href": item.href,
                "model": item.model,
                "source_gsd": item.source_gsd,
                "pixels": n,
            }
            for item, n in zip(items, filled, strict=True)
        ],
    }
    path.with_suffix(".provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    logger.info(
        "%d: %s, %d tiles, heights over %.0f%% of the grid",
        year,
        path.name,
        sum(1 for n in filled if n),
        100 * provenance["valid_share"],
    )
    return path


def download_chm_years(
    bbox_4326: Bounds,
    *,
    site: str,
    out_root: Path | str,
    years: Sequence[int] | None = None,
    epsg: int | None = None,
    pad_m: float = 150.0,
    overwrite: bool = False,
) -> tuple[dict[int, Path], dict[int, str]]:
    """Write the height model of every wanted year over a box.

    Args:
        years: Program years. Default: every year the archive has.
        epsg: CRS of the site. Default: the UTM zone of the box's centre.

    Returns:
        ``(path per year written or present, reason per year that failed)``.
    """
    if epsg is None:
        epsg = utm_epsg((bbox_4326[0] + bbox_4326[2]) / 2.0)
    found = items_by_year(search_chm_items(bbox_4326, years=years))
    wanted = sorted(found) if years is None else sorted({int(y) for y in years})
    paths: dict[int, Path] = {}
    failed: dict[int, str] = {}
    for year in wanted:
        try:
            paths[year] = download_chm_year(
                bbox_4326,
                site=site,
                year=year,
                out_root=out_root,
                items=found.get(year, []),
                epsg=epsg,
                pad_m=pad_m,
                overwrite=overwrite,
            )
        except ValueError as exc:
            logger.error("%d: %s", year, exc)
            failed[year] = str(exc)
    return paths, failed


@click.command(context_settings={"max_content_width": 100})
@click.option("--site", required=True, help="Unit or site name (folder name).")
@click.option(
    "--bbox",
    nargs=4,
    type=float,
    required=True,
    help="WEST SOUTH EAST NORTH in degrees.",
)
@click.option("--years", default=None, help="Comma-separated NAIP years. Default: all.")
@click.option(
    "--epsg", default=None, type=int, help="CRS of the site. Default: its UTM zone."
)
@click.option("--pad-m", default=150.0, show_default=True, type=float)
@click.option(
    "--out-root",
    default=None,
    type=click.Path(path_type=Path),
    help="Default: <data root>/naip_chm.",
)
@click.option(
    "--list", "list_only", is_flag=True, help="List the years, write nothing."
)
@click.option("--overwrite", is_flag=True)
def cli(
    site: str,
    bbox: tuple[float, float, float, float],
    years: str | None,
    epsg: int | None,
    pad_m: float,
    out_root: Path | None,
    list_only: bool,
    overwrite: bool,
) -> None:
    """Height models of a box from the public NAIP-CHM archive.

    Writes one GeoTIFF per year where ``csdv detect-disturbance --site`` looks
    for them. No GPU and no NAIP mosaic are needed.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    wanted = [int(y) for y in years.split(",")] if years else None
    if list_only:
        for year, items in items_by_year(search_chm_items(bbox, years=wanted)).items():
            dates = sorted({item.date for item in items})
            click.echo(f"{year}: {len(items)} tiles, {', '.join(dates)}")
        return
    if out_root is None:
        from csdv_core.io.paths import project_paths

        out_root = project_paths().data_root / "naip_chm"
    paths, failed = download_chm_years(
        bbox,
        site=site,
        out_root=out_root,
        years=wanted,
        epsg=epsg,
        pad_m=pad_m,
        overwrite=overwrite,
    )
    for year, path in paths.items():
        click.echo(f"{year}: {path}")
    if failed:
        raise click.ClickException(
            "No height model for " + ", ".join(str(y) for y in sorted(failed))
        )
