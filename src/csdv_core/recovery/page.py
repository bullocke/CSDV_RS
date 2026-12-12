"""csdv_core.recovery.page: a static page of a block's patches by year of change.

Inputs: the patch layer of a block (``patches.gpkg`` of ``csdv pair patches``)
and, when there is one, a release of the recovery tables
(:mod:`csdv_core.recovery.release`).

Output: a folder for any web server that answers byte ranges:

- ``index.html``: a Leaflet page.
- ``t/<z>/<x>/<y>.png``: overview tiles in which every map cell has the
  colour of the year of its change. Where ground changed twice, the later
  year is drawn.
- ``patches.fgb``: the outlines of every patch (FlatGeobuf, EPSG:4326) with
  the columns the page shows and, for patches in the release, their record
  by image year. The page reads only the part of the file inside the map
  window, so the page stays static whatever the size of the block.
- ``page.json``: title, bounds, the years with their colours, counts.

The year-of-change layer needs only the patch layer. A click on a patch
shows its record when the release holds it, and the layer's columns if not.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["PageResult", "build_page", "year_colors"]

TILE_PX = 256
_HALF_WORLD = 20037508.342789244
_TEMPLATE = Path(__file__).with_name("page.html")
#: Columns of ``patches`` the page shows for a patch with a record.
RECORD_COLUMNS = [
    "run_id",
    "pre_year",
    "post_year",
    "last_year",
    "n_years",
    "n_years_low",
    "canopy_loss_frac",
    "newgap_cover_last",
    "years_since_dist_last",
    "repeat_share",
    "repeat_date_a",
    "pre_chm_mean",
    "post_chm_mean",
    "last_chm_mean",
    "pre_rel_height",
    "post_rel_height",
    "last_rel_height",
    "pre_crown_fraction",
    "post_crown_fraction",
    "last_crown_fraction",
    "pre_agb_mg_ha",
    "post_agb_mg_ha",
    "last_agb_mg_ha",
]
#: Columns of ``patch_years`` in a patch's record by year, with their digits.
SERIES_COLUMNS = {
    "chm_mean": 1,
    "rel_height": 2,
    "crown_fraction": 2,
    "agb_mg_ha": 0,
    "crown_count": 0,
}


@dataclass(frozen=True)
class PageResult:
    """What a page build wrote.

    Attributes:
        path: The page folder.
        n_patches: Patches in the outlines file.
        n_records: Of those, patches with a recovery record.
        n_tiles: Overview tiles written.
        bytes: Size of the folder.
    """

    path: Path
    n_patches: int
    n_records: int
    n_tiles: int
    bytes: int


def year_colors(years: Sequence[int]) -> dict[int, str]:
    """A colour per year of change, dark violet for the oldest to yellow.

    The ramp is ``plasma`` without its darkest end. Its lightness rises with
    the year, so the order reads without telling hues apart, and the newest
    losses are the brightest on an image background.
    """
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    ordered = sorted(set(int(y) for y in years))
    if len(ordered) == 1:
        return {ordered[0]: to_hex(colormaps["plasma"](0.85))}
    stops = np.linspace(0.12, 0.97, len(ordered))
    return {
        year: to_hex(colormaps["plasma"](float(s)))
        for year, s in zip(ordered, stops, strict=True)
    }


def _tile_range(
    bounds_3857: tuple[float, float, float, float], zoom: int
) -> tuple[int, int, int, int]:
    """``(x0, y0, x1, y1)`` of the tiles that cover a box, inclusive."""
    n = 2**zoom
    span = 2 * _HALF_WORLD / n
    west, south, east, north = bounds_3857
    x0 = int(math.floor((west + _HALF_WORLD) / span))
    x1 = int(math.floor((east + _HALF_WORLD) / span))
    y0 = int(math.floor((_HALF_WORLD - north) / span))
    y1 = int(math.floor((_HALF_WORLD - south) / span))
    return max(x0, 0), max(y0, 0), min(x1, n - 1), min(y1, n - 1)


def _write_tiles(
    shapes: Any,
    codes: np.ndarray,
    palette: list[int],
    out: Path,
    min_zoom: int,
    max_zoom: int,
) -> int:
    """Overview tiles of the year codes, newest code on top."""
    from affine import Affine
    from PIL import Image
    from rasterio.features import rasterize

    bounds = tuple(float(v) for v in shapes.total_bounds)
    order = np.argsort(codes, kind="stable")
    pairs = [(shapes.iloc[i], int(codes[i])) for i in order]
    written = 0
    for zoom in range(min_zoom, max_zoom + 1):
        x0, y0, x1, y1 = _tile_range(bounds, zoom)
        span = 2 * _HALF_WORLD / 2**zoom
        res = span / TILE_PX
        transform = Affine(
            res, 0, -_HALF_WORLD + x0 * span, 0, -res, _HALF_WORLD - y0 * span
        )
        shape = ((y1 - y0 + 1) * TILE_PX, (x1 - x0 + 1) * TILE_PX)
        grid = rasterize(
            pairs,
            out_shape=shape,
            transform=transform,
            fill=0,
            all_touched=True,
            dtype="uint8",
        )
        for ty in range(y0, y1 + 1):
            for tx in range(x0, x1 + 1):
                r, c = (ty - y0) * TILE_PX, (tx - x0) * TILE_PX
                tile = grid[r : r + TILE_PX, c : c + TILE_PX]
                if not tile.any():
                    continue
                image = Image.fromarray(tile, mode="P")
                image.putpalette(palette)
                path = out / str(zoom) / str(tx) / f"{ty}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                image.save(path, transparency=0, optimize=True)
                written += 1
    return written


def _series(years: Any) -> dict[str, str]:
    """Per patch, its record by image year as a JSON string."""
    import pandas as pd

    out: dict[str, str] = {}
    for patch_id, part in years.sort_values("year").groupby("patch_id", sort=False):
        record: dict[str, list[Any]] = {
            "year": [int(y) for y in part["year"]],
            "role": [str(r) for r in part["date_role"]],
            "chm_flag": [str(f) for f in part["chm_flag"]],
        }
        for name, digits in SERIES_COLUMNS.items():
            values = pd.to_numeric(part[name], errors="coerce")
            record[name] = [
                (
                    None
                    if pd.isna(v)
                    else (int(round(v)) if digits == 0 else round(float(v), digits))
                )
                for v in values
            ]
        out[str(patch_id)] = json.dumps(record, separators=(",", ":"))
    return out


def build_page(
    layer_path: Path | str,
    out_dir: Path | str,
    *,
    release_dir: Path | str | None = None,
    layer: str | None = None,
    title: str | None = None,
    min_zoom: int = 7,
    tile_max_zoom: int = 12,
    image_layers: Sequence[dict[str, Any]] | None = None,
    overwrite: bool = False,
) -> PageResult:
    """Build the page of a block.

    Args:
        layer_path: The block's ``patches.gpkg``.
        out_dir: Folder of the page.
        release_dir: A release whose records the page shows. Default: none,
            the page then has the year-of-change layer and the layer's columns.
        layer: Name of the patch layer in the release. Default: the only one.
        title: Title of the page.
        min_zoom: Lowest zoom of the overview tiles.
        tile_max_zoom: Highest zoom of the overview tiles. One zoom further
            in, the page draws single patches from the outlines file.
        image_layers: More base layers for the page, each a dictionary with
            ``label``, ``url`` (a tile address with ``{z}/{x}/{y}``),
            ``min_zoom`` and ``max_zoom``. The NAIP years of a block page fit.
        overwrite: Replace a page that exists.

    Returns:
        What was written.

    Raises:
        FileExistsError: If the page exists and ``overwrite`` is False.
        ValueError: If the release holds several layers and none is named.
    """
    import geopandas as gpd
    import pandas as pd

    out = Path(out_dir)
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"{out} exists. Pass overwrite to replace it.")
        shutil.rmtree(out)
    patches = gpd.read_file(layer_path)
    patches["year_of_change"] = pd.to_datetime(patches["date_b"]).dt.year.astype(int)
    patches["date_a"] = patches["date_a"].astype(str).str[:10]
    patches["date_b"] = patches["date_b"].astype(str).str[:10]
    keep = [
        "patch_id",
        "interval",
        "date_a",
        "date_b",
        "year_of_change",
        "area_ha",
        "cause",
        "cause_share",
        "mean_percent",
        "change_class",
        "geometry",
    ]
    frame = patches[keep].copy()
    frame["has_record"] = False
    frame["series"] = None
    release_name = None
    n_records = 0
    if release_dir is not None:
        release_dir = Path(release_dir)
        release_name = release_dir.name
        records = pd.read_parquet(
            release_dir / "patches.parquet",
            columns=["layer", "patch_id", *RECORD_COLUMNS],
        )
        years = pd.read_parquet(
            release_dir / "patch_years.parquet",
            columns=[
                "layer",
                "patch_id",
                "year",
                "date_role",
                "chm_flag",
                *SERIES_COLUMNS,
            ],
        )
        layers = sorted(records["layer"].unique())
        if layer is None:
            if len(layers) != 1:
                raise ValueError(f"The release holds the layers {layers}. Name one.")
            layer = layers[0]
        records = records[records["layer"] == layer].drop(columns="layer")
        years = years[years["layer"] == layer]
        series = _series(years)
        records = records[records["patch_id"].isin(series)]
        records["repeat_date_a"] = (
            records["repeat_date_a"]
            .astype(str)
            .replace({"None": None, "NaT": None, "nan": None})
        )
        frame = frame.merge(records, on="patch_id", how="left")
        frame["series"] = frame["patch_id"].map(series)
        frame["has_record"] = frame["series"].notna()
        n_records = int(frame["has_record"].sum())

    out.mkdir(parents=True)
    colors = year_colors(frame["year_of_change"])
    ordered = sorted(colors)
    palette = [0, 0, 0]
    for year in ordered:
        value = colors[year].lstrip("#")
        palette += [int(value[i : i + 2], 16) for i in (0, 2, 4)]
    palette += [0] * (768 - len(palette))
    codes = (
        frame["year_of_change"]
        .map({y: i + 1 for i, y in enumerate(ordered)})
        .to_numpy()
    )
    mercator = frame.geometry.to_crs(3857)
    n_tiles = _write_tiles(mercator, codes, palette, out / "t", min_zoom, tile_max_zoom)

    outlines = frame.copy()
    outlines["geometry"] = outlines.geometry.simplify(0.5)
    outlines = gpd.GeoDataFrame(outlines, geometry="geometry", crs=patches.crs).to_crs(
        4326
    )
    outlines["area_ha"] = outlines["area_ha"].round(2)
    outlines.to_file(out / "patches.fgb", driver="FlatGeobuf", engine="pyogrio")

    west, south, east, north = (float(v) for v in outlines.total_bounds)
    counts = frame.groupby("year_of_change").agg(
        patches=("patch_id", "size"),
        ha=("area_ha", "sum"),
        interval=("interval", "first"),
    )
    page = {
        "title": title
        or f"Disturbance patches by year of change: {layer or Path(layer_path).parent.name}",
        "layer": layer,
        "release": release_name,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "bounds": [round(west, 5), round(south, 5), round(east, 5), round(north, 5)],
        "tile_min_zoom": min_zoom,
        "tile_max_zoom": tile_max_zoom,
        "vector_min_zoom": tile_max_zoom + 1,
        "outlines": "patches.fgb",
        "n_patches": int(len(frame)),
        "n_records": n_records,
        "years": [
            {
                "year": int(year),
                "label": f"{year} (after {str(counts.loc[year, 'interval']).split('_')[0]})",
                "color": colors[year],
                "patches": int(counts.loc[year, "patches"]),
                "ha": round(float(counts.loc[year, "ha"])),
            }
            for year in ordered
        ],
        "image_layers": list(image_layers or []),
    }
    (out / "page.json").write_text(json.dumps(page, indent=1) + "\n")
    shutil.copyfile(_TEMPLATE, out / "index.html")
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    logger.info(
        "Page %s: %d patches (%d with a record), %d tiles, %.1f MB",
        out,
        len(frame),
        n_records,
        n_tiles,
        total / 1e6,
    )
    return PageResult(out, int(len(frame)), n_records, n_tiles, total)
