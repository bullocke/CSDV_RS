"""csdv_core.grid.blockmap: one web page for a block of adjoining quads.

Inputs: batch files of the block (``config/grid/<name>.csv``), the NAIP
mosaics of its units (``<data root>/naip/<unit>/<year>/*.tif``, or the 3 m
quicklooks of the exports when the mosaics are not at hand) and the pair
model's maps in the exports (``run_layers/<unit>/<tag>/model/``).

Output: a static folder for a web server:

- ``index.html`` and ``page.js``: a Leaflet page with one image layer per
  NAIP year, and per interval the model's probability of loss and the cause
  it names where the probability reaches the threshold.
- ``t/<layer>/<z>/<x>/<y>``: map tiles of 512 pixels. A block is one mosaic,
  whatever the UTM zones of its quads.
- ``quads.js``: the outline of every quad with its image dates and the model
  that mapped it.

With ``models`` the page compares several checkpoints on the same ground: the
layers of each go to ``t/<run>/<layer>``, the page has a switch between them,
and a layer ``agree`` shows per cell which of the models flag it. Their maps
are those of ``csdv grid export --variant`` (``run_layers/<unit>/<tag>/
models/<run>``), or the default map of a quad when it is of that run.

Every layer is warped to one Web Mercator mosaic with ``gdalwarp`` and cut
with ``gdal2tiles.py``, both of the GDAL that the environment holds. The NAIP
tiles end at zoom 14, which is 3.3 to 4.1 m on the ground between 45 and 31
degrees north. The page shows sharper imagery of a tile service underneath
when the reader zooms further.

The page keeps the reader's notes in the browser and writes them as GeoJSON.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from csdv_core.grid.units import Unit, read_batch

logger = logging.getLogger(__name__)

__all__ = ["BlockmapConfig", "BlockmapResult", "build_blockmap", "tile_resolution"]

#: Probability (percent) below which the probability layer is transparent.
PROB_FLOOR = 20
_PROB_RGB = (255, 43, 214)
#: Agreement layer: a cell that every model flags, one that some but not all
#: flag, and one that a single model flags (in the order of ``models``).
AGREE_ALL = (255, 255, 255)
AGREE_SOME = (255, 217, 47)
AGREE_ONE = ((37, 125, 224), (244, 114, 48), (0, 184, 148), (238, 127, 172))
#: Pixels of a tile side. Fewer and larger files than the usual 256.
TILE_PX = 512
_WORLD_M = 40075016.685578486
_TEMPLATE = Path(__file__).with_name("blockmap.html")


@dataclass
class BlockmapConfig:
    """Settings of one page.

    Attributes:
        batches: Batch files whose units make up the block.
        out_dir: Folder of the page.
        export_dir: Exports folder with ``run_layers`` and ``quicklooks``.
        data_root: Data folder with ``naip/<unit>/<year>`` mosaics, or None
            to draw the quicklooks.
        title: Heading of the page.
        run_tag: Tag of the disturbance run that holds the model's map.
        naip_zoom: Deepest zoom of the image tiles.
        model_zoom: Deepest zoom of the model's tiles.
        min_zoom: Shallowest zoom of every layer.
        threshold: Probability (percent) from which a cause is drawn.
        years: Only these image years, or None for all.
        quality: WebP quality of the image tiles.
        workers: Processes of the tile cutter and threads of the warp.
        budget_gb: Largest size of the page. The first image year is cut,
            the page is projected from it, and the build stops there when
            the projection is larger. None for no limit.
        tmp_dir: Folder for the mosaics, removed at the end. Default
            ``_tmp`` in the page folder.
        patches: The patch layer of the block (``patches.gpkg`` of ``csdv
            pair patches``), or None. With it the page has a third layer of
            the model: every patch in the colour of its one cause.
        models: Training runs to compare, in the order of the page's
            switch. Empty for a page of the default map alone.
        model_patches: The patch layer of each run of ``models`` that has
            one, as ``(run, path)``.
        layers: Only these layers of a model (``prob``, ``cause``,
            ``patch``), or None for all.
        naip: Draw image tiles. False for a page of the model's layers over
            online imagery, for a block whose mosaics are elsewhere.
        naip_url: Address of another page of the same block. Its image tiles
            of ``years`` are drawn in place of tiles of this page.
        overwrite: Cut layers again whose tiles exist.
        overwrite_model: Cut the layers of the model again and keep the
            images, for a block that was mapped again.
    """

    batches: tuple[Path, ...]
    out_dir: Path
    export_dir: Path
    data_root: Path | None = None
    title: str = "Disturbance map"
    run_tag: str = "default"
    naip_zoom: int = 14
    model_zoom: int = 13
    min_zoom: int = 8
    threshold: int = 90
    years: tuple[int, ...] | None = None
    quality: int = 80
    workers: int = 4
    budget_gb: float | None = None
    tmp_dir: Path | None = None
    patches: Path | None = None
    models: tuple[str, ...] = ()
    model_patches: tuple[tuple[str, Path], ...] = ()
    layers: tuple[str, ...] | None = None
    naip: bool = True
    naip_url: str | None = None
    overwrite: bool = False
    overwrite_model: bool = False


@dataclass
class BlockmapResult:
    """What a build wrote."""

    quads: int
    years: list[int]
    intervals: list[str]
    megabytes: float
    without_map: list[str] = field(default_factory=list)


def tile_resolution(zoom: int) -> float:
    """Web Mercator metres per pixel of a 512 pixel tile at ``zoom``."""
    return _WORLD_M / (TILE_PX * 2**zoom)


def _run(command: list[str]) -> None:
    logger.debug("%s", " ".join(command))
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(
            f"{command[0]} failed ({done.returncode}): {done.stderr.strip()[-2000:]}"
        )


def _tool(name: str) -> str:
    """A GDAL program of this environment."""
    beside = Path(sys.executable).with_name(name)
    found = str(beside) if beside.exists() else shutil.which(name)
    if not found:
        raise RuntimeError(f"{name} was not found. It comes with GDAL.")
    return found


def _mosaic(
    sources: list[Path],
    out: Path,
    zoom: int,
    *,
    resampling: str,
    bands: tuple[int, ...] | None,
    threads: int,
) -> None:
    """Warp rasters of any CRS to one Web Mercator raster on the tile grid."""
    res = repr(tile_resolution(zoom))
    command = [_tool("gdalwarp"), "-q", "-overwrite", "-t_srs", "EPSG:3857"]
    command += ["-tr", res, res, "-tap", "-r", resampling, "-multi"]
    command += ["-wo", f"NUM_THREADS={threads}", "-ovr", "AUTO"]
    for band in bands or ():
        command += ["-b", str(band)]
    if bands is not None:
        command.append("-dstalpha")
    command += ["-co", "COMPRESS=DEFLATE", "-co", "TILED=YES", "-co", "BIGTIFF=YES"]
    _run([*command, *map(str, sources), str(out)])


def _tiles(
    mosaic: Path,
    out: Path,
    zooms: tuple[int, int],
    *,
    resampling: str,
    driver: str,
    quality: int,
    workers: int,
) -> None:
    """Cut a Web Mercator raster with alpha into XYZ tiles.

    The tiles are cut into ``<out>.part`` and the folder is renamed when all
    are written, so a folder with the name of a layer is a finished layer. A
    job that ran out of time leaves a ``.part`` folder, which the next run
    cuts again.
    """
    part = out.with_name(out.name + ".part")
    command = [sys.executable, _tool("gdal2tiles.py"), "--xyz", "-q", "-x"]
    command += ["-z", f"{zooms[0]}-{zooms[1]}", f"--tilesize={TILE_PX}"]
    command += ["-r", resampling, "-w", "none", f"--processes={max(1, workers)}"]
    command += [f"--tiledriver={driver}"]
    if driver == "WEBP":
        command.append(f"--webp-quality={quality}")
    shutil.rmtree(part, ignore_errors=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    _run([*command, str(mosaic), str(part)])
    shutil.rmtree(out, ignore_errors=True)
    part.rename(out)


def _naip_source(cfg: BlockmapConfig, unit: str, year: int) -> Path | None:
    if cfg.data_root is not None:
        tifs = sorted((Path(cfg.data_root) / "naip" / unit / str(year)).glob("*.tif"))
        if len(tifs) == 1:
            return tifs[0]
    looks = sorted(
        (Path(cfg.export_dir) / "quicklooks" / unit).glob(f"naip_{year}_*_rgb.tif")
    )
    return looks[0] if looks else None


def _naip_years(cfg: BlockmapConfig, unit: str) -> set[int]:
    years: set[int] = set()
    if cfg.data_root is not None:
        root = Path(cfg.data_root) / "naip" / unit
        years |= {int(p.name) for p in root.glob("*") if p.name.isdigit()}
    for look in (Path(cfg.export_dir) / "quicklooks" / unit).glob("naip_*_rgb.tif"):
        years.add(int(look.name.split("_")[1]))
    return years


def _model_dir(cfg: BlockmapConfig, unit: str, model: str | None = None) -> Path:
    """Folder of a unit's map: the default map, or that of a training run.

    A run's map is ``models/<run>``. A unit whose default map is of that run
    gives its default map, as :func:`csdv_core.pairmodel.patches._map_dir`
    does. A run without a map of the unit gives a folder that does not exist.
    """
    base = Path(cfg.export_dir) / "run_layers" / unit / cfg.run_tag
    if model is None:
        return base / "model"
    own = base / "models" / model
    note = base / "model" / "checkpoint.txt"
    if not own.is_dir() and note.is_file():
        if note.read_text(encoding="utf-8").strip() == model:
            return base / "model"
    return own


def _interval_key(description: str) -> str:
    """``2012-06-07_2014-07-05`` as ``2012_2014``."""
    first, second = description.split("_")
    return f"{first[:4]}_{second[:4]}"


def read_patches(path: Path) -> tuple[Any, str]:
    """The patch layer of a block and the column that holds a patch's cause.

    The cause of the event is drawn when the layer has one (``event_cause``),
    the cause of the patch otherwise.
    """
    import geopandas as gpd

    layer = gpd.read_file(path)
    column = "event_cause" if "event_cause" in layer.columns else "cause"
    return layer[["interval", column, "geometry"]], column


def _patch_codes(
    patches: Any,
    column: str,
    key: str,
    shape: tuple[int, int],
    transform: Any,
    crs: Any,
) -> np.ndarray:
    """Cause code of the patch that holds each cell centre, 0 outside patches."""
    from rasterio.features import rasterize
    from rasterio.transform import array_bounds
    from rasterio.warp import transform_bounds

    from csdv_core.pairmodel.data import AGENT_NAMES

    box = transform_bounds(crs, patches.crs, *array_bounds(*shape, transform))
    part = patches.cx[box[0] : box[2], box[1] : box[3]]
    part = part[part["interval"] == key]
    codes = {name: code for code, name in enumerate(AGENT_NAMES, start=1)}
    shapes = [
        (geometry, codes[name])
        for geometry, name in zip(part.geometry.to_crs(crs), part[column])
        if name in codes
    ]
    if not shapes:
        return np.zeros(shape, dtype=np.uint8)
    return rasterize(
        shapes, out_shape=shape, transform=transform, fill=0, dtype="uint8"
    )


def _render_model(
    cfg: BlockmapConfig,
    unit: str,
    tmp: Path,
    bbox_4326: tuple[float, float, float, float] | None = None,
    patches: tuple[Any, str] | None = None,
    model: str | None = None,
) -> tuple[dict[str, dict[str, Path]], dict[str, str]]:
    """RGBA rasters of one unit's map: per interval a probability and a cause.

    With ``model`` the map of that training run is drawn, and the files carry
    its name. ``cfg.layers`` leaves layers out.

    With ``patches`` (the layer and its cause column, from
    :func:`read_patches`) a third raster per interval, ``patch``, draws every
    patch in the colour of its cause, so that an event is not a mix of the
    causes of its cells.

    With ``bbox_4326`` only the cells whose centre lies in that box are
    drawn. The maps of adjoining quads overlap by a few hundred metres, and
    in the outer 50 m of a mosaic the model flags about twice as much as the
    neighbour's map does on the same ground. The patch layer makes the same
    cut (:func:`csdv_core.pairmodel.patches.owned_cells`).

    Returns:
        ``{interval key: {"prob": path, "cause": path, "patch": path}}`` and
        the image date of every year the map names.
    """
    import rasterio

    from csdv_core.pairmodel.predict import AGENT_COLOURS

    folder = _model_dir(cfg, unit, model)
    stem = f"{unit}_{model}" if model else unit
    wanted = set(cfg.layers) if cfg.layers is not None else {"prob", "cause", "patch"}
    prob_path = folder / f"prob_forest_{unit}.tif"
    if not prob_path.is_file():
        prob_path = folder / f"prob_{unit}.tif"
    if not prob_path.is_file():
        return {}, {}
    agent_path = folder / f"agent_{unit}.tif"
    written: dict[str, dict[str, Path]] = {}
    dates: dict[str, str] = {}
    with rasterio.open(prob_path) as src:
        profile = {
            "driver": "GTiff",
            "height": src.height,
            "width": src.width,
            "count": 4,
            "dtype": "uint8",
            "crs": src.crs,
            "transform": src.transform,
            "compress": "deflate",
        }
        names = list(src.descriptions)
        prob = src.read()
        own = None
        if bbox_4326 is not None:
            from csdv_core.pairmodel.patches import UnitMap, owned_cells

            own = owned_cells(
                UnitMap(
                    unit, None, None, src.transform, src.crs.to_epsg(), [],
                    bbox_4326=bbox_4326, shape=(src.height, src.width),
                )
            )  # fmt: skip
            prob[:, ~own] = 255
    agent = None
    if agent_path.is_file():
        with rasterio.open(agent_path) as src:
            agent = src.read()
    for band, name in enumerate(names):
        if not name or "_" not in name:
            continue
        first, second = name.split("_")
        dates[first[:4]], dates[second[:4]] = first, second
        key = _interval_key(name)
        share = np.where(prob[band] == 255, 0, prob[band]).astype(np.float32)
        alpha = np.clip((share - PROB_FLOOR) / (100 - PROB_FLOOR), 0, 1)
        alpha = np.where(share >= PROB_FLOOR, 70 + alpha * 170, 0).astype(np.uint8)
        paths: dict[str, Path] = {}
        if "prob" in wanted:
            rgba = np.zeros((4, *share.shape), dtype=np.uint8)
            for i, value in enumerate(_PROB_RGB):
                rgba[i] = value
            rgba[3] = alpha
            paths["prob"] = tmp / f"{stem}_prob_{key}.tif"
            with rasterio.open(paths["prob"], "w", **profile) as dst:
                dst.write(rgba)
        if agent is not None and "cause" in wanted:
            flagged = share >= cfg.threshold
            cause = np.zeros((4, *share.shape), dtype=np.uint8)
            for code, colour in AGENT_COLOURS.items():
                hit = flagged & (agent[band] == code)
                for i in range(3):
                    cause[i][hit] = colour[i]
                cause[3][hit] = 235
            paths["cause"] = tmp / f"{stem}_cause_{key}.tif"
            with rasterio.open(paths["cause"], "w", **profile) as dst:
                dst.write(cause)
        if patches is not None and "patch" in wanted:
            codes = _patch_codes(
                *patches, key, share.shape, profile["transform"], profile["crs"]
            )
            if own is not None:
                codes[~own] = 0
            drawn = np.zeros((4, *share.shape), dtype=np.uint8)
            for code, colour in AGENT_COLOURS.items():
                hit = codes == code
                for i in range(3):
                    drawn[i][hit] = colour[i]
                drawn[3][hit] = 235
            paths["patch"] = tmp / f"{stem}_patch_{key}.tif"
            with rasterio.open(paths["patch"], "w", **profile) as dst:
                dst.write(drawn)
        written[key] = paths
    return written, dates


def agree_codes(flags: list[np.ndarray]) -> np.ndarray:
    """Which models flag each cell, as one code per cell.

    Args:
        flags: One bool array per model, in the order of the page's switch.

    Returns:
        uint8: 0 where no model flags the cell, 255 where all do, 254 where
        some but not all do, and the model's position from 1 where one alone
        does. Two models have no "some" class.
    """
    count = np.zeros(flags[0].shape, dtype=np.uint8)
    single = np.zeros(flags[0].shape, dtype=np.uint8)
    for position, flag in enumerate(flags, start=1):
        count += flag
        single[flag] = position
    codes = np.where(count == 1, single, 0).astype(np.uint8)
    codes[(count > 1) & (count < len(flags))] = 254
    codes[(count == len(flags)) & (count > 0)] = 255
    return codes


def _render_agree(
    cfg: BlockmapConfig,
    unit: str,
    tmp: Path,
    bbox_4326: tuple[float, float, float, float] | None = None,
) -> dict[str, Path]:
    """RGBA rasters of one unit: per interval, which of the models flag a cell.

    A unit that lacks the map of one of the models, or whose maps differ in
    grid or dates, has no agreement layer.

    Returns:
        ``{interval key: path}``.
    """
    import rasterio

    stacks, names, profile, own = [], None, None, None
    for model in cfg.models:
        folder = _model_dir(cfg, unit, model)
        path = folder / f"prob_forest_{unit}.tif"
        if not path.is_file():
            path = folder / f"prob_{unit}.tif"
        if not path.is_file():
            return {}
        with rasterio.open(path) as src:
            if names is None:
                names = list(src.descriptions)
                profile = {
                    "driver": "GTiff", "height": src.height, "width": src.width,
                    "count": 4, "dtype": "uint8", "crs": src.crs,
                    "transform": src.transform, "compress": "deflate",
                }  # fmt: skip
                if bbox_4326 is not None:
                    from csdv_core.pairmodel.patches import UnitMap, owned_cells

                    own = owned_cells(
                        UnitMap(
                            unit, None, None, src.transform, src.crs.to_epsg(), [],
                            bbox_4326=bbox_4326, shape=(src.height, src.width),
                        )
                    )  # fmt: skip
            elif list(src.descriptions) != names or (
                src.height,
                src.width,
            ) != (profile["height"], profile["width"]):
                logger.warning("%s: the maps of the models differ, no agreement", unit)
                return {}
            stacks.append(src.read())
    written: dict[str, Path] = {}
    for band, name in enumerate(names or []):
        if not name or "_" not in name:
            continue
        flags = [(s[band] != 255) & (s[band] >= cfg.threshold) for s in stacks]
        if own is not None:
            flags = [f & own for f in flags]
        codes = agree_codes(flags)
        rgba = np.zeros((4, *codes.shape), dtype=np.uint8)
        table = {255: AGREE_ALL, 254: AGREE_SOME}
        table |= {n + 1: AGREE_ONE[n % len(AGREE_ONE)] for n in range(len(stacks))}
        for code, colour in table.items():
            hit = codes == code
            for i in range(3):
                rgba[i][hit] = colour[i]
            rgba[3][hit] = 235
        key = _interval_key(name)
        written[key] = tmp / f"{unit}_agree_{key}.tif"
        with rasterio.open(written[key], "w", **profile) as dst:
            dst.write(rgba)
    return written


def _folder_bytes(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def _quads(units: list[Unit], info: dict[str, dict[str, Any]]) -> dict[str, Any]:
    features = []
    for unit in units:
        west, south, east, north = unit.bbox_4326
        ring = [
            [west, south],
            [east, south],
            [east, north],
            [west, north],
            [west, south],
        ]
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {"unit": unit.unit_id, **info.get(unit.unit_id, {})},
            }
        )
    return {"type": "FeatureCollection", "features": features}


def build_blockmap(cfg: BlockmapConfig) -> BlockmapResult:
    """Build the page of a block.

    Raises:
        ValueError: If the block has no unit, or none of its units has an
            image.
        RuntimeError: If a GDAL program fails, or the page is projected
            above ``budget_gb``.
    """
    from csdv_core.pairmodel.data import AGENT_NAMES
    from csdv_core.pairmodel.predict import AGENT_COLOURS

    units: list[Unit] = []
    for batch in cfg.batches:
        units += read_batch(batch)
    seen: set[str] = set()
    units = [u for u in units if not (u.unit_id in seen or seen.add(u.unit_id))]
    if not units:
        raise ValueError("The batch files name no unit")
    out = Path(cfg.out_dir)
    tiles = out / "t"
    tmp = Path(cfg.tmp_dir) if cfg.tmp_dir else out / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)

    if cfg.naip_url:
        if not cfg.years:
            raise ValueError("Name the image years of the other page (years)")
        years = []
    elif cfg.naip:
        years = sorted(set().union(*(_naip_years(cfg, u.unit_id) for u in units)))
        if cfg.years is not None:
            years = [y for y in years if y in set(cfg.years)]
        if not years:
            raise ValueError("None of the units has a NAIP mosaic or quicklook")
    else:
        years = []

    # The model's maps first: they are small, and they give the image dates.
    # One pass per model of the comparison, or one for the default map.
    info: dict[str, dict[str, Any]] = {}
    intervals_seen: set[str] = set()
    kinds_seen: set[str] = set()
    without_map: list[str] = []
    again = cfg.overwrite or cfg.overwrite_model
    patch_paths = dict(cfg.model_patches)
    patch_cause: str | None = None

    def cut(sources: list[Path], target: Path, label: str) -> None:
        if target.is_dir() and not again:
            return
        mosaic = tmp / f"{label}.tif"
        started = time.monotonic()
        _mosaic(
            sources, mosaic, cfg.model_zoom, resampling="near", bands=None,
            threads=cfg.workers,
        )  # fmt: skip
        _tiles(
            mosaic, target, (cfg.min_zoom, cfg.model_zoom), resampling="near",
            driver="PNG", quality=cfg.quality, workers=cfg.workers,
        )  # fmt: skip
        mosaic.unlink()
        logger.info("Model layer %s cut in %.0f s", label, time.monotonic() - started)

    for model in cfg.models or (None,):
        by_interval: dict[str, dict[str, list[Path]]] = {}
        patch_path = patch_paths.get(model) if model else cfg.patches
        patches = read_patches(Path(patch_path)) if patch_path else None
        if patches is not None:
            patch_cause = patches[1]
        for unit in units:
            box = unit.bbox_4326 if unit.kind == "cell" else None
            rendered, dates = _render_model(cfg, unit.unit_id, tmp, box, patches, model)
            note = _model_dir(cfg, unit.unit_id, model) / "checkpoint.txt"
            name = note.read_text(encoding="utf-8").strip() if note.is_file() else ""
            held = info.setdefault(unit.unit_id, {"dates": {}, "model": ""})
            held["dates"] |= dates
            if name and rendered:
                held["model"] = ", ".join(filter(None, [held["model"], name]))
            if not rendered and unit.unit_id not in without_map:
                without_map.append(unit.unit_id)
            for key, paths in rendered.items():
                for kind, path in paths.items():
                    by_interval.setdefault(key, {}).setdefault(kind, []).append(path)
        intervals_seen |= set(by_interval)
        for key in sorted(by_interval):
            for kind, sources in by_interval[key].items():
                kinds_seen.add(kind)
                folder = tiles / model if model else tiles
                label = f"{model}_{kind}_{key}" if model else f"{kind}_{key}"
                cut(sources, folder / f"{kind}_{key}", label)
                for source in sources:
                    source.unlink()
        patches = None  # a block's patch layer is large: let it go
    if len(cfg.models) > 1:
        agree: dict[str, list[Path]] = {}
        for unit in units:
            box = unit.bbox_4326 if unit.kind == "cell" else None
            for key, path in _render_agree(cfg, unit.unit_id, tmp, box).items():
                agree.setdefault(key, []).append(path)
        for key in sorted(agree):
            kinds_seen.add("agree")
            cut(agree[key], tiles / f"agree_{key}", f"agree_{key}")
            for source in agree[key]:
                source.unlink()
    intervals = sorted(intervals_seen)
    kinds = sorted(kinds_seen)

    drawn_years: list[int] = []
    for n, year in enumerate(years):
        target = tiles / f"naip_{year}"
        sources = [s for u in units if (s := _naip_source(cfg, u.unit_id, year))]
        if not sources:
            continue
        drawn_years.append(year)
        if target.is_dir() and not cfg.overwrite:
            continue
        mosaic = tmp / f"naip_{year}.tif"
        started = time.monotonic()
        _mosaic(
            sources,
            mosaic,
            cfg.naip_zoom,
            resampling="average",
            bands=(1, 2, 3),
            threads=cfg.workers,
        )
        warped = time.monotonic()
        _tiles(
            mosaic,
            target,
            (cfg.min_zoom, cfg.naip_zoom),
            resampling="average",
            driver="WEBP",
            quality=cfg.quality,
            workers=cfg.workers,
        )
        mosaic.unlink()
        size = _folder_bytes(target)
        logger.info(
            "NAIP %d: %d quads, %.0f MB of tiles, mosaic %.0f s, tiles %.0f s",
            year,
            len(sources),
            size / 1e6,
            warped - started,
            time.monotonic() - warped,
        )
        if n == 0 and cfg.budget_gb is not None:
            projected = (size * len(years) + _folder_bytes(tiles) - size) / 1e9
            if projected > cfg.budget_gb:
                raise RuntimeError(
                    f"The page is projected at {projected:.1f} GB, above the limit "
                    f"of {cfg.budget_gb:g} GB. Lower --naip-zoom by one for a "
                    "quarter of the size, name fewer --years, or raise --budget-gb."
                )

    west = min(u.bbox_4326[0] for u in units)
    south = min(u.bbox_4326[1] for u in units)
    east = max(u.bbox_4326[2] for u in units)
    north = max(u.bbox_4326[3] for u in units)
    lat = math.radians((south + north) / 2)
    page = {
        "title": cfg.title,
        "bounds": [[south, west], [north, east]],
        "years": sorted(cfg.years) if cfg.naip_url else drawn_years,
        "intervals": intervals,
        "kinds": kinds,
        "patch_cause": patch_cause,
        "tile_px": TILE_PX,
        "min_zoom": cfg.min_zoom,
        "naip_zoom": cfg.naip_zoom,
        "model_zoom": cfg.model_zoom,
        "naip_m": round(tile_resolution(cfg.naip_zoom) * math.cos(lat), 1),
        "threshold": cfg.threshold,
        "prob_floor": PROB_FLOOR,
        "prob_rgb": list(_PROB_RGB),
        "causes": [
            {"name": AGENT_NAMES[code - 1], "rgb": list(colour[:3])}
            for code, colour in AGENT_COLOURS.items()
        ],
        "models": sorted(
            {m for v in info.values() for m in v["model"].split(", ") if m}
        ),
        "variants": list(cfg.models),
        "agree": (
            {
                "all": list(AGREE_ALL),
                "some": list(AGREE_SOME) if len(cfg.models) > 2 else None,
                "one": [
                    {"model": m, "rgb": list(AGREE_ONE[n % len(AGREE_ONE)])}
                    for n, m in enumerate(cfg.models)
                ],
            }
            if "agree" in kinds
            else None
        ),
        "naip_url": cfg.naip_url.rstrip("/") if cfg.naip_url else None,
        "quads": len(units),
        "without_map": without_map,
    }
    (out / "page.js").write_text(
        "window.CSDV_BLOCK=" + json.dumps(page) + ";", encoding="utf-8"
    )
    (out / "quads.js").write_text(
        "window.CSDV_QUADS=" + json.dumps(_quads(units, info)) + ";", encoding="utf-8"
    )
    shutil.copyfile(_TEMPLATE, out / "index.html")
    shutil.rmtree(tmp, ignore_errors=True)
    # A web server reads the folder as another user.
    total = 0
    for path in [out, *out.rglob("*")]:
        path.chmod(0o755 if path.is_dir() else 0o644)
        if path.is_file():
            total += path.stat().st_size
    return BlockmapResult(
        quads=len(units),
        years=drawn_years,
        intervals=intervals,
        megabytes=total / 1e6,
        without_map=without_map,
    )
