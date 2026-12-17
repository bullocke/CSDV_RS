"""csdv_core.dating.scenes: one number per place, date and index.

Every clear day of a sensor over a unit is read from the public files of the
Planetary Computer, as windows of four bands. The day is reduced at once to the
mean of each patch minus the mean of the stable forest near it, and the pixels
are dropped. So a unit of 1,500 places and ten years takes a few MB on disk.

Two sensors share this path. Sentinel-2 gives NDVI at 10 m and NBR at 20 m, with
the scene classification as cloud mask. Landsat 5, 7, 8 and 9 give both at 30 m,
with QA_PIXEL. A patch is compared with forest in the same scene, so the
differences between sensors and the haze of a day largely cancel.

This is the only step of the dating that needs the internet.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np

from csdv_core.config import load_dating
from csdv_core.dating.places import PlaceGrid

logger = logging.getLogger(__name__)

__all__ = ["INDICES", "Day", "read_day", "reduce_day", "scene_table", "search_days"]

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
INDICES = ("ndvi", "nbr")
#: Sentinel-2 scene classes that count as clear: plants, bare ground, water,
#: unclassified. Snow is left out, because open ground under snow looks unlike
#: forest above it whether or not trees were lost.
S2_CLEAR = (4, 5, 6, 7)
#: QA_PIXEL bits that hide the ground: fill, dilated cloud, cirrus, cloud,
#: cloud shadow, snow.
LANDSAT_HIDDEN = 0b111111
GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_MULTIPLEX": "YES",
    "GDAL_HTTP_MAX_RETRY": "4",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "GDAL_HTTP_TIMEOUT": "120",
    "GDAL_HTTP_CONNECTTIMEOUT": "30",
}


@dataclass(frozen=True)
class Day:
    """The scenes of one sensor on one day, as STAC items."""

    sensor: str
    date: date
    items: tuple[Any, ...]


def search_days(
    sensor: str, lonlat: Sequence[float], first: date, last: date
) -> list[Day]:
    """Days with a scene over a box, one entry per day, oldest first.

    Two processings of one scene can be listed. The newest is kept.
    """
    from pystac_client import Client

    cfg = load_dating().sensors[sensor]
    first = max(first, cfg.first)
    query: dict[str, Any] = {"eo:cloud_cover": {"lt": cfg.max_cloud}}
    if sensor == "landsat":
        query["landsat:collection_category"] = {"eq": "T1"}
        query["platform"] = {"in": [f"landsat-{n}" for n in (4, 5, 7, 8, 9)]}
    items: list[Any] = []
    for year in range(first.year, last.year + 1):  # the service times out on more
        span = f"{max(first, date(year, 1, 1))}/{min(last, date(year, 12, 31))}"

        def ask(span: str = span) -> list[Any]:
            found = Client.open(STAC).search(
                collections=[cfg.collection],
                bbox=list(lonlat),
                datetime=span,
                query=query,
            )
            return list(found.items())

        items += _again(ask, f"search {sensor} {year}")
    best: dict[tuple, Any] = {}
    for item in sorted(items, key=_processing):
        best[(item.datetime.date(), _footprint(sensor, item))] = item
    days: dict[date, list[Any]] = {}
    for (day, _), item in best.items():
        days.setdefault(day, []).append(item)
    return [Day(sensor, d, tuple(days[d])) for d in sorted(days)]


def _processing(item: Any) -> tuple[str, str]:
    """Sorts the processings of a scene, oldest first."""
    p = item.properties
    return str(p.get("s2:processing_baseline", "")), str(p.get("created", item.id))


def _footprint(sensor: str, item: Any) -> str:
    """The tile (Sentinel-2) or the path and row (Landsat) of a scene."""
    if sensor == "s2":
        return str(item.properties.get("s2:mgrs_tile", item.id))
    p = item.properties
    return f"{p['platform']}_{p['landsat:wrs_path']}_{p['landsat:wrs_row']}"


def _again(work: Callable[[], Any], what: str, attempts: int = 4) -> Any:
    """Run a network call, again after a failure."""
    for attempt in range(1, attempts + 1):
        try:
            return work()
        except Exception as error:  # noqa: BLE001  (any network or service error)
            if attempt == attempts:
                raise
            logger.warning("%s: %s, attempt %d", what, str(error)[:150], attempt)
            time.sleep(4.0 * 2**attempt)
    raise AssertionError("unreachable")


def _read(item: Any, asset: str, grid: PlaceGrid, scale: int) -> np.ndarray:
    """One band of a scene on the grid, 0 where the scene has no data."""
    import planetary_computer
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    rows, cols = grid.shape(scale)

    def work() -> np.ndarray:
        href = planetary_computer.sign(item.assets[asset].href)
        with (
            rasterio.Env(**GDAL_ENV),
            rasterio.open(href) as src,
            WarpedVRT(
                src,
                crs=f"EPSG:{grid.epsg}",
                transform=grid.affine(scale),
                width=cols,
                height=rows,
                resampling=Resampling.nearest,
            ) as vrt,
        ):
            return vrt.read(1)

    return _again(work, f"{item.id} {asset}")


def _index(one: np.ndarray, two: np.ndarray) -> np.ndarray:
    """Normalised difference of two reflectances, within -0.5 and 1."""
    one, two = np.maximum(one, 1e-4), np.maximum(two, 1e-4)
    return np.clip((one - two) / (one + two), -0.5, 1.0).astype("float32")


def _s2(item: Any, grid: PlaceGrid, min_clear: float) -> tuple | None:
    """NDVI at 10 m, NBR and the clear mask at 20 m of a Sentinel-2 scene."""
    clear = np.isin(_read(item, "SCL", grid, 20), S2_CLEAR)
    if clear.mean() < min_clear:
        return None
    # Since processing baseline 4 the numbers carry an offset of 1000.
    baseline = float(item.properties.get("s2:processing_baseline", 0))
    offset = 1000 if baseline >= 4 else 0
    b = {}
    for name, scale in (("B08", 10), ("B04", 10), ("B8A", 20), ("B12", 20)):
        raw = _read(item, name, grid, scale)
        b[name] = (raw.astype("float32") - offset) / 1e4
        if scale == 20:
            clear &= raw > 0
    return _index(b["B08"], b["B04"]), _index(b["B8A"], b["B12"]), clear


def _landsat(item: Any, grid: PlaceGrid, min_clear: float) -> tuple | None:
    """The same of a Landsat scene, with its pixels of 30 m on both grids."""
    flags = _read(item, "qa_pixel", grid, 20)  # 0 outside the scene
    clear = (flags > 0) & ((flags & LANDSAT_HIDDEN) == 0)
    if clear.mean() < min_clear:
        return None
    b = {}
    for name in ("nir08", "red", "swir22"):
        raw = _read(item, name, grid, 20 if name == "swir22" else 10)
        b[name] = raw.astype("float32") * 2.75e-5 - 0.2
        clear &= (raw if name == "swir22" else raw[::2, ::2]) > 0
    ndvi = _index(b["nir08"], b["red"])
    return ndvi, _index(b["nir08"][::2, ::2], b["swir22"]), clear


def read_day(day: Day, grid: PlaceGrid, min_clear: float = 0.02) -> tuple | None:
    """NDVI (10 m), NBR (20 m) and the clear mask (20 m) of a day.

    Scenes of one day are joined, the first clear one wins.

    Returns:
        The three arrays, or None when hardly any ground is clear.
    """
    reader = {"s2": _s2, "landsat": _landsat}[day.sensor]
    joined: tuple | None = None
    for item in day.items:
        got = reader(item, grid, min_clear)
        if got is None:
            continue
        if joined is None:
            joined = got
            continue
        new = got[2] & ~joined[2]
        joined[0][_fine(new)] = got[0][_fine(new)]
        joined[1][new] = got[1][new]
        joined[2][new] = True
    return joined


def _fine(mask: np.ndarray) -> np.ndarray:
    """A 20 m mask at 10 m."""
    return mask.repeat(2, 0).repeat(2, 1)


def reduce_day(
    ndvi: np.ndarray,
    nbr: np.ndarray,
    clear: np.ndarray,
    matrices: dict[str, Any],
    forest: np.ndarray,
) -> tuple[dict[str, np.ndarray], float]:
    """Mean of each place minus the mean of its ring, NaN where cloudy.

    Returns:
        One array per index, and the mean NDVI of the stable forest (NaN when
        less than a tenth of it is clear).
    """
    cfg, out = load_dating().scene, {}
    ring = matrices["ring"]
    ok = clear.ravel().astype("float32")
    n_ring, ring_size = ring @ ok, np.asarray(ring.sum(1)).ravel()
    enough = (n_ring >= cfg.min_ring_cells) & (n_ring >= cfg.min_ring_share * ring_size)
    for name, value, key in (("ndvi", ndvi, "p10"), ("nbr", nbr, "p20")):
        mine = matrices[key]
        size = np.maximum(np.asarray(mine.sum(1)).ravel(), 1)
        mask = (_fine(clear) if key == "p10" else clear).ravel().astype("float32")
        coarse = value[::2, ::2] if key == "p10" else value
        n_in = mine @ mask
        with np.errstate(divide="ignore", invalid="ignore"):
            d = (mine @ (value.ravel() * mask)) / n_in
            d = d - (ring @ (coarse.ravel() * ok)) / n_ring
        good = enough & (n_in >= cfg.min_patch_share * size)
        out[name] = np.where(good, d, np.nan).astype("float32")
    seen = clear & forest
    level = (
        float(ndvi[::2, ::2][seen].mean())
        if seen.sum() > 0.1 * forest.sum()
        else np.nan
    )
    return out, level


def scene_table(
    days: Sequence[Day],
    grid: PlaceGrid,
    matrices: dict[str, Any],
    forest: np.ndarray,
    workers: int | None = None,
) -> tuple[Any, Any]:
    """Read and reduce a list of days.

    Returns:
        ``values``, one row per place and clear date (``place``, the row number
        of the place, ``date``, ``ndvi``, ``nbr``), and ``dates``, one row per
        day read (``date``, ``sensor``, ``scenes``, ``forest_ndvi``, ``places``,
        ``unreadable``).

    Raises:
        RuntimeError: If more days cannot be read than a few broken files of the
            archive explain (``fetch.max_unreadable``): the service is down.
    """
    from concurrent.futures import ThreadPoolExecutor

    import pandas as pd

    cfg = load_dating().fetch

    def one(day: Day) -> tuple[Any, dict[str, Any]]:
        note = {"date": day.date, "sensor": day.sensor, "scenes": len(day.items)}
        note["unreadable"] = False
        try:
            got = read_day(day, grid, cfg.min_clear)
        except Exception as error:  # noqa: BLE001  (counted below)
            kind = type(error).__name__
            logger.warning("%s left out, a file cannot be read (%s)", day.date, kind)
            note["unreadable"], got = True, None
        if got is None:
            return None, note | {"forest_ndvi": np.nan, "places": 0}
        part, level = reduce_day(*got, matrices, forest)
        seen = np.flatnonzero(np.any([np.isfinite(v) for v in part.values()], 0))
        frame = pd.DataFrame({"place": seen.astype("int32"), "date": day.date})
        for name, v in part.items():
            frame[name] = v[seen]
        return frame, note | {"forest_ndvi": level, "places": len(seen)}

    with ThreadPoolExecutor(workers or cfg.workers) as pool:
        done = list(pool.map(one, days))
    lost = sum(n["unreadable"] for _, n in done)
    if lost > max(2, cfg.max_unreadable * len(days)):
        raise RuntimeError(f"{lost} of {len(days)} days could not be read")
    frames = [f for f, _ in done if f is not None and len(f)]
    empty = pd.DataFrame({"place": [], "date": [], "ndvi": [], "nbr": []})
    values = pd.concat(frames, ignore_index=True) if frames else empty
    notes = pd.DataFrame(
        [n for _, n in done],
        columns=["date", "sensor", "scenes", "forest_ndvi", "places", "unreadable"],
    )
    return values, notes
