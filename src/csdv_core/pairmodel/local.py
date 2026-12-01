"""csdv_core.pairmodel.local: the pair model's map of a small box on one machine.

``csdv pair predict`` maps a unit from NAIP mosaics on disk. This module maps
a box with no mosaic: for every block, each year is read from Planetary
Computer (or the USDA service where Planetary Computer has no such year)
straight onto the 0.6 m lattice, and the model maps every pair of consecutive
dates on CPU. No imagery is kept on disk. On two blocks of an Indiana quad
the map equals the one made from mosaics on CHPC (mean difference 0.01
percentage points, 2026-11-30).

:func:`map_box` maps any grid. :func:`map_unit` maps a unit that has a
disturbance run folder (for example one made by ``csdv grid local-unit``) on
the unit's grid and years, and also writes ``prob_forest_<unit>.tif``, the
map on forest that the ``model`` candidate source of ``csdv label`` reads.

A box of 3.6 km with four years takes about ten minutes on a laptop and
under 3 GB. A run saves its state after every block and continues from there
when started again, because a laptop that sleeps drops its connections.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import resource
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from csdv_core.label.lattice import Bounds
from csdv_core.pairmodel.predict import (
    NODATA,
    PredGrid,
    blocks_of,
    cells_at_centres,
    central_blocks,
    predict_stack_maps,
    unit_pred_grid,
)

logger = logging.getLogger(__name__)

#: Signed links of Planetary Computer last about an hour.
TOKEN_SECONDS = 40 * 60
#: A read on a dead connection must fail, not hang.
GDAL_TIMEOUTS = {
    "GDAL_HTTP_TIMEOUT": "120",
    "GDAL_HTTP_CONNECTTIMEOUT": "30",
    "GDAL_HTTP_LOW_SPEED_TIME": "60",
    "GDAL_HTTP_LOW_SPEED_LIMIT": "1000",
}

__all__ = [
    "YearSource",
    "find_year",
    "map_box",
    "map_unit",
    "point_grid",
    "read_year",
]


@dataclass
class YearSource:
    """Where one program year of a box is read from.

    Attributes:
        year: NAIP program year.
        source: ``pc`` or ``rest``.
        items: Planetary Computer items over the box (``pc`` only).
        found: Clock time of the search, to renew the signed links.
    """

    year: int
    source: str
    items: list = field(default_factory=list)
    found: float = 0.0


def find_year(
    year: int, bbox: tuple[float, float, float, float], source: str | None = None
) -> YearSource:
    """Planetary Computer if it has the year over the box, else the USDA service.

    Args:
        source: ``rest`` skips the search of Planetary Computer.
    """
    from csdv_core.download.naip_pc import search_naip_items

    if source == "rest":
        return YearSource(year, "rest")
    try:
        items = search_naip_items(bbox, year=year)
    except ValueError:
        return YearSource(year, "rest")
    return YearSource(year, "pc", list(items), time.perf_counter())


def read_year(
    src: YearSource, epsg: int, bounds: Bounds, box: tuple[float, float, float, float]
) -> tuple[np.ndarray, str, float | None]:
    """One year of a block: ``(4, rows, cols)`` uint8, its date and native metres."""
    from csdv_core.label.naip import read_usda, warp_sources

    if src.source == "rest":
        got = read_usda(src.year, epsg, bounds)
        return got.data, got.date, got.native_m
    if time.perf_counter() - src.found > TOKEN_SECONDS:
        fresh = find_year(src.year, box)
        src.items, src.found = fresh.items, fresh.found
    data, filled = warp_sources(
        [item.assets["image"].href for item in src.items], epsg, bounds
    )
    best = src.items[int(np.argmax(filled))]
    gsd = best.properties.get("gsd")
    return (
        data,
        best.datetime.strftime("%Y-%m-%d"),
        round(float(gsd), 2) if gsd is not None else None,
    )


def _read_block(
    pool: ThreadPoolExecutor,
    sources: list[YearSource],
    epsg: int,
    bounds: Bounds,
    box: tuple[float, float, float, float],
    tries: int = 6,
) -> list[tuple[np.ndarray, str, float | None]]:
    """Every year of a block, tried again after a failed or timed-out read."""
    for attempt in range(1, tries + 1):
        try:
            return list(pool.map(lambda s: read_year(s, epsg, bounds, box), sources))
        except (
            Exception
        ) as error:  # noqa: BLE001 - a dropped connection must not end a long run
            if attempt == tries:
                raise
            logger.warning("read failed (%s), try %d of %d", error, attempt, tries)
            time.sleep(30 * attempt)
            for src in sources:
                # Ask for fresh signed links before the next try.
                src.found = -TOKEN_SECONDS if src.source == "pc" else src.found
    raise RuntimeError("unreachable")


def _peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def point_grid(lon: float, lat: float, buffer_km: float, cell_px: int = 16) -> PredGrid:
    """The map grid of a box of half-width ``buffer_km`` around a point."""
    from pyproj import Transformer

    from csdv_core.download.naip_chm import utm_epsg

    epsg = utm_epsg(lon)
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    half = buffer_km * 1000.0
    return unit_pred_grid((x - half, y - half, x + half, y + half), epsg, cell_px)


def map_box(
    unit: str,
    grid: PredGrid,
    years: Sequence[int],
    out_dir: Path,
    *,
    checkpoint: Path,
    sources: dict[int, str] | None = None,
    block_cells: int = 64,
    halo_cells: int = 16,
    limit_blocks: int | None = None,
    threads: int = 8,
    readers: int = 4,
) -> dict[str, Any]:
    """Map every consecutive pair of years of a box and write the rasters.

    Writes ``prob_<unit>.tif`` and ``agent_<unit>.tif`` (percent and agent
    code per interval, 255 without imagery, bands named ``<dateA>_<dateB>``,
    the layout ``csdv pair patches`` reads), ``checkpoint.txt``,
    ``timing.csv`` (one row per block) and ``run.json``.

    Args:
        unit: Name of the box, used in the file names.
        grid: Map grid on the lattice.
        years: NAIP program years, in order.
        out_dir: Folder for the rasters.
        checkpoint: ``best.pt`` of a training run.
        sources: Catalogue per year (``pc`` or ``rest``) where it is known.
        block_cells: Cells per side of a block's interior.
        halo_cells: Cells read around a block and thrown away.
        limit_blocks: Map only this many blocks near the centre.
        threads: Threads of the model.
        readers: Years read at the same time.

    Returns:
        The content of ``run.json``.
    """
    import pandas as pd
    import torch

    from csdv_core.grid.export import write_cog
    from csdv_core.label.naip import _bbox_4326
    from csdv_core.pairmodel.train import load_checkpoint

    for key, value in GDAL_TIMEOUTS.items():
        os.environ.setdefault(key, value)
    years = [int(y) for y in years]
    checkpoint = Path(checkpoint)
    out_dir = Path(out_dir)
    torch.set_num_threads(threads)
    clock = time.perf_counter()
    cpu = torch.device("cpu")
    model, ckpt = load_checkpoint(checkpoint, cpu)
    mean = np.asarray(ckpt["mean"], "float32")
    std = np.asarray(ckpt["std"], "float32")
    box = _bbox_4326(grid.epsg, grid.bounds)
    found = [find_year(year, box, (sources or {}).get(year)) for year in years]
    logger.info(
        "%s: %d by %d cells, years %s",
        unit,
        grid.rows,
        grid.cols,
        ", ".join(f"{s.year} ({s.source})" for s in found),
    )
    blocks = blocks_of(grid, block_cells, halo_cells)
    if limit_blocks is not None and limit_blocks < len(blocks):
        blocks = central_blocks(blocks, grid, limit_blocks)
    shape = (len(years) - 1, grid.rows, grid.cols)
    prob = np.full(shape, NODATA, dtype="uint8")
    agent = np.full(shape, NODATA, dtype="uint8")
    seen: list[Counter] = [Counter() for _ in years]
    native: list[Counter] = [Counter() for _ in years]
    timing: list[dict[str, Any]] = []
    done = 0
    partial = out_dir / "partial.pkl"
    out_dir.mkdir(parents=True, exist_ok=True)
    if partial.is_file():
        kept = pickle.loads(partial.read_bytes())
        if (
            kept["years"] == years
            and kept["blocks"] == len(blocks)
            and kept["prob"].shape == shape
        ):
            prob, agent, timing = kept["prob"], kept["agent"], kept["timing"]
            seen, native, done = kept["seen"], kept["native"], kept["done"]
            logger.info("%s: resumed after block %d", unit, done)
    with ThreadPoolExecutor(readers) as pool:
        for n, block in enumerate(blocks, start=1):
            if n <= done:
                continue
            t0 = time.perf_counter()
            reads = _read_block(pool, found, grid.epsg, block.bounds, box)
            t1 = time.perf_counter()
            for k, (_, date, metres) in enumerate(reads):
                seen[k][date] += 1
                native[k][metres] += 1
            stack = np.stack([data for data, _, _ in reads])
            maps = predict_stack_maps(model, stack, mean, std, cpu, agents=True)
            t2 = time.perf_counter()
            inner = (
                slice(None),
                slice(block.halo, block.halo + block.rows),
                slice(block.halo, block.halo + block.cols),
            )
            on_map = (
                slice(None),
                slice(block.row, block.row + block.rows),
                slice(block.col, block.col + block.cols),
            )
            prob[on_map] = maps.prob[inner]
            agent[on_map] = maps.agent[inner]
            timing.append(
                {
                    "block": n,
                    "row": block.row,
                    "col": block.col,
                    "px": stack.shape[-1],
                    "read_s": t1 - t0,
                    "model_s": t2 - t1,
                    "peak_gb": _peak_gb(),
                }
            )
            logger.info(
                "block %d of %d: read %.0f s, model %.0f s, peak %.1f GB",
                n,
                len(blocks),
                t1 - t0,
                t2 - t1,
                _peak_gb(),
            )
            kept = {
                "years": years,
                "blocks": len(blocks),
                "prob": prob,
                "agent": agent,
                "timing": timing,
                "seen": seen,
                "native": native,
                "done": n,
            }
            partial.with_suffix(".tmp").write_bytes(pickle.dumps(kept))
            partial.with_suffix(".tmp").replace(partial)
    dates = [c.most_common(1)[0][0] for c in seen]
    intervals = [f"{a}_{b}" for a, b in zip(dates[:-1], dates[1:], strict=True)]
    crs = f"EPSG:{grid.epsg}"
    for name, data, resampling in (
        ("prob", prob, "AVERAGE"),
        ("agent", agent, "NEAREST"),
    ):
        write_cog(
            out_dir / f"{name}_{unit}.tif",
            data,
            crs=crs,
            transform=grid.transform,
            nodata=NODATA,
            resampling=resampling,
            descriptions=intervals,
        )
    (out_dir / "checkpoint.txt").write_text(
        checkpoint.parent.name + "\n", encoding="utf-8"
    )
    table = pd.DataFrame(timing)
    table.to_csv(out_dir / "timing.csv", index=False, float_format="%.3g")
    summary = {
        "unit": unit,
        "checkpoint": checkpoint.parent.name,
        "epsg": grid.epsg,
        "bounds": list(grid.bounds),
        "cells": [grid.rows, grid.cols],
        "years": years,
        "sources": [s.source for s in found],
        "dates": dates,
        "all_dates": [dict(c) for c in seen],
        "native_m": [c.most_common(1)[0][0] for c in native],
        "blocks": len(blocks),
        "block_cells": block_cells,
        "halo_cells": halo_cells,
        "threads": threads,
        "read_s": float(table["read_s"].sum()),
        "model_s": float(table["model_s"].sum()),
        "total_s": time.perf_counter() - clock,
        "peak_gb": _peak_gb(),
    }
    (out_dir / "run.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    partial.unlink(missing_ok=True)
    logger.info(
        "%s: %d blocks, read %.0f s, model %.0f s, total %.0f s, peak %.1f GB",
        unit,
        len(blocks),
        summary["read_s"],
        summary["model_s"],
        summary["total_s"],
        summary["peak_gb"],
    )
    return summary


def _cell_px(checkpoint: Path) -> int:
    """Pixels per side of a map cell of the checkpoint's model."""
    import torch

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return int(ckpt["cell_px"])


def map_unit(
    checkpoint: Path,
    run_dir: Path,
    out_dir: Path,
    *,
    block_cells: int = 64,
    halo_cells: int = 16,
    limit_blocks: int | None = None,
    threads: int = 8,
    readers: int = 4,
) -> dict[str, Any]:
    """Map a unit that has a disturbance run folder, with no mosaic on disk.

    The map is on the unit's grid and years, as ``csdv pair predict`` makes
    it, so the label steps read it. Besides the files of :func:`map_box` it
    writes ``prob_forest_<unit>.tif``: the loss percent set to 0 where the
    unit's forest layer has no forest on the earlier date.

    Args:
        checkpoint: ``best.pt`` of a training run.
        run_dir: Disturbance run folder of the unit, or its exported copy.
        out_dir: Folder for the rasters (the run's ``model`` folder).

    Returns:
        The content of ``run.json``, with ``forest_map`` set to the path of
        the masked map or None when the unit has no forest layer here.
    """
    import rasterio

    from csdv_core.grid.export import write_cog
    from csdv_core.label.inputs import fill_forest_dips, load_unit_inputs

    unit = load_unit_inputs(Path(run_dir))
    out_dir = Path(out_dir)
    done = out_dir / "run.json"
    if done.is_file() and (out_dir / f"prob_{unit.unit}.tif").is_file():
        summary = json.loads(done.read_text(encoding="utf-8"))
        if summary.get("years") == unit.years and limit_blocks is None:
            logger.info("%s: map exists", unit.unit)
        else:
            summary = None
    else:
        summary = None
    grid = unit_pred_grid(unit.grid.bounds, unit.epsg, _cell_px(Path(checkpoint)))
    if summary is None:
        known = {y: s for y, s in unit.sources.items() if s in ("pc", "rest")}
        summary = map_box(
            unit.unit,
            grid,
            unit.years,
            out_dir,
            checkpoint=checkpoint,
            sources=known,
            block_cells=block_cells,
            halo_cells=halo_cells,
            limit_blocks=limit_blocks,
            threads=threads,
            readers=readers,
        )
    forest_path = None
    if unit.has_layers:
        with rasterio.open(out_dir / f"prob_{unit.unit}.tif") as src:
            masked = src.read()
            intervals = list(src.descriptions)
        forest, inside = cells_at_centres(
            fill_forest_dips(unit.layer("forest")), unit.grid.cell_transform, grid
        )
        for k in range(masked.shape[0]):
            band = masked[k]
            band[(band != NODATA) & inside & ~forest[k]] = 0
        forest_path = write_cog(
            out_dir / f"prob_forest_{unit.unit}.tif",
            masked,
            crs=f"EPSG:{grid.epsg}",
            transform=grid.transform,
            nodata=NODATA,
            resampling="AVERAGE",
            descriptions=intervals,
        )
    else:
        logger.warning("%s: no forest layer here, so no masked map", unit.unit)
    summary["forest_map"] = str(forest_path) if forest_path else None
    return summary
