"""csdv_core.recovery.run: the recovery records of a block, unit by unit.

A block is the patch layer of ``csdv pair patches`` (``patches.gpkg``). Its
units (quads) are processed one at a time, in three steps that a batch system
can run as two arrays and one closing job:

1. :func:`fetch_step` reads the unit's height models of every archive year
   into the height store and writes ``fetch.json`` last. It is the only step
   that needs the internet (on CHPC: the data transfer partition).
2. :func:`compute_step` segments crowns, computes the metrics and writes the
   unit's parts of the two tables into the run folder. The status record is
   written last, so a unit without one is simply done again.
3. :func:`collect_step` writes ``runs.parquet`` and ``cost.csv`` from the
   status records of the run.

A patch belongs to one unit, but a patch of a neighbouring unit or of another
interval can lie beside it or on it. Each unit therefore reads the layer's
patches near its own, keeps all of them out of its reference forest, and
counts repeated losses against all of them.

A height store belongs to one patch layer. Both steps stop when the heights on
disk were fetched for other patches of the unit.

Inputs: the patch layer, a height store, a folder of runs. Outputs: the run
folder ``<runs>/<layer>__<key>/`` of :func:`csdv_core.recovery.tables.write_unit`.
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "CHM_SOURCE",
    "NEAR_M",
    "BlockSpec",
    "collect_step",
    "compute_step",
    "fetch_step",
    "layer_units",
    "pending_units",
    "run_id_of",
    "unit_frames",
]

#: Patches of the layer this close to a unit's patches are read with them, m.
#: It covers the ring of the reference forest and the buffer around others.
NEAR_M = 80.0
CHM_SOURCE = "naip-chm-v1 (data.ntsg.umt.edu), window reads"
FETCH_RECORD = "fetch.json"


@dataclass(frozen=True)
class BlockSpec:
    """A block's patch layer and where its recovery run lives.

    Attributes:
        layer_path: The block's ``patches.gpkg``.
        block: Name of the block, the first half of the layer's name.
        store: Folder of the height store (``<store>/<unit>/chm_<year>.tif``).
        runs_root: Folder that holds the run folders.
        biome_layer: Biome layer of ``naipcrowns biomes``, or None.
        biome: One biome for every crown, used when there is no layer.
        gedi: Folder of GEDI shots by unit (``<unit>.parquet`` with
            ``shot_number``, ``time``, ``lon`` and ``lat``), or None. With
            it a run writes the table ``patch_shots``.
    """

    layer_path: Path
    block: str
    store: Path
    runs_root: Path
    biome_layer: Path | None = None
    biome: str | None = None
    gedi: Path | None = None

    @property
    def model(self) -> str:
        """The model that drew the layer, read from its first patch."""
        import pyogrio

        frame = pyogrio.read_dataframe(
            self.layer_path, read_geometry=False, columns=["model"], max_features=1
        )
        return str(frame["model"].iloc[0])

    @property
    def layer(self) -> str:
        """Name of the layer in the tables, ``<block>__<model>``."""
        return f"{self.block}__{self.model}"


def layer_units(layer_path: Path | str) -> Any:
    """Units of a patch layer with their patch counts and areas.

    Returns:
        DataFrame with ``unit``, ``patches`` and ``area_ha``, sorted by unit.
    """
    import pyogrio

    frame = pyogrio.read_dataframe(
        layer_path, read_geometry=False, columns=["unit", "area_ha"]
    )
    out = frame.groupby("unit").agg(
        patches=("area_ha", "size"), area_ha=("area_ha", "sum")
    )
    return out.reset_index().sort_values("unit", ignore_index=True)


def unit_frames(layer_path: Path | str, unit: str) -> tuple[Any, Any]:
    """A unit's patches, and those with the layer's patches near them.

    Args:
        layer_path: The block's ``patches.gpkg``.
        unit: Unit ID.

    Returns:
        ``(own, near)`` in the layer's CRS. ``near`` holds ``own`` first, then
        the patches of other units within :data:`NEAR_M` of the unit's box.

    Raises:
        ValueError: If the layer has no patch of the unit.
    """
    import geopandas as gpd
    import pandas as pd
    import shapely

    own = gpd.read_file(layer_path, where=f"unit = '{unit}'").reset_index(drop=True)
    if own.empty:
        raise ValueError(f"No patch of unit {unit} in {layer_path}")
    west, south, east, north = own.total_bounds
    box = (west - NEAR_M, south - NEAR_M, east + NEAR_M, north + NEAR_M)
    around = gpd.read_file(layer_path, bbox=box)
    others = around[around["unit"] != unit]
    if len(others):
        reach = shapely.union_all(own.geometry.buffer(NEAR_M).values)
        others = others[others.geometry.intersects(reach)]
    near = pd.concat([own, others], ignore_index=True)
    return own, gpd.GeoDataFrame(near, geometry="geometry", crs=own.crs)


def _unit_grid(unit: str, own: Any) -> tuple[Any, int, tuple[float, ...]]:
    """The unit's grid, its UTM zone and its extent in degrees."""
    from rasterio.warp import transform_bounds

    from csdv_core.download.naip_chm import utm_epsg
    from csdv_core.recovery.grid import CELL_M, unit_grid

    west, _, east, _ = own.to_crs(4326).total_bounds
    epsg = utm_epsg(float(west + east) / 2)
    grid = unit_grid(unit, own, epsg)
    extent = (
        grid.col0 * CELL_M,
        (grid.row1 - grid.n_rows) * CELL_M,
        (grid.col0 + grid.n_cols) * CELL_M,
        grid.row1 * CELL_M,
    )
    lonlat = transform_bounds(f"EPSG:{epsg}", "EPSG:4326", *extent)
    return grid, epsg, tuple(float(v) for v in lonlat)


def _other_patches(store: Path, grid: Any, *, need_cells: bool = True) -> list[int]:
    """Years on disk whose raster was made for other patches of the unit."""
    from csdv_core.recovery.fetch import matches_grid, years_on_disk

    return [
        year
        for year in years_on_disk(store, grid.unit)
        if not matches_grid(store, grid, year, need_cells=need_cells)
    ]


def _refuse(unit: str, store: Path, years: list[int]) -> RuntimeError:
    return RuntimeError(
        f"Unit {unit}: the heights of {years} in {store} were fetched for other "
        "patches. A patch layer needs a height store of its own"
    )


def _network() -> tuple[int, int] | None:
    """Bytes downloaded and requests made since the count was reset, if known."""
    try:
        from osgeo import gdal
    except ImportError:
        return None
    stats = json.loads(gdal.NetworkStatsGetAsSerializedJSON() or "{}")
    get = (stats.get("methods") or {}).get("GET") or {}
    return int(get.get("downloaded_bytes", 0)), int(get.get("count", 0))


def _write_json(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(record, indent=2, default=str) + "\n")
    part.replace(path)


def fetch_step(
    spec: BlockSpec,
    unit: str,
    *,
    years: Sequence[int] | None = None,
    contact: str = "",
    attempts: int = 6,
    overwrite: bool = False,
    reuse: Path | None = None,
) -> dict[str, Any]:
    """Fetch a unit's height models of every archive year.

    A year that fails after ``attempts`` reads of a window does not stop the
    others. The record ``fetch.json`` is written only when every year is on
    disk, so a second call reads what is missing and nothing else.

    Args:
        spec: The block.
        unit: Unit ID.
        years: Keep only these program years. Default: every archive year.
        contact: An address for the archive's operators, added to the
            User-Agent of the reads.
        attempts: Reads of a window before a year is given up.
        overwrite: Fetch again what is on disk.
        reuse: Height store of another patch layer on the same units. Cells it
            holds are copied and not read from the archive.

    Returns:
        The fetch record.

    Raises:
        RuntimeError: If a year could not be read (the record is not written),
            or the heights on disk belong to other patches.
    """
    from csdv_core.download.naip_chm import items_by_year, search_chm_items
    from csdv_core.recovery.fetch import USER_AGENT, fetch_year

    record_path = Path(spec.store) / unit / FETCH_RECORD
    own, _ = unit_frames(spec.layer_path, unit)
    grid, _, lonlat = _unit_grid(unit, own)
    if not overwrite and (years_off := _other_patches(spec.store, grid)):
        raise _refuse(unit, spec.store, years_off)
    if record_path.exists() and not overwrite:
        logger.info("Unit %s: fetched already (%s)", unit, record_path)
        return json.loads(record_path.read_text())
    try:
        from osgeo import gdal

        gdal.SetConfigOption("CPL_VSIL_NETWORK_STATS_ENABLED", "YES")
        gdal.NetworkStatsReset()
    except ImportError:
        pass
    agent = f"{USER_AGENT}; contact {contact}" if contact else USER_AGENT
    by_year = items_by_year(search_chm_items(lonlat, years=years))
    if not by_year:
        raise RuntimeError(f"Unit {unit}: the archive has no height model here")
    logger.info("Unit %s: archive years %s", unit, ", ".join(map(str, by_year)))
    start = time.perf_counter()
    done, failed = [], []
    for year, items in by_year.items():
        try:
            done.append(
                fetch_year(
                    items,
                    grid,
                    year,
                    spec.store,
                    overwrite=overwrite,
                    attempts=attempts,
                    user_agent=agent,
                    reuse=reuse,
                )
            )
        except Exception as error:  # noqa: BLE001 - one year must not stop the rest
            logger.error("Unit %s, %d: fetch failed: %s", unit, year, error)
            failed.append(year)
    if failed:
        raise RuntimeError(f"Unit {unit}: years {failed} could not be read")
    network = _network()
    record = {
        "unit": unit,
        "years": [d.year for d in done],
        "cells": len(grid.cells),
        "cells_reused": int(sum(d.cells_reused for d in done)),
        "fetched_ha": round(grid.fetched_ha),
        "seconds": round(time.perf_counter() - start, 1),
        "years_read_now": [d.year for d in done if not d.skipped],
        "network_mb": None if network is None else round(network[0] / 1e6, 1),
        "requests": None if network is None else network[1],
        "disk_mb": round(sum(d.file_bytes for d in done) / 1e6, 1),
        "tiles": int(sum(len(items) for items in by_year.values())),
        "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    _write_json(record_path, record)
    logger.info(
        "Unit %s: %d years, %s MB over the network, %.0f MB on disk, %.0f s",
        unit,
        len(done),
        record["network_mb"],
        record["disk_mb"],
        record["seconds"],
    )
    return record


def run_id_of(spec: BlockSpec, settings: Any | None = None) -> str:
    """The run ID of a block under the code and settings of this process."""
    from csdv_core.recovery.metrics import MetricSettings
    from csdv_core.recovery.version import run_key, run_versions

    chosen = (settings or MetricSettings()).as_dict()
    return f"{spec.layer}__{run_key(chosen, run_versions())}"


def pending_units(spec: BlockSpec, run_id: str) -> Any:
    """Every unit of the layer with the state of its fetch and its tables.

    Returns:
        The frame of :func:`layer_units` with two more columns, ``fetched``
        and ``done``.
    """
    frame = layer_units(spec.layer_path)
    run_dir = Path(spec.runs_root) / run_id
    frame["fetched"] = [
        (Path(spec.store) / u / FETCH_RECORD).exists() for u in frame["unit"]
    ]
    frame["done"] = [(run_dir / "status" / f"{u}.json").exists() for u in frame["unit"]]
    return frame


def _patch_biomes(own: Any, lonlat: tuple[float, ...], layer: Any, biome: Any) -> Any:
    """Biome and model biome at a point inside each patch."""
    import numpy as np
    import pandas as pd
    from naipcrowns.agb import model_biomes
    from naipcrowns.national.biomes import crown_biomes

    if layer is None:
        names = np.array([biome] * len(own), dtype=object)
    else:
        points = own.geometry.representative_point()
        names = crown_biomes(
            points.x.to_numpy(), points.y.to_numpy(), own.crs, lonlat, layer
        )
    model, _ = model_biomes(np.asarray(names, dtype=object))
    return pd.DataFrame(
        {"patch_id": own["patch_id"].to_numpy(), "biome": names, "model_biome": model}
    )


def _unit_shots(folder: Path, own: Any, unit: str, epsg: int) -> Any:
    """GEDI shots on the ground of a unit's patches, in the unit's grid CRS.

    Reads the file of the unit and those of the other quads its patches
    reach into. A quad without a file has no shots.

    Returns:
        DataFrame with ``shot_number``, ``time``, ``x`` and ``y``.
    """
    import pandas as pd
    from pyproj import Transformer

    names = {unit}
    if "units" in own.columns:
        for value in own["units"].dropna().unique():
            names.update(str(value).split("+"))
    parts = [
        pd.read_parquet(path, columns=["shot_number", "time", "lon", "lat"])
        for path in (Path(folder) / f"{name}.parquet" for name in sorted(names))
        if path.exists()
    ]
    if not parts:
        return pd.DataFrame({"shot_number": [], "time": [], "x": [], "y": []})
    shots = pd.concat(parts, ignore_index=True).drop_duplicates("shot_number")
    to_grid = Transformer.from_crs(4326, epsg, always_xy=True)
    shots["x"], shots["y"] = to_grid.transform(
        shots["lon"].to_numpy(), shots["lat"].to_numpy()
    )
    return shots[["shot_number", "time", "x", "y"]]


def compute_step(
    spec: BlockSpec,
    unit: str,
    *,
    settings: Any | None = None,
    expect_run_id: str | None = None,
    need_fetch_record: bool = True,
    overwrite: bool = False,
) -> Path:
    """Crowns, metrics and the two table parts of one unit.

    Args:
        spec: The block.
        unit: Unit ID.
        settings: Metric settings. Default: :class:`~.metrics.MetricSettings`.
        expect_run_id: The run ID the caller planned with. A different ID
            here means that code which decides the numbers (:mod:`.version`)
            changed between planning and running.
        need_fetch_record: Refuse a unit whose ``fetch.json`` is missing.
        overwrite: Compute again a unit that has a status record.

    Returns:
        Path of the unit's status record.

    Raises:
        RuntimeError: If the run ID differs from ``expect_run_id``, or the
            unit's height models are not complete or belong to other patches.
        ValueError: If neither a biome layer nor a biome is given.
    """
    import pandas as pd
    import rasterio

    from csdv_core.recovery import tables
    from csdv_core.recovery.crowns import segment_year
    from csdv_core.recovery.fetch import cell_table, year_path, years_on_disk
    from csdv_core.recovery.metrics import MetricSettings, shot_records
    from csdv_core.recovery.version import run_key, run_versions

    chosen = settings or MetricSettings()
    versions = run_versions()
    layer_name = spec.layer
    run_id = f"{layer_name}__{run_key(chosen.as_dict(), versions)}"
    if expect_run_id and run_id != expect_run_id:
        raise RuntimeError(
            f"The run ID is {run_id}, not {expect_run_id}: the code or the "
            "settings changed since the run was planned"
        )
    run_dir = Path(spec.runs_root) / run_id
    status = run_dir / "status" / f"{unit}.json"
    if status.exists() and not overwrite:
        logger.info("Unit %s: done already (%s)", unit, status)
        return status
    fetch_record: dict[str, Any] = {}
    record_path = Path(spec.store) / unit / FETCH_RECORD
    if record_path.exists():
        fetch_record = json.loads(record_path.read_text())
    elif need_fetch_record:
        raise RuntimeError(f"Unit {unit}: no {record_path}, fetch it first")
    years = years_on_disk(spec.store, unit)
    if not years:
        raise RuntimeError(f"Unit {unit}: no height model in {spec.store}")
    if spec.biome_layer is None and spec.biome is None:
        raise ValueError("Give a biome layer or a biome name")
    biome_layer = None
    if spec.biome_layer is not None:
        from naipcrowns.national.biomes import load_biome_layer

        biome_layer = load_biome_layer(spec.biome_layer)

    own, near = unit_frames(spec.layer_path, unit)
    grid, epsg, lonlat = _unit_grid(unit, own)
    years_off = _other_patches(spec.store, grid, need_cells=need_fetch_record)
    if years_off:
        raise _refuse(unit, spec.store, years_off)
    own_utm, near_utm = own.to_crs(epsg), near.to_crs(epsg)
    key = run_id.rsplit("__", 1)[-1]
    crowns: dict[int, Any] = {}
    ring_crowns: dict[int, Any] = {}
    cells = {year: cell_table(spec.store, unit, year) for year in years}
    start = time.perf_counter()
    with contextlib.ExitStack() as stack:
        datasets = {
            year: stack.enter_context(rasterio.open(year_path(spec.store, unit, year)))
            for year in years
        }
        for year in years:
            kept = Path(spec.store) / unit / f"crowns_{key}_{year}.parquet"
            kept_ring = kept.with_name(f"ring_crowns_{key}_{year}.parquet")
            if kept.exists() and kept_ring.exists() and not overwrite:
                crowns[year] = pd.read_parquet(kept)
                ring_crowns[year] = pd.read_parquet(kept_ring)
                continue
            crowns[year], ring_crowns[year] = segment_year(
                datasets[year],
                grid,
                own_utm,
                year,
                biome_layer=biome_layer,
                biome=spec.biome,
                lonlat_bounds=lonlat,
            )
            # The table of the patches is written last: it marks the year done.
            for path, table in ((kept_ring, ring_crowns[year]), (kept, crowns[year])):
                part = path.with_name(path.name + ".part")
                table.to_parquet(part, index=False)
                part.replace(path)
        crown_seconds = time.perf_counter() - start
        start = time.perf_counter()
        raw_years, raw_patches, _, raw_shots = shot_records(
            datasets,
            grid,
            near_utm,
            crowns=crowns,
            ring_crowns=ring_crowns,
            cells=cells,
            only=own["patch_id"].tolist(),
            settings=chosen,
            shots=(
                None if spec.gedi is None else _unit_shots(spec.gedi, own, unit, epsg)
            ),
        )
        metric_seconds = time.perf_counter() - start

    if raw_years.empty:
        # No height on any patch: a status record without parts, which the
        # release skips, so the unit is not asked for again.
        logger.warning("Unit %s: no patch has a height in any year", unit)
        patch_years = patches = None
    else:
        repeats = tables.repeat_table(near)
        repeats = repeats[repeats["patch_id"].isin(set(own["patch_id"]))]
        patch_years = tables.patch_years_table(
            raw_years,
            raw_patches,
            own,
            repeats,
            layer=layer_name,
            unit=unit,
            run_id=run_id,
        )
        patches = tables.patches_table(
            patch_years,
            raw_patches,
            own,
            repeats,
            layer=layer_name,
            block=spec.block,
            run_id=run_id,
            biomes=_patch_biomes(own, lonlat, biome_layer, spec.biome),
        )
    models = (
        []
        if patch_years is None
        else sorted(patch_years["chm_model"].dropna().unique().tolist())
    )
    extra = {
        "layer_patches": int(len(own)),
        "near_patches": int(len(near) - len(own)),
        "years": [int(y) for y in years],
        "crowns": int(sum(len(c) for c in crowns.values())),
        "crown_seconds": round(crown_seconds, 1),
        "metric_seconds": round(metric_seconds, 1),
        "chm_models": models,
        "patch_threshold": _first(own, "threshold"),
        "patch_grow": _first(own, "grow"),
        "versions": versions,
        "settings": chosen.as_dict(),
        "fetch": {
            k: fetch_record.get(k)
            for k in ("seconds", "network_mb", "requests", "disk_mb", "cells", "tiles")
        },
    }
    if patch_years is None:
        _write_json(
            status,
            {
                "unit": unit,
                "patches": 0,
                "patch_years": 0,
                "seconds": round(crown_seconds + metric_seconds, 1),
                "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
                **extra,
            },
        )
        return status
    return tables.write_unit(
        run_dir,
        unit,
        patch_years,
        patches,
        seconds=crown_seconds + metric_seconds,
        extra=extra,
        shots=(
            None
            if spec.gedi is None
            else tables.patch_shots_table(
                raw_shots, layer=layer_name, unit=unit, run_id=run_id
            )
        ),
    )


def _first(frame: Any, column: str) -> Any:
    if column not in frame.columns or frame.empty:
        return None
    value = frame[column].iloc[0]
    return None if value is None else float(value)


@dataclass(frozen=True)
class Collected:
    """What a run holds after :func:`collect_step`.

    Attributes:
        run_dir: The run folder.
        units_done: Units with a status record.
        units_missing: Units of the layer without one.
        n_patches: Rows of ``patches`` in the run.
        n_patch_years: Rows of ``patch_years`` in the run.
        core_hours: Compute time of the units, hours of one core.
        network_gb: Bytes the fetches moved, where they were counted.
        disk_gb: Size of the height models on disk.
    """

    run_dir: Path
    units_done: list[str]
    units_missing: list[str]
    n_patches: int
    n_patch_years: int
    core_hours: float
    network_gb: float
    disk_gb: float


def collect_step(spec: BlockSpec, run_id: str, *, note: str = "") -> Collected:
    """Write ``runs.parquet`` and ``cost.csv`` of a run from its status records.

    Args:
        spec: The block.
        run_id: The run.
        note: A line for the run's row.

    Returns:
        Counts and costs of the run.

    Raises:
        FileNotFoundError: If no unit of the run has a status record.
    """
    import pandas as pd

    from csdv_core.recovery import tables

    run_dir = Path(spec.runs_root) / run_id
    records = [
        json.loads(p.read_text()) for p in sorted((run_dir / "status").glob("*.json"))
    ]
    if not records:
        raise FileNotFoundError(f"No status record in {run_dir}")
    done = [r["unit"] for r in records]
    wanted = layer_units(spec.layer_path)["unit"].tolist()
    missing = [u for u in wanted if u not in set(done)]
    rows = []
    for r in records:
        fetch = r.get("fetch") or {}
        rows.append(
            {
                "unit": r["unit"],
                "patches": r.get("patches"),
                "patch_years": r.get("patch_years"),
                "years": len(r.get("years") or []),
                "crowns": r.get("crowns"),
                "fetch_seconds": fetch.get("seconds"),
                "network_mb": fetch.get("network_mb"),
                "requests": fetch.get("requests"),
                "disk_mb": fetch.get("disk_mb"),
                "cells": fetch.get("cells"),
                "crown_seconds": r.get("crown_seconds"),
                "metric_seconds": r.get("metric_seconds"),
            }
        )
    cost = pd.DataFrame(rows)
    cost.to_csv(run_dir / "cost.csv", index=False)
    first = records[0]
    # Units of one run can come from several commits, because a commit that
    # leaves the numbers alone does not rename the run. Name them all.
    versions = dict(first["versions"])
    for name in ("csdv_commit", "naipcrowns_commit"):
        found = {str((r.get("versions") or {}).get(name)) for r in records}
        versions[name] = ", ".join(sorted(found))
    years = sorted({int(y) for r in records for y in (r.get("years") or [])})
    models = sorted({m for r in records for m in (r.get("chm_models") or [])})
    n_patches = int(cost["patches"].fillna(0).sum())
    n_years = int(cost["patch_years"].fillna(0).sum())
    text = note
    if missing:
        text = (
            f"{text} {len(missing)} of {len(wanted)} units are not in the run."
        ).strip()
    tables.runs_row(
        run_id=run_id,
        layer=spec.layer,
        block=spec.block,
        model=spec.model,
        patch_threshold=first.get("patch_threshold"),
        patch_grow=first.get("patch_grow"),
        units=done,
        n_patches=n_patches,
        n_patch_years=n_years,
        years=years,
        chm_source=CHM_SOURCE,
        chm_models=models,
        versions=versions,
        settings=first["settings"],
        note=text,
    ).to_parquet(run_dir / "runs.parquet", index=False)

    def total(column: str) -> float:
        return float(pd.to_numeric(cost[column], errors="coerce").fillna(0).sum())

    result = Collected(
        run_dir=run_dir,
        units_done=done,
        units_missing=missing,
        n_patches=n_patches,
        n_patch_years=n_years,
        core_hours=(total("crown_seconds") + total("metric_seconds")) / 3600,
        network_gb=total("network_mb") / 1e3,
        disk_gb=total("disk_mb") / 1e3,
    )
    logger.info("Run %s: %s", run_id, {**asdict(result), "run_dir": str(run_dir)})
    return result
