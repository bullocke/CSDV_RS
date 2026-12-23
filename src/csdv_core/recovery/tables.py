"""csdv_core.recovery.tables: the recovery tables of a unit, from raw records.

:mod:`.metrics` gives raw measures per patch and year. This module adds what
follows from them and from the patch layer, and writes the result in the
form of ``csdv_core/config/recovery_columns.yaml``:

* ``patch_years``: the role of each year against the patch's interval, the
  ratios to the before year, the height relative to the reference forest,
  the growth rate, and the flag of a later loss on the same ground.
* ``patches``: the columns of the patch layer, the date bracket, shape
  numbers, the values of the before, after and last year, their differences
  and the recovery numbers.
* ``runs``: one row that names the code, the settings and the inputs.

A unit is written as two Parquet parts and a status record that is written
last, so a restart computes only the units without one.

Inputs: the two frames of :func:`csdv_core.recovery.metrics.unit_records`
and the unit's patches from the layer. Outputs: DataFrames and files.
"""

from __future__ import annotations

import json
import logging
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from csdv_core.recovery import schema

logger = logging.getLogger(__name__)

__all__ = [
    "git_state",
    "patch_shots_table",
    "patch_years_table",
    "patches_table",
    "repeat_table",
    "runs_row",
    "write_unit",
]

#: Values of the before, after and last year copied into ``patches``.
_STATE = [
    "crown_fraction",
    "chm_mean",
    "chm_p90",
    "crown_count",
    "agb_mg_ha",
    "rel_height",
    "rel_agb",
]
#: After year minus before year, as ``d_<name>``.
_CHANGE = [
    "crown_fraction",
    "gap_fraction",
    "height_p90",
    "height_mean",
    "chm_mean",
    "chm_p90",
    "crown_p90",
    "crown_count",
    "edge_density",
    "agb_mg_ha",
]


def git_state(path: Path | str) -> str:
    """Commit of the repository that holds ``path``, with ``+dirty`` if changed.

    Returns ``unknown`` when ``path`` is not in a git repository.
    """
    folder = Path(path)
    folder = folder if folder.is_dir() else folder.parent
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short=10", "HEAD"],
            cwd=folder,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        changed = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=folder,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit}+dirty" if changed else commit


def repeat_table(patches: Any) -> Any:
    """Later and earlier losses on the ground of each patch.

    Args:
        patches: GeoDataFrame of a layer's patches in a projected CRS, with
            ``patch_id``, ``date_a`` and ``date_b``.

    Returns:
        DataFrame with ``patch_id``, ``repeat_share`` (share of the patch's
        area under patches of a later interval), ``repeat_date_a`` (first
        date of the earliest of them), ``prior_share`` (the same share for
        earlier intervals) and ``later_mapped`` (whether any patch of the
        frame belongs to a later interval, so that a later loss on the
        patch's ground could have been mapped).
    """
    import pandas as pd
    import shapely

    geoms = patches.geometry.values
    tree = shapely.STRtree(geoms)
    left, right = tree.query(geoms, predicate="intersects")
    date_a = pd.to_datetime(patches["date_a"]).to_numpy()
    date_b = pd.to_datetime(patches["date_b"]).to_numpy()
    later: dict[int, list[int]] = {}
    earlier: dict[int, list[int]] = {}
    for i, j in zip(left, right, strict=True):
        if i == j:
            continue
        if date_a[j] >= date_b[i]:
            later.setdefault(int(i), []).append(int(j))
        elif date_b[j] <= date_a[i]:
            earlier.setdefault(int(i), []).append(int(j))
    rows = []
    last_start = date_a.max() if len(date_a) else None
    for i, geom in enumerate(geoms):
        area = geom.area
        row: dict[str, Any] = {
            "patch_id": patches["patch_id"].iloc[i],
            "repeat_share": 0.0,
            "repeat_date_a": None,
            "prior_share": 0.0,
            "later_mapped": bool(last_start >= date_b[i]),
        }
        for key, found in (
            ("repeat_share", later.get(i)),
            ("prior_share", earlier.get(i)),
        ):
            if not found or area <= 0:
                continue
            overlap = shapely.intersection(geom, shapely.union_all(geoms[found])).area
            row[key] = float(overlap / area)
        if row["repeat_share"] > 0:
            row["repeat_date_a"] = pd.Timestamp(min(date_a[j] for j in later[i])).date()
        rows.append(row)
    return pd.DataFrame(rows)


def _ratio(top: Any, bottom: Any) -> Any:
    bottom = bottom.where(bottom > 0)
    return top / bottom


def patch_years_table(
    raw_years: Any,
    raw_patches: Any,
    layer_patches: Any,
    repeats: Any,
    *,
    layer: str,
    unit: str,
    run_id: str,
) -> Any:
    """The ``patch_years`` table of a unit.

    Args:
        raw_years: Year rows of :func:`csdv_core.recovery.metrics.unit_records`.
        raw_patches: Its patch rows (before and after year).
        layer_patches: The unit's patches with ``patch_id``, ``date_a``, ``date_b``.
        repeats: :func:`repeat_table` of the layer's patches.
        layer: Name of the patch layer.
        unit: Unit ID.
        run_id: Run ID.

    Returns:
        DataFrame in the form of the column file, sorted by patch and year.
    """
    import pandas as pd

    frame = raw_years.copy()
    info = (
        layer_patches[["patch_id", "date_a", "date_b"]]
        .merge(raw_patches[["patch_id", "pre_year"]], on="patch_id", how="left")
        .merge(repeats[["patch_id", "repeat_date_a"]], on="patch_id", how="left")
    )
    info["date_a"] = pd.to_datetime(info["date_a"])
    info["date_b"] = pd.to_datetime(info["date_b"])
    info["date_best"] = info["date_a"] + (info["date_b"] - info["date_a"]) / 2
    frame = frame.merge(info, on="patch_id", how="left").sort_values(
        ["patch_id", "year"]
    )
    frame = frame.reset_index(drop=True)
    year_a = frame["date_a"].dt.year
    year_b = frame["date_b"].dt.year
    frame["date_role"] = np.select(
        [
            frame["year"] < year_a,
            frame["year"] == year_a,
            frame["year"] < year_b,
            frame["year"] == year_b,
        ],
        ["earlier", "pre", "inside", "post"],
        default="monitor",
    )
    frame["years_since_dist"] = frame["year"] - year_b
    image = pd.to_datetime(frame["image_date"], errors="coerce")
    frame["years_since_loss"] = (image - frame["date_best"]).dt.days / 365.25
    frame["rel_height"] = _ratio(frame["chm_mean"], frame["ref_chm_mean"])
    frame["rel_cover"] = _ratio(frame["crown_fraction"], frame["ref_cover"])
    frame["rel_agb"] = _ratio(frame["agb_mg_ha"], frame["ref_agb_mg_ha"])

    before = frame.loc[
        frame["year"] == frame["pre_year"],
        ["patch_id", "chm_p90", "crown_fraction", "agb_mg_ha"],
    ].rename(
        columns={
            "chm_p90": "_pre_p90",
            "crown_fraction": "_pre_cover",
            "agb_mg_ha": "_pre_agb",
        }
    )
    frame = frame.merge(before, on="patch_id", how="left")
    frame["height_recovery"] = _ratio(frame["chm_p90"], frame["_pre_p90"])
    frame["cover_recovery"] = _ratio(frame["crown_fraction"], frame["_pre_cover"])
    frame["agb_recovery"] = _ratio(frame["agb_mg_ha"], frame["_pre_agb"])

    same = frame["patch_id"] == frame["patch_id"].shift()
    years_between = (image - image.shift()).dt.days / 365.25
    unusable = frame["chm_flag"].isin(["low", "partial"])
    clean = ~unusable & ~unusable.shift(fill_value=False)
    rate = (frame["chm_p90"] - frame["chm_p90"].shift()) / years_between.where(
        years_between > 0
    )
    frame["height_growth_rate"] = rate.where(same & clean)

    repeat = pd.to_datetime(frame["repeat_date_a"], errors="coerce")
    frame["repeat_dist_flag"] = (repeat.notna() & (image > repeat)).astype(bool)
    frame["layer"] = layer
    frame["unit"] = unit
    frame["run_id"] = run_id
    keep = [c for c in schema.column_names("patch_years") if c in frame.columns]
    return schema.conform(frame[keep], "patch_years")


def patches_table(
    patch_years: Any,
    raw_patches: Any,
    layer_patches: Any,
    repeats: Any,
    *,
    layer: str,
    block: str,
    run_id: str,
    biomes: Any | None = None,
) -> Any:
    """The ``patches`` table of a unit.

    Args:
        patch_years: The unit's ``patch_years`` table.
        raw_patches: Patch rows of :func:`csdv_core.recovery.metrics.unit_records`.
        layer_patches: GeoDataFrame of the unit's patches as in the layer
            (EPSG:5070), with every column of the layer.
        repeats: :func:`repeat_table` of the layer's patches.
        layer: Name of the patch layer.
        block: Block of the layer.
        run_id: Run ID.
        biomes: DataFrame with ``patch_id``, ``biome`` and ``model_biome``,
            or None.

    Returns:
        GeoDataFrame in the form of the column file. A patch without a height
        in any year keeps its layer columns and has empty records.
    """
    import pandas as pd

    frame = layer_patches.copy()
    crs = frame.crs
    frame["layer"] = layer
    frame["block"] = block
    frame["run_id"] = run_id
    date_a = pd.to_datetime(frame["date_a"])
    date_b = pd.to_datetime(frame["date_b"])
    frame["date_lo"] = date_a
    frame["date_hi"] = date_b
    frame["date_best"] = date_a + (date_b - date_a) / 2
    frame["date_source"] = "naip_interval"
    area = frame.geometry.area
    frame["perimeter_m"] = frame.geometry.length
    frame["shape_index"] = frame["perimeter_m"] / (2.0 * np.sqrt(np.pi * area))
    bounds = frame.geometry.bounds
    box_area = (bounds["maxx"] - bounds["minx"]) * (bounds["maxy"] - bounds["miny"])
    frame["bbox_fill"] = area / box_area.where(box_area > 0)
    frame["outline_parts"] = frame.geometry.count_geometries()
    if "lon" not in frame.columns or "lat" not in frame.columns:
        points = frame.geometry.representative_point().to_crs(4326)
        frame["lon"] = points.x
        frame["lat"] = points.y
    frame = frame.merge(raw_patches, on="patch_id", how="left")
    frame = frame.merge(repeats, on="patch_id", how="left")
    # Code list "Additional Disturbance": 1 present, 0 none, 9 not assessed.
    frame["repeat_code"] = np.select(
        [
            (frame["repeat_share"] > 0).to_numpy(dtype=bool),
            frame["later_mapped"].fillna(False).to_numpy(dtype=bool),
        ],
        [1, 0],
        default=9,
    )
    if biomes is not None:
        frame = frame.merge(biomes, on="patch_id", how="left")

    years = patch_years
    for role, column in (
        ("pre", "pre_year"),
        ("post", "post_year"),
        ("last", "last_year"),
    ):
        picked = frame[["patch_id", column]].dropna().rename(columns={column: "year"})
        picked["year"] = picked["year"].astype("int64")
        values = picked.merge(
            years.astype({"year": "int64"}), on=["patch_id", "year"], how="left"
        )
        wanted = sorted(set(_STATE) | set(_CHANGE) | {"newgap_cover", "image_date"})
        renamed = values[["patch_id", *wanted]].rename(
            columns={name: f"_{role}_{name}" for name in wanted}
        )
        frame = frame.merge(renamed, on="patch_id", how="left")
    for name in _STATE:
        for role in ("pre", "post", "last"):
            frame[f"{role}_{name}"] = frame[f"_{role}_{name}"]
    for name in _CHANGE:
        frame[f"d_{name}"] = pd.to_numeric(frame[f"_post_{name}"], errors="coerce") - (
            pd.to_numeric(frame[f"_pre_{name}"], errors="coerce")
        )
    frame["pre_date"] = frame["_pre_image_date"]
    frame["post_date"] = frame["_post_image_date"]
    year_b = date_b.dt.year.to_numpy()
    frame["years_since_dist_last"] = frame["last_year"] - year_b
    numeric = {
        name: pd.to_numeric(frame[name], errors="coerce").astype("float64")
        for name in (
            "pre_chm_p90",
            "last_chm_p90",
            "pre_crown_fraction",
            "post_crown_fraction",
            "last_crown_fraction",
            "pre_agb_mg_ha",
            "last_agb_mg_ha",
            "post_chm_mean",
            "last_chm_mean",
        )
    }
    frame["height_recovery_last"] = _ratio(
        numeric["last_chm_p90"], numeric["pre_chm_p90"]
    )
    frame["cover_recovery_last"] = _ratio(
        numeric["last_crown_fraction"], numeric["pre_crown_fraction"]
    )
    frame["agb_recovery_last"] = _ratio(
        numeric["last_agb_mg_ha"], numeric["pre_agb_mg_ha"]
    )
    frame["height_regained_m"] = numeric["last_chm_mean"] - numeric["post_chm_mean"]
    frame["cover_regained"] = (
        numeric["last_crown_fraction"] - numeric["post_crown_fraction"]
    )
    frame["newgap_cover_last"] = frame["_last_newgap_cover"]
    no_later = (
        ~(frame["last_year"] > frame["post_year"]).fillna(False).to_numpy(dtype=bool)
    )
    for name in ("height_regained_m", "cover_regained"):
        frame.loc[no_later, name] = np.nan

    keep = [c for c in schema.column_names("patches") if c in frame.columns]
    import geopandas as gpd

    out = gpd.GeoDataFrame(frame[keep], geometry="geometry", crs=crs)
    return schema.conform(out, "patches")


def patch_shots_table(raw_shots: Any, *, layer: str, unit: str, run_id: str) -> Any:
    """The ``patch_shots`` table of a unit.

    Args:
        raw_shots: Shot rows of :func:`csdv_core.recovery.metrics.shot_records`.
        layer: Name of the patch layer.
        unit: Unit ID.
        run_id: Run ID.

    Returns:
        DataFrame in the form of the column file, sorted by patch and shot.
    """
    frame = raw_shots.copy()
    frame["layer"] = layer
    frame["unit"] = unit
    frame["run_id"] = run_id
    if len(frame):
        frame = frame.sort_values(["patch_id", "shot_number"]).reset_index(drop=True)
    return schema.conform(frame, "patch_shots")


def runs_row(
    *,
    run_id: str,
    layer: str,
    block: str,
    model: str,
    patch_threshold: int | None,
    patch_grow: int | None,
    units: Sequence[str],
    n_patches: int,
    n_patch_years: int,
    years: Sequence[int],
    chm_source: str,
    chm_models: Sequence[str],
    versions: Mapping[str, Any],
    settings: Mapping[str, Any],
    note: str = "",
) -> Any:
    """One row of the ``runs`` table.

    Args:
        run_id: Run ID, the layer and the key of :mod:`.version`.
        layer: Patch layer.
        block: Block of the layer.
        model: Pair model of the layer.
        patch_threshold: Probability a core cell needs.
        patch_grow: Probability a cell needs to join a patch.
        units: Units in the run.
        n_patches: Patches in the run.
        n_patch_years: Rows of ``patch_years`` in the run.
        years: Image years in the run.
        chm_source: Source of the height models.
        chm_models: Checkpoints of the height models read.
        versions: ``csdv_commit``, ``naipcrowns_version``, ``naipcrowns_commit``,
            ``segmentation_key``, ``allometry_key`` and ``k``.
        settings: The metric settings.
        note: Free text.

    Returns:
        A one-row DataFrame in the form of the column file.
    """
    import pandas as pd

    columns_version, protocol_version = schema.schema_version()
    row = {
        "run_id": run_id,
        "layer": layer,
        "block": block,
        "model": model,
        "patch_threshold": patch_threshold,
        "patch_grow": patch_grow,
        "n_units": len(units),
        "n_patches": n_patches,
        "n_patch_years": n_patch_years,
        "years": ",".join(str(y) for y in sorted(years)),
        "chm_source": chm_source,
        "chm_models": ",".join(sorted({m for m in chm_models if m})),
        "csdv_commit": versions.get("csdv_commit"),
        "naipcrowns_version": versions.get("naipcrowns_version"),
        "naipcrowns_commit": versions.get("naipcrowns_commit"),
        "segmentation_key": versions.get("segmentation_key"),
        "allometry_key": versions.get("allometry_key"),
        "k": versions.get("k"),
        "columns_version": columns_version,
        "protocol_version": protocol_version,
        "settings": json.dumps(dict(settings), sort_keys=True),
        "config_hash": run_id.rsplit("__", 1)[-1],
        "processed_at": datetime.now(UTC),
        "note": note,
    }
    return schema.conform(pd.DataFrame([row]), "runs")


def write_unit(
    run_dir: Path | str,
    unit: str,
    patch_years: Any,
    patches: Any,
    *,
    seconds: float | None = None,
    extra: Mapping[str, Any] | None = None,
    shots: Any | None = None,
) -> Path:
    """Write a unit's parts and, last, its status record.

    Args:
        run_dir: Folder of the run.
        unit: Unit ID.
        patch_years: The unit's ``patch_years`` table.
        patches: The unit's ``patches`` table.
        seconds: Compute time of the unit, for the status record.
        extra: More fields for the status record.
        shots: The unit's ``patch_shots`` table, when the run has GEDI shots.

    Returns:
        Path of the status record, ``status/<unit>.json``.
    """
    run_dir = Path(run_dir)
    targets = {
        "patch_years": run_dir / "parts" / f"{unit}.parquet",
        "patches": run_dir / "patches" / f"{unit}.parquet",
    }
    frames = [("patch_years", patch_years), ("patches", patches)]
    if shots is not None:
        targets["patch_shots"] = run_dir / "shots" / f"{unit}.parquet"
        frames.append(("patch_shots", shots))
    for name, frame in frames:
        path = targets[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".parquet.part")
        frame.to_parquet(part, index=False)
        part.replace(path)
    status = run_dir / "status" / f"{unit}.json"
    status.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "unit": unit,
        "patches": int(len(patches)),
        "patch_years": int(len(patch_years)),
        "patch_shots": None if shots is None else int(len(shots)),
        "seconds": None if seconds is None else round(float(seconds), 1),
        "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **dict(extra or {}),
    }
    part = status.with_suffix(".json.part")
    part.write_text(json.dumps(record, indent=2) + "\n")
    part.replace(status)
    logger.info(
        "Unit %s: %d patches and %d patch years written to %s",
        unit,
        len(patches),
        len(patch_years),
        run_dir,
    )
    return status
