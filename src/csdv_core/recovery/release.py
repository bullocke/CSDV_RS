"""csdv_core.recovery.release: a folder of tables that colleagues query.

A release is a folder that is written once and never edited:

- ``patches.parquet`` (GeoParquet, outlines in EPSG:5070), ``patch_years.parquet``
  and ``runs.parquet``, the three recovery tables of one or more runs,
- ``dates.parquet``, when the patches were dated (``csdv dating``): the window
  of every patch, why a patch has none, and the strength of the evidence,
- ``columns.csv``, the definition of every column,
- ``README.md``, what the release holds and example queries,
- ``release.json``, counts, sizes and the runs it was built from.

The tables are sorted by unit and patch and written in small row groups, so
a query over HTTP for one quad or one patch reads a small part of a file.
DuckDB reads the folder from a web address (``httpfs``), from Python, R or a
terminal, and nothing has to run on the server.

Inputs: run folders written by :func:`csdv_core.recovery.tables.write_unit`.
Outputs: the release folder and a :class:`ReleaseResult`.
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from csdv_core.config import load_dating
from csdv_core.recovery import schema
from csdv_core.recovery.dates import add_dates

logger = logging.getLogger(__name__)

__all__ = ["ReleaseResult", "build_release", "example_queries", "read_run"]

#: Rows per row group. Small groups let a query over HTTP skip most of a file.
ROW_GROUP = 20_000


@dataclass(frozen=True)
class ReleaseResult:
    """What a release holds.

    Attributes:
        path: The release folder.
        name: Name of the release.
        runs: Run IDs in it.
        n_patches: Rows of ``patches``.
        n_patch_years: Rows of ``patch_years``.
        n_units: Units with a status record.
        bytes: Size of the folder.
    """

    path: Path
    name: str
    runs: tuple[str, ...]
    n_patches: int
    n_patch_years: int
    n_units: int
    bytes: int


def read_run(run_dir: Path | str) -> tuple[Any, Any, Any, list[str]]:
    """The tables of one run, from the units that have a status record.

    Args:
        run_dir: Folder of the run.

    Returns:
        ``(patches, patch_years, runs, units)``. ``patches`` is a GeoDataFrame.

    Raises:
        FileNotFoundError: If the run has no ``runs.parquet`` or no finished unit.
    """
    import geopandas as gpd
    import pandas as pd

    run_dir = Path(run_dir)
    runs_path = run_dir / "runs.parquet"
    if not runs_path.exists():
        raise FileNotFoundError(f"No runs.parquet in {run_dir}")
    units = sorted(
        p.stem
        for p in (run_dir / "status").glob("*.json")
        if json.loads(p.read_text()).get("patches")
    )
    if not units:
        raise FileNotFoundError(f"No finished unit with patches in {run_dir}")
    patches = pd.concat(
        [gpd.read_parquet(run_dir / "patches" / f"{u}.parquet") for u in units],
        ignore_index=True,
    )
    years = pd.concat(
        [pd.read_parquet(run_dir / "parts" / f"{u}.parquet") for u in units],
        ignore_index=True,
    )
    return patches, years, pd.read_parquet(runs_path), units


def example_queries(base: str) -> list[tuple[str, str]]:
    """Example queries on a release, as ``(what it answers, SQL)``.

    Args:
        base: Folder or web address of the release, without a trailing slash.
    """
    p = f"'{base}/patches.parquet'"
    y = f"'{base}/patch_years.parquet'"
    return [
        (
            "How many patches and hectares does each interval hold, by cause?",
            f"SELECT interval, cause, count(*) AS patches, round(sum(area_ha)) AS ha\n"
            f"FROM {p}\nGROUP BY ALL ORDER BY interval, ha DESC;",
        ),
        (
            "The record of one patch, year by year.",
            f"SELECT year, date_role, image_date, chm_mean, rel_height, crown_fraction,\n"
            f"       agb_mg_ha, crown_count, chm_flag\n"
            f"FROM {y}\nWHERE patch_id = (SELECT patch_id FROM {p} "
            f"ORDER BY n_years DESC, area_ha DESC LIMIT 1)\nORDER BY year;",
        ),
        (
            "Height relative to the unchanged forest beside the patch, by years "
            "since the loss and class of the patch.",
            f"SELECT p.change_class, y.years_since_dist, count(*) AS patches,\n"
            f"       round(avg(y.rel_height), 2) AS rel_height,\n"
            f"       round(avg(y.newgap_cover), 2) AS lost_canopy_regained\n"
            f"FROM {y} y JOIN {p} p USING (layer, patch_id)\n"
            f"WHERE y.chm_flag = 'ok' AND NOT y.repeat_dist_flag\n"
            f"GROUP BY ALL ORDER BY 1, 2;",
        ),
        (
            "Patches whose canopy has not come back: under half of the lost canopy "
            "is canopy again five or more years after the loss.",
            f"SELECT patch_id, cause, area_ha, years_since_dist_last, canopy_loss_frac,\n"
            f"       newgap_cover_last, lon, lat\n"
            f"FROM {p}\nWHERE years_since_dist_last >= 5 AND canopy_loss_frac >= 0.2\n"
            f"  AND newgap_cover_last < 0.5 AND repeat_share = 0\n"
            f"ORDER BY area_ha DESC;",
        ),
        (
            "How the height models of each year read on unchanged forest (a ratio "
            "far from 1 is a flight whose heights are off).",
            f"SELECT year, min(image_date) AS first_image, count(*) AS patches,\n"
            f"       round(median(ref_height_ratio), 2) AS ref_height_ratio,\n"
            f"       round(median(ref_cover_ratio), 2) AS ref_cover_ratio,\n"
            f"       sum((chm_flag = 'low')::int) AS flagged_low\n"
            f"FROM {y}\nGROUP BY year ORDER BY year;",
        ),
        (
            "Which run made the rows, with which code and settings.",
            f"SELECT run_id, n_units, n_patches, years, naipcrowns_version, "
            f"naipcrowns_commit, k\nFROM '{base}/runs.parquet';",
        ),
    ]


def _readme(
    name: str,
    result: dict[str, Any],
    runs: Any,
    base_url: str | None,
    note: str,
) -> str:
    """The README of a release."""
    base = base_url.rstrip("/") if base_url else "."
    lines = [
        f"# Recovery tables, release `{name}`",
        "",
        f"Written {result['created'][:10]}. This folder is written once and is not "
        "edited. A correction or a new model makes a new release.",
        "",
        "## What it holds",
        "",
        "| File | Rows | What |",
        "|---|---|---|",
        f"| `patches.parquet` | {result['n_patches']:,} | One row per disturbance "
        "patch: the patch layer's columns, the state before and after the loss, "
        "recovery numbers, and the outline (GeoParquet, EPSG:5070) |",
        f"| `patch_years.parquet` | {result['n_patch_years']:,} | One row per patch "
        "and image year: cover, height, crowns, raw biomass, the components and "
        "the check of the height model |",
        f"| `runs.parquet` | {result['n_runs']:,} | One row per processing run: "
        "code versions, settings, inputs |",
        *(
            [
                f"| `dates.parquet` | {result['n_dated']:,} dated | One row per "
                "patch: the window of dates inside the NAIP interval, or why "
                "there is none, and the evidence |"
            ]
            if result["dates_run"]
            else []
        ),
        *(
            [
                f"| `sites.parquet` | {result['n_sites']:,} | One row per patch: "
                "terrain, soil, climate, land cover, water, roads, ownership and "
                "earlier disturbance, from public maps |"
            ]
            if result.get("n_sites")
            else []
        ),
        *(
            [
                f"| `patch_shots.parquet` | {result['n_patch_shots']:,} | One row "
                "per patch and GEDI shot whose footprint touches it: the residual "
                "canopy and new gap inside the footprint, and the heights there in "
                "the image year nearest to the shot |"
            ]
            if result.get("n_patch_shots")
            else []
        ),
        "| `columns.csv` | | Every column with its type, unit, definition and the "
        "field of the per-polygon form it fills |",
        "| `release.json` | | Counts, sizes and the runs of the release |",
        "",
        f"Layers: {', '.join(sorted(set(runs['layer'])))}. "
        f"Units: {result['n_units']}. Image years: {result['years']}.",
        "",
    ]
    if note:
        lines += [note, ""]
    lines += [
        "## Read before use",
        "",
        "The biomass is raw crown biomass without a scaling factor, from height "
        "models whose level shifts between flights. Compare years through "
        "`rel_height` and `rel_cover` (the patch against unchanged forest beside "
        "it in the same year), and read `chm_flag` and the two `ref_*_ratio` "
        "columns before trusting a single year. The cause of a patch is "
        "provisional. Stage and trajectory columns are empty in this version.",
        "",
        "## How to query",
        "",
        "Any DuckDB (terminal, Python, R) reads the files in place. From a web "
        "address it needs `INSTALL httpfs; LOAD httpfs;` once, and for the "
        "outlines `INSTALL spatial; LOAD spatial;`.",
        "",
    ]
    for title, sql in example_queries(base):
        lines += [f"**{title}**", "", "```sql", sql, "```", ""]
    lines += [
        "From Python:",
        "",
        "```python",
        "import duckdb",
        f"frame = duckdb.sql(\"SELECT * FROM '{base}/patches.parquet' LIMIT 5\").df()",
        "```",
        "",
        "From R:",
        "",
        "```r",
        "library(duckdb)",
        "con <- dbConnect(duckdb())",
        f"dbGetQuery(con, \"SELECT * FROM '{base}/patches.parquet' LIMIT 5\")",
        "```",
        "",
    ]
    return "\n".join(lines)


def build_release(
    run_dirs: Sequence[Path | str],
    out_root: Path | str,
    name: str,
    *,
    base_url: str | None = None,
    note: str = "",
    overwrite: bool = False,
    dates: Path | str | None = None,
    sites: Path | str | None = None,
) -> ReleaseResult:
    """Collect runs into a release folder.

    Args:
        run_dirs: Run folders. Only units with a status record are taken.
        out_root: Folder that holds the releases.
        name: Name of the release, the folder's name.
        base_url: Web address the release will be read from. It goes into the
            example queries. Default: relative paths.
        note: A paragraph for the README.
        overwrite: Replace a release that exists. Only for test releases: a
            release that someone reads is never edited.
        dates: ``dates.parquet`` of the patch layer. The windows of its dated
            patches go into the tables, and the file into the folder.
        sites: ``sites.parquet`` of the patch layer, the table of the Site
            Context tab. Its rows for the release's patches go into the folder.

    Returns:
        What was written.

    Raises:
        FileExistsError: If the release exists and ``overwrite`` is False.
        ValueError: If two runs hold the same patch of the same layer.
    """
    import geopandas as gpd
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(out_root) / name
    if out.exists() and not overwrite:
        raise FileExistsError(f"Release {out} exists. Give a new name.")
    all_patches, all_years, all_runs, all_units = [], [], [], []
    all_shots = []
    for run_dir in run_dirs:
        patches, years, runs, units = read_run(run_dir)
        all_shots.extend(
            pd.read_parquet(path)
            for path in (Path(run_dir) / "shots" / f"{u}.parquet" for u in units)
            if path.exists()
        )
        all_patches.append(patches)
        all_years.append(years)
        all_runs.append(runs)
        all_units.extend(units)
    patches = pd.concat(all_patches, ignore_index=True)
    years = pd.concat(all_years, ignore_index=True)
    runs = pd.concat(all_runs, ignore_index=True)
    if patches.duplicated(["layer", "patch_id"]).any():
        raise ValueError("Two runs hold the same patch of the same layer")
    patches = gpd.GeoDataFrame(patches, geometry="geometry", crs=all_patches[0].crs)
    patches = patches.sort_values(["layer", "unit", "patch_id"]).reset_index(drop=True)
    years = years.sort_values(["layer", "unit", "patch_id", "year"]).reset_index(
        drop=True
    )

    dated = None
    if dates is not None:
        dated = pd.read_parquet(dates)
        patches, years = add_dates(patches, years, dated)

    part = out.with_name(out.name + ".part")
    if part.exists():
        raise FileExistsError(f"{part} is left from a broken run. Remove it first.")
    part.mkdir(parents=True)
    patches.to_parquet(
        part / "patches.parquet",
        index=False,
        compression="zstd",
        row_group_size=ROW_GROUP,
        write_covering_bbox=True,
    )
    pq.write_table(
        pa.Table.from_pandas(years, preserve_index=False),
        part / "patch_years.parquet",
        compression="zstd",
        row_group_size=ROW_GROUP,
    )
    runs.to_parquet(part / "runs.parquet", index=False)
    columns = schema.columns_frame()
    n_shots = n_sites = 0
    if all_shots:
        shots = pd.concat(all_shots, ignore_index=True).sort_values(
            ["layer", "unit", "patch_id", "shot_number"]
        )
        shots.to_parquet(part / "patch_shots.parquet", index=False, compression="zstd")
        n_shots = len(shots)
    else:
        columns = columns[columns["table"] != "patch_shots"]
    if sites is not None:
        keys = patches[["layer", "patch_id"]]
        site_rows = keys.merge(pd.read_parquet(sites), on=["layer", "patch_id"])
        schema.conform(site_rows, "sites").to_parquet(
            part / "sites.parquet", index=False, compression="zstd"
        )
        n_sites = len(site_rows)
    else:
        columns = columns[columns["table"] != "sites"]
    if dated is not None:
        dated.sort_values(["layer", "unit", "patch_id"]).to_parquet(
            part / "dates.parquet", index=False, compression="zstd"
        )
        extra = pd.DataFrame([c.model_dump() for c in load_dating().columns])
        columns = pd.concat([columns, extra.assign(table="dates")], ignore_index=True)
    columns.to_csv(part / "columns.csv", index=False)
    result: dict[str, Any] = {
        "name": name,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "runs": sorted(runs["run_id"]),
        "n_runs": len(runs),
        "n_units": len(set(all_units)),
        "n_patches": len(patches),
        "n_patch_years": len(years),
        "n_patch_shots": n_shots,
        "n_sites": n_sites,
        "n_dated": 0 if dated is None else int((dated["date_status"] == "dated").sum()),
        "dates_run": "" if dated is None else str(dated["run_id"].iloc[0]),
        "years": ", ".join(str(y) for y in sorted(years["year"].unique())),
        "columns_version": schema.schema_version()[0],
        "base_url": base_url,
    }
    (part / "README.md").write_text(_readme(name, result, runs, base_url, note))
    result["files"] = {
        p.name: p.stat().st_size for p in sorted(part.iterdir()) if p.is_file()
    }
    (part / "release.json").write_text(json.dumps(result, indent=2) + "\n")
    if out.exists():
        shutil.rmtree(out)
    part.replace(out)
    total = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
    logger.info(
        "Release %s: %d patches, %d patch years, %d units, %.1f MB in %s",
        name,
        len(patches),
        len(years),
        result["n_units"],
        total / 1e6,
        out,
    )
    return ReleaseResult(
        path=out,
        name=name,
        runs=tuple(result["runs"]),
        n_patches=len(patches),
        n_patch_years=len(years),
        n_units=result["n_units"],
        bytes=total,
    )
