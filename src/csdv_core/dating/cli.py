"""csdv_core.dating.cli: ``csdv dating``, the date of every patch in a block."""

from __future__ import annotations

import logging
from pathlib import Path

import click

__all__ = ["dating"]


@click.group()
def dating() -> None:
    """Date disturbance patches inside their NAIP interval.

    Sentinel-2 for first flights from 2017 on, Landsat before. Guide: docs/guides/dating.md.
    """
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s"
    )


_PATCHES = click.option(
    "--patches",
    "layer_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="The block's patches.gpkg. Its folder names the layer.",
)
_STORE = click.option(
    "--store",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Folder of the numbers per place and date (about 10 MB a unit).",
)
_RUNS = click.option(
    "--runs",
    "runs_root",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Folder that holds the run folders.",
)
_SENSOR = click.option(
    "--sensor",
    type=click.Choice(["s2", "landsat"]),
    default=None,
    help="Use this sensor for every interval. Default: by the year of the first flight.",
)


@dating.command("units")
@_PATCHES
@_STORE
@_RUNS
@_SENSOR
@click.option("--only", default=None, help="Keep these units, separated by commas.")
def units_cmd(
    layer_path: Path, store: Path, runs_root: Path, sensor: str | None, only: str | None
) -> None:
    """Print the run ID, then one line per unit: unit, patches, state."""
    from csdv_core.dating.run import DatingSpec, pending_units, run_id_of

    spec = DatingSpec(layer_path, store, runs_root)
    run_id = run_id_of(spec, sensor)
    frame = pending_units(spec, run_id)
    if only:
        wanted = {u.strip() for u in only.split(",") if u.strip()}
        unknown = wanted - set(frame["unit"])
        if unknown:
            raise click.ClickException(f"Not in the layer: {sorted(unknown)}")
        frame = frame[frame["unit"].isin(wanted)]
    click.echo(f"run_id {run_id}")
    for row in frame.itertuples(index=False):
        state = "done" if row.done else ("fetched" if row.fetched else "new")
        click.echo(f"{row.unit} {row.patches} {state}")


@dating.command("fetch")
@_PATCHES
@_STORE
@click.option(
    "--forest",
    required=True,
    help="Path of a unit's forest.tif, with {unit} in it.",
)
@click.option("--unit", required=True)
@click.option(
    "--sensor",
    "sensors",
    multiple=True,
    type=click.Choice(["s2", "landsat"]),
    help="Read this sensor for every interval. Repeatable, for tests.",
)
@click.option("--workers", type=int, default=None, help="Files read at once.")
def fetch_cmd(
    layer_path: Path,
    store: Path,
    forest: str,
    unit: str,
    sensors: tuple[str, ...],
    workers: int | None,
) -> None:
    """Read the scenes of one unit (needs the internet)."""
    from csdv_core.dating.run import DatingSpec, fetch_step

    spec = DatingSpec(layer_path, store, Path("."), forest)
    r = fetch_step(spec, unit, sensors=sensors or None, workers=workers)
    click.echo(
        f"{unit}: {r['patches']} patches, {r['controls']} controls, "
        f"{r['days_read']} days read in {r['seconds']:.0f} s, {r['disk_mb']} MB"
    )


@dating.command("compute")
@_PATCHES
@_STORE
@_RUNS
@_SENSOR
@click.option("--unit", "units", multiple=True, help="Default: all that are fetched.")
@click.option("--run-id", "expect", default=None, help="Fail when the run ID differs.")
@click.option("--overwrite", is_flag=True)
def compute_cmd(
    layer_path: Path,
    store: Path,
    runs_root: Path,
    sensor: str | None,
    units: tuple[str, ...],
    expect: str | None,
    overwrite: bool,
) -> None:
    """Date the patches of the fetched units, from the numbers on disk."""
    from csdv_core.dating.run import DatingSpec, compute_step, pending_units, run_id_of

    spec = DatingSpec(layer_path, store, runs_root)
    run_id = run_id_of(spec, sensor)
    if expect and run_id != expect:
        raise click.ClickException(f"The code gives the run {run_id}, not {expect}")
    if not units:
        frame = pending_units(spec, run_id)
        units = tuple(frame.loc[frame["fetched"], "unit"])
    for unit in units:
        r = compute_step(spec, unit, sensor=sensor, overwrite=overwrite)
        click.echo(
            f"{unit}: {r['status'].get('dated', 0)} of {r['patches']} patches dated, "
            f"{r['controls_dated']} of {r['controls']} controls, {r['seconds']:.0f} s"
        )


@dating.command("collect")
@_PATCHES
@_STORE
@_RUNS
@click.option("--run-id", required=True)
@click.option("--partial", is_flag=True, help="Write the table with units missing.")
def collect_cmd(
    layer_path: Path, store: Path, runs_root: Path, run_id: str, partial: bool
) -> None:
    """Join the units to dates.parquet beside the patch layer."""
    from csdv_core.dating.run import DatingSpec, collect_step

    r = collect_step(DatingSpec(layer_path, store, runs_root), run_id, partial=partial)
    share = r["status"].get("dated", 0) / max(r["patches"], 1)
    click.echo(
        f"{run_id}: {r['units']} units, {r['patches']} patches, {share:.0%} dated, "
        f"median window {r['median_window_days']} days"
    )
    click.echo(f"not dated: {({k: v for k, v in r['status'].items() if k != 'dated'})}")
    click.echo(
        f"controls with a date: {r['controls_dated']} of {r['controls']}. "
        f"Fetch {r['fetch_hours']} h, compute {r['compute_hours']} h"
    )
    if r["units_missing"]:
        click.echo("missing: " + " ".join(r["units_missing"]))
        if not partial:
            click.echo("No table: give the command again when every unit is done.")


@dating.command("columns")
def columns_cmd() -> None:
    """Print the columns of dates.parquet with their definitions."""
    from csdv_core.config import load_dating

    for c in load_dating().columns:
        click.echo(f"{c.name} ({c.type}): {c.definition}")
