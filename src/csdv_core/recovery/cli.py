"""csdv_core.recovery.cli: ``csdv recovery``, release, page, serve and columns."""

from __future__ import annotations

import logging
from pathlib import Path

import click

__all__ = ["recovery"]


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s"
    )


@click.group()
def recovery() -> None:
    """Recovery records of disturbance patches: tables, releases and the page.

    See analysis/recovery/PLAN.md and results/recovery/README.md.
    """


@recovery.command("release")
@click.argument("name")
@click.option(
    "--run",
    "runs",
    multiple=True,
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Run folder (parts, patches, status, runs.parquet). Repeatable.",
)
@click.option(
    "--out",
    "out_root",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Folder that holds the releases.",
)
@click.option(
    "--base-url",
    default=None,
    help="Web address of the release, for the README's queries.",
)
@click.option("--note", default="", help="A paragraph for the README.")
def release_cmd(
    name: str, runs: tuple[Path, ...], out_root: Path, base_url: str | None, note: str
) -> None:
    """Collect runs into the release NAME, a folder that is never edited."""
    from csdv_core.recovery.release import build_release

    _setup_logging()
    result = build_release(runs, out_root, name, base_url=base_url, note=note)
    click.echo(
        f"{result.path}: {result.n_patches} patches, {result.n_patch_years} patch years, "
        f"{result.n_units} units, {result.bytes / 1e6:.1f} MB"
    )


@recovery.command("page")
@click.option(
    "--patches",
    "layer_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="The block's patches.gpkg.",
)
@click.option(
    "--out",
    "out_dir",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Folder of the page.",
)
@click.option(
    "--release",
    "release_dir",
    default=None,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Release whose records a click shows. Without it the page has the layer's columns.",
)
@click.option(
    "--layer", default=None, help="Patch layer in the release, when it holds several."
)
@click.option("--title", default=None, help="Title of the page.")
@click.option(
    "--tile-max-zoom", default=12, show_default=True, help="Deepest overview zoom."
)
@click.option("--overwrite", is_flag=True, help="Replace a page that exists.")
def page_cmd(
    layer_path: Path,
    out_dir: Path,
    release_dir: Path | None,
    layer: str | None,
    title: str | None,
    tile_max_zoom: int,
    overwrite: bool,
) -> None:
    """Build the static page of a block: every interval, coloured by year of change."""
    from csdv_core.recovery.page import build_page

    _setup_logging()
    result = build_page(
        layer_path,
        out_dir,
        release_dir=release_dir,
        layer=layer,
        title=title,
        tile_max_zoom=tile_max_zoom,
        overwrite=overwrite,
    )
    click.echo(
        f"{result.path}: {result.n_patches} patches, {result.n_records} with a record, "
        f"{result.n_tiles} tiles, {result.bytes / 1e6:.1f} MB"
    )


@recovery.command("serve")
@click.argument("folder", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--port", default=8765, show_default=True)
def serve_cmd(folder: Path, port: int) -> None:
    """Serve FOLDER on localhost with byte ranges, to look at a release and its page."""
    from csdv_core.recovery.serve import serve

    _setup_logging()
    serve(folder, port)


@recovery.command("columns")
@click.option(
    "--table", default=None, help="patches, patch_years or runs. Default: all."
)
def columns_cmd(table: str | None) -> None:
    """Print the columns of the recovery tables with their definitions."""
    from csdv_core.recovery import schema

    frame = schema.columns_frame()
    if table:
        frame = frame[frame["table"] == table]
    for row in frame.itertuples(index=False):
        unit = f" [{row.unit}]" if row.unit else ""
        click.echo(f"{row.table}.{row.name} ({row.type}){unit}: {row.definition}")
