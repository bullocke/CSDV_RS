"""csdv_core.recovery.cli: ``csdv recovery``, the block run, release, page and serve."""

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
@click.option(
    "--dates",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="dates.parquet of the patch layer (csdv dating).",
)
@click.option(
    "--sites",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="sites.parquet of the patch layer, the table of the Site Context tab.",
)
def release_cmd(
    name: str,
    runs: tuple[Path, ...],
    out_root: Path,
    base_url: str | None,
    note: str,
    dates: Path | None,
    sites: Path | None,
) -> None:
    """Collect runs into the release NAME, a folder that is never edited."""
    from csdv_core.recovery.release import build_release

    _setup_logging()
    result = build_release(
        runs, out_root, name, base_url=base_url, note=note, dates=dates, sites=sites
    )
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
    "--tile-max-zoom", default=13, show_default=True, help="Deepest overview zoom."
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


def _spec(
    layer_path: Path,
    block: str | None,
    store: Path | None,
    runs_root: Path | None,
    biomes: Path | None = None,
    biome: str | None = None,
    gedi: Path | None = None,
):
    """The block of a command, with folders that a step does not use left empty."""
    from csdv_core.recovery.run import BlockSpec

    return BlockSpec(
        layer_path=layer_path,
        block=block or layer_path.parent.name,
        store=store or Path("."),
        runs_root=runs_root or Path("."),
        biome_layer=biomes,
        biome=biome,
        gedi=gedi,
    )


_PATCHES = click.option(
    "--patches",
    "layer_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="The block's patches.gpkg.",
)
_BLOCK = click.option(
    "--block", default=None, help="Name of the block. Default: the layer's folder."
)
_STORE = click.option(
    "--store",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Folder of the height store (large, may be on scratch).",
)
_RUNS = click.option(
    "--runs",
    "runs_root",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Folder that holds the run folders.",
)


@recovery.command("units")
@_PATCHES
@_BLOCK
@_STORE
@_RUNS
@click.option("--all", "every", is_flag=True, help="List finished units too.")
@click.option("--only", default=None, help="Keep these units, separated by commas.")
def units_cmd(
    layer_path: Path,
    block: str | None,
    store: Path,
    runs_root: Path,
    every: bool,
    only: str | None,
) -> None:
    """Print the run ID, then the units that have no status record yet.

    One line "run_id <ID>", then one line per unit: unit, patches, hectares,
    and whether its height models are fetched.
    """
    from csdv_core.recovery.run import pending_units, run_id_of

    spec = _spec(layer_path, block, store, runs_root)
    run_id = run_id_of(spec)
    frame = pending_units(spec, run_id)
    if only:
        wanted = {u.strip() for u in only.split(",") if u.strip()}
        unknown = wanted - set(frame["unit"])
        if unknown:
            raise click.ClickException(f"Not in the layer: {sorted(unknown)}")
        frame = frame[frame["unit"].isin(wanted)]
    click.echo(f"run_id {run_id}")
    for row in frame.itertuples(index=False):
        if row.done and not every:
            continue
        state = "done" if row.done else ("fetched" if row.fetched else "new")
        click.echo(f"{row.unit} {row.patches} {row.area_ha:.0f} {state}")


@recovery.command("fetch")
@_PATCHES
@_STORE
@click.option("--unit", required=True)
@click.option("--year", "years", multiple=True, type=int, help="Only these years.")
@click.option(
    "--contact",
    envvar="CSDV_RECOVERY_CONTACT",
    default="",
    help="An address for the archive's operators, sent with every read.",
)
@click.option(
    "--reuse",
    default=None,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Height store of another patch layer: cells it holds are copied, not read.",
)
def fetch_cmd(
    layer_path: Path,
    store: Path,
    unit: str,
    years: tuple[int, ...],
    contact: str,
    reuse: Path | None,
) -> None:
    """Read the height models of one unit from the archive (needs the internet)."""
    from csdv_core.recovery.run import fetch_step

    _setup_logging()
    spec = _spec(layer_path, None, store, None)
    record = fetch_step(
        spec, unit, years=list(years) or None, contact=contact, reuse=reuse
    )
    click.echo(
        f"{unit}: {len(record['years'])} years, {record['network_mb']} MB read, "
        f"{record['disk_mb']} MB on disk"
    )


@recovery.command("compute")
@_PATCHES
@_BLOCK
@_STORE
@_RUNS
@click.option("--unit", required=True)
@click.option(
    "--biomes",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Biome layer of `naipcrowns biomes`.",
)
@click.option(
    "--gedi",
    default=None,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Folder of GEDI shots by quad (<quad>.parquet with shot_number, time, "
    "lon, lat). With it the run writes the table patch_shots.",
)
@click.option(
    "--biome", default=None, help="One biome for every crown, without a layer."
)
@click.option("--run-id", "expect", default=None, help="Fail when the run ID differs.")
@click.option(
    "--no-fetch-record", is_flag=True, help="Take the heights on disk as they are."
)
@click.option("--overwrite", is_flag=True)
def compute_cmd(
    layer_path: Path,
    block: str | None,
    store: Path,
    runs_root: Path,
    unit: str,
    biomes: Path | None,
    gedi: Path | None,
    biome: str | None,
    expect: str | None,
    no_fetch_record: bool,
    overwrite: bool,
) -> None:
    """Crowns, metrics and the table parts of one unit, from heights on disk."""
    from csdv_core.recovery.run import compute_step

    _setup_logging()
    spec = _spec(layer_path, block, store, runs_root, biomes, biome, gedi)
    status = compute_step(
        spec,
        unit,
        expect_run_id=expect,
        need_fetch_record=not no_fetch_record,
        overwrite=overwrite,
    )
    click.echo(f"{unit}: {status}")


@recovery.command("collect")
@_PATCHES
@_BLOCK
@_RUNS
@click.option("--run-id", required=True)
@click.option("--note", default="", help="A line for the run and the release.")
@click.option(
    "--release-root",
    default=None,
    type=click.Path(file_okay=False, path_type=Path),
    help="Folder of the releases. Without it no release is built.",
)
@click.option("--release", "release_name", default=None, help="Name of the release.")
@click.option("--base-url", default=None, help="Web address of the release.")
@click.option(
    "--page",
    "page_dir",
    default=None,
    type=click.Path(file_okay=False, path_type=Path),
    help="Folder of the block's page. Without it no page is built.",
)
@click.option("--title", default=None, help="Title of the page.")
@click.option(
    "--partial",
    is_flag=True,
    help="Build the release from the units that are done, and replace it if it exists.",
)
@click.option(
    "--dates",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="dates.parquet of the patch layer (csdv dating).",
)
@click.option(
    "--sites",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="sites.parquet of the patch layer, the table of the Site Context tab.",
)
def collect_cmd(
    layer_path: Path,
    block: str | None,
    runs_root: Path,
    run_id: str,
    note: str,
    release_root: Path | None,
    release_name: str | None,
    base_url: str | None,
    page_dir: Path | None,
    title: str | None,
    partial: bool,
    dates: Path | None,
    sites: Path | None,
) -> None:
    """Close a run: its runs row and costs, then the release and the page.

    The release is built when every unit of the layer is done, or with
    --partial. A release that exists is left as it is, and the page is built
    again from it.
    """
    from csdv_core.recovery.page import build_page
    from csdv_core.recovery.release import build_release
    from csdv_core.recovery.run import collect_step

    _setup_logging()
    spec = _spec(layer_path, block, None, runs_root)
    try:
        got = collect_step(spec, run_id, note=note)
    except FileNotFoundError as error:
        raise click.ClickException(
            f"{error}. No quad of this run has its records, so there is nothing to "
            "close. The compute tasks failed, or were cancelled because a job they "
            "waited for failed: see `scripts/chpc/recovery.sh status` and the logs "
            "of the fetch, biome and compute jobs. The same `run` command takes up "
            "what is left."
        ) from error
    click.echo(
        f"{run_id}: {len(got.units_done)} units done, {len(got.units_missing)} missing, "
        f"{got.n_patches} patches, {got.n_patch_years} patch years"
    )
    click.echo(
        f"cost: {got.core_hours:.1f} core hours, {got.network_gb:.1f} GB read, "
        f"{got.disk_gb:.1f} GB of height models on disk ({got.run_dir / 'cost.csv'})"
    )
    if got.units_missing:
        click.echo("missing: " + " ".join(got.units_missing))
    if release_root is None:
        return
    if got.units_missing and not partial:
        click.echo("No release: give the command again when every unit is done.")
        return
    name = release_name or run_id
    target = release_root / name
    if target.exists() and not partial:
        click.echo(f"Release {target} exists and is kept.")
    else:
        text = note
        if got.units_missing:
            text = (
                f"{note} A partial release: {len(got.units_done)} of "
                f"{len(got.units_done) + len(got.units_missing)} units."
            ).strip()
        made = build_release(
            [got.run_dir],
            release_root,
            name,
            base_url=base_url,
            note=text,
            overwrite=partial,
            dates=dates,
            sites=sites,
        )
        click.echo(
            f"release {made.path}: {made.n_patches} patches, "
            f"{made.n_patch_years} patch years, {made.bytes / 1e6:.1f} MB"
        )
    if page_dir is None:
        return
    page = build_page(
        layer_path, page_dir, release_dir=target, title=title, overwrite=True
    )
    click.echo(
        f"page {page.path}: {page.n_patches} patches, {page.n_records} with a record, "
        f"{page.bytes / 1e6:.1f} MB"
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


@recovery.command("database")
@click.argument(
    "release", type=click.Path(exists=True, file_okay=False, path_type=Path)
)
@click.option("--database", required=True, help="Name of the database. It must exist.")
@click.option("--host", default=None, help="Host of the server.")
@click.option("--port", default=None, type=int)
@click.option("--user", default=None)
@click.option(
    "--socket",
    default=None,
    type=click.Path(path_type=Path),
    help="Socket of a local server, in place of host and port.",
)
@click.option(
    "--defaults-file",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Option file with a [client] section for user and password. Without "
    "it the client takes the password from the variable MYSQL_PWD.",
)
@click.option("--program", default="mysql", help="The mysql client program.")
@click.option(
    "--fresh",
    is_flag=True,
    help="Drop the tables of the release first. Needed after a change of "
    "columns. Other layers in the database go too. Review tables stay.",
)
@click.option(
    "--inserts",
    is_flag=True,
    help="Send rows as INSERT statements, for a server that refuses local files.",
)
@click.option(
    "--stand-replacing",
    default=None,
    type=float,
    help="Share of the former canopy lost from which the form calls a loss "
    "stand-replacing. Default: the form's setting.",
)
@click.option(
    "--sql-only",
    default=None,
    type=click.Path(file_okay=False, path_type=Path),
    help="Write load.sql and the data files to this folder and send nothing.",
)
@click.option(
    "--work",
    default=None,
    type=click.Path(file_okay=False, path_type=Path),
    help="Folder for the data files of a load. Default: a temporary folder.",
)
def database_cmd(
    release: Path,
    database: str,
    host: str | None,
    port: int | None,
    user: str | None,
    socket: Path | None,
    defaults_file: Path | None,
    program: str,
    fresh: bool,
    inserts: bool,
    stand_replacing: float | None,
    sql_only: Path | None,
    work: Path | None,
) -> None:
    """Put the release in folder RELEASE into a MySQL database.

    Makes the tables of the release, replaces the rows of its patch layers,
    builds the form of the disturbance protocol as eight views and makes the
    review tables where they are missing. Entries of reviewers are never
    touched.
    """
    import tempfile

    from csdv_core.recovery import database as db

    _setup_logging()
    settings = (
        {} if stand_replacing is None else {"stand_replacing_frac": stand_replacing}
    )
    if sql_only is not None:
        sql_only.mkdir(parents=True, exist_ok=True)
        statements, counts = db.release_script(
            release, sql_only, fresh=fresh, inserts=inserts, settings=settings
        )
        (sql_only / "load.sql").write_text("\n\n".join(statements) + "\n")
        click.echo(f"{sql_only / 'load.sql'}: {len(statements)} statements, {counts}")
        return
    client = db.Client(
        database,
        host=host,
        port=port,
        user=user,
        socket=socket,
        defaults_file=defaults_file,
        program=program,
    )
    with tempfile.TemporaryDirectory(dir=work) as folder:
        found = db.load_release(
            release,
            client.run,
            Path(folder),
            fresh=fresh,
            inserts=inserts,
            settings=settings,
        )
    for name, (rows, _) in found.items():
        click.echo(f"{name}: {rows} rows")
    states: dict[str, int] = {}
    for row in db.form_field_rows(settings=settings):
        if not row["repeats"] and not (
            row["name"] == "stand_id" and row["tab"] != "AIS Polygon"
        ):
            states[row["state"]] = states.get(row["state"], 0) + 1
    click.echo("form: " + ", ".join(f"{n} {s}" for s, n in sorted(states.items())))
