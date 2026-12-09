"""csdv_core.grid.cli — ``csdv grid``: locate, submit, queue, status, export, check."""

from __future__ import annotations

import logging
import shlex
from pathlib import Path

import click

__all__ = ["grid"]


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s"
    )


def _parse_years(years: str | None) -> tuple[int, ...] | None:
    if not years:
        return None
    try:
        return tuple(int(t) for t in years.split(",") if t.strip())
    except ValueError as exc:
        raise click.BadParameter(f"not a list of years: {years!r}") from exc


@click.group()
def grid() -> None:
    """CONUS processing grid: one command per unit from NAIP to exports.

    A unit is a 7.5' USGS quad cell (ID like q4407159) or a box around a
    point (ID p_<label>). See docs/guides/grid_processing.md.
    """


@grid.command("locate")
@click.option("--lonlat", nargs=2, type=float, default=None, help="LON LAT.")
@click.option("--cell", default=None, help="Cell ID, e.g. q4407159.")
def locate(lonlat: tuple[float, float] | None, cell: str | None) -> None:
    """Print the cell that contains a point, or a cell's bounds."""
    from csdv_core.grid.cells import quad_bounds, quad_id_at

    if (lonlat is None) == (cell is None):
        raise click.UsageError("Give exactly one of --lonlat or --cell")
    if lonlat is not None:
        cell = quad_id_at(*lonlat)
    assert cell is not None
    west, south, east, north = quad_bounds(cell)
    click.echo(f"{cell}  bbox W S E N: {west:.4f} {south:.4f} {east:.4f} {north:.4f}")


@grid.command("submit", context_settings={"max_content_width": 100})
@click.option(
    "--batch",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Batch CSV (label,lon,lat,buffer_km,cell,notes).",
)
@click.option("--cell", "cells", multiple=True, help="Cell ID; repeatable.")
@click.option("--lonlat", nargs=2, type=float, default=None, help="LON LAT of a point.")
@click.option(
    "--buffer-km",
    type=float,
    default=None,
    help="With --lonlat: half-width of a point unit. Without: the containing cell.",
)
@click.option("--label", default="", help="Unit label (required for a point unit).")
@click.option("--notes", default="", help="Free-text notes for the unit record.")
@click.option("--run-tag", default="default", show_default=True)
@click.option("--years", default=None, help="Comma-separated NAIP years.")
@click.option("--start-year", default=2010, show_default=True, type=int)
@click.option(
    "--min-coverage",
    default=0.9,
    show_default=True,
    type=float,
    help="Skip NAIP years covering less of the unit than this share.",
)
@click.option("--replan", is_flag=True, help="Ask the NAIP catalogues again.")
@click.option(
    "--steps",
    default="download,chm,detect,chips,export",
    show_default=True,
    help="Steps to consider; finished steps are skipped anyway.",
)
@click.option("--no-chips", is_flag=True, help="Leave out the chips step.")
@click.option(
    "--config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="detect-disturbance --config YAML.",
)
@click.option("--no-quicklooks", is_flag=True, help="Export without quicklooks.")
@click.option(
    "--gpu",
    type=click.Choice(
        ["notchpeak", "kingspeak", "lonepeak", "notchpeak-guest", "granite"]
    ),
    default="notchpeak",
    show_default=True,
    help="GPU partition for CHM inference (guest and granite are preemptable).",
)
@click.option(
    "--exclude-nodes",
    default="",
    help="Comma-separated nodes the CHM tasks must avoid (e.g. a faulty GPU).",
)
@click.option("--dry-run", is_flag=True, help="Print the jobs; submit nothing.")
@click.argument("detect_args", nargs=-1, type=click.UNPROCESSED)
def submit(
    batch: Path | None,
    cells: tuple[str, ...],
    lonlat: tuple[float, float] | None,
    buffer_km: float | None,
    label: str,
    notes: str,
    run_tag: str,
    years: str | None,
    start_year: int,
    min_coverage: float,
    replan: bool,
    steps: str,
    no_chips: bool,
    config: Path | None,
    no_quicklooks: bool,
    gpu: str,
    exclude_nodes: str,
    dry_run: bool,
    detect_args: tuple[str, ...],
) -> None:
    """Submit the download, CHM, detection, chips and export jobs of units.

    Options after `--` go to detect-disturbance, e.g.
    `csdv grid submit --cell q4407159 --run-tag D6s_1ha -- --rule D6s --mmu-ha 1.0`.
    Run on a CHPC login node after `source scripts/chpc/env.sh`.
    """
    from csdv_core.grid.submit import SubmitError, SubmitOptions, submit_unit
    from csdv_core.grid.units import Unit, grid_paths, read_batch

    _setup_logging()
    units: list[Unit] = []
    if batch is not None:
        units.extend(read_batch(batch))
    units.extend(Unit.cell(c, label=label, notes=notes) for c in cells)
    if lonlat is not None:
        if buffer_km:
            units.append(Unit.point(*lonlat, buffer_km, label=label, notes=notes))
        else:
            units.append(Unit.cell_at(*lonlat, label=label, notes=notes))
    if not units:
        raise click.UsageError("Give --batch, --cell or --lonlat")
    step_list = [s.strip() for s in steps.split(",") if s.strip()]
    if no_chips:
        step_list = [s for s in step_list if s != "chips"]
    opts = SubmitOptions(
        run_tag=run_tag,
        steps=tuple(step_list),
        years=_parse_years(years),
        start_year=start_year,
        min_coverage=min_coverage,
        replan=replan,
        config=config.resolve() if config else None,
        detect_args=tuple(detect_args),
        quicklooks=not no_quicklooks,
        gpu=gpu,
        exclude_nodes=tuple(n.strip() for n in exclude_nodes.split(",") if n.strip()),
        dry_run=dry_run,
    )
    paths = grid_paths()
    failures = []
    for unit in units:
        click.echo(f"\n== {unit.unit_id} {unit.label}".rstrip())
        try:
            sub = submit_unit(paths, unit, opts)
        except (SubmitError, ValueError) as exc:
            click.echo(f"   NOT SUBMITTED: {exc}")
            failures.append(unit.unit_id)
            continue
        w, s, e, n = sub.unit.bbox_4326
        click.echo(f"   bbox {w:.4f} {s:.4f} {e:.4f} {n:.4f}")
        planned = ", ".join(
            f"{y} ({v['source']})" for y, v in sorted(sub.unit.years.items())
        )
        click.echo(f"   years {planned}")
        for year, reason in sorted(sub.unit.skipped_years.items()):
            click.echo(f"   skipped {year}: {reason}")
        for step, why in sub.skipped.items():
            click.echo(f"   {step}: skipped ({why})")
        for job in sub.jobs:
            if dry_run:
                click.echo(f"   {job.step}: {shlex.join(job.command)}")
            else:
                click.echo(f"   {job.step}: job {job.job_id}")
        if not sub.jobs:
            click.echo("   nothing to submit")
    if dry_run:
        click.echo("\nDry run: nothing submitted, no records written.")
    if failures:
        raise click.ClickException(f"Not submitted: {', '.join(failures)}")


@grid.command("queue", context_settings={"max_content_width": 100})
@click.option(
    "--batch",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Batch CSV (label,lon,lat,buffer_km,cell,notes).",
)
@click.option("--name", default=None, help="Queue name. Default: the batch file's.")
@click.option("--run-tag", default="default", show_default=True)
@click.option("--start-year", default=2010, show_default=True, type=int)
@click.option("--min-coverage", default=0.9, show_default=True, type=float)
@click.option(
    "--min-years",
    default=4,
    show_default=True,
    type=int,
    help="Fewest NAIP years a unit needs. A year that fails is dropped when "
    "this many remain.",
)
@click.option("--workers-per-pool", default=2, show_default=True, type=int)
@click.option("--worker-hours", default=4.0, show_default=True, type=float)
@click.option("--worker-mem", default="24G", show_default=True)
@click.option("--exclude-nodes", default="", help="Comma-separated nodes to avoid.")
@click.option(
    "--gate-hours",
    default=24.0,
    show_default=True,
    type=float,
    help="Walltime of the job that waits for workers on other clusters "
    "(pools with --clusters). Longer than their wait for a GPU plus "
    "--worker-hours.",
)
@click.option("--download-throttle", default=6, show_default=True, type=int)
@click.option("--finish-throttle", default=20, show_default=True, type=int)
@click.option(
    "--checkpoint",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Pair-model checkpoint. Each unit then gets the model's map, made "
    "on the CPU of its finish task.",
)
@click.option(
    "--priority-intervals",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="CSV with columns unit and interval (2018-2021). A unit whose "
    "interval lost a date is not finished.",
)
@click.option("--no-quicklooks", is_flag=True, help="Export without quicklooks.")
@click.option("--dry-run", is_flag=True, help="Print the jobs; submit nothing.")
@click.argument("detect_args", nargs=-1, type=click.UNPROCESSED)
def queue(
    batch: Path,
    name: str | None,
    run_tag: str,
    start_year: int,
    min_coverage: float,
    min_years: int,
    workers_per_pool: int,
    worker_hours: float,
    worker_mem: str,
    exclude_nodes: str,
    gate_hours: float,
    download_throttle: int,
    finish_throttle: int,
    checkpoint: Path | None,
    priority_intervals: Path | None,
    no_quicklooks: bool,
    dry_run: bool,
    detect_args: tuple[str, ...],
) -> None:
    """Send a batch of units through one work queue of GPU jobs.

    Three submissions serve the whole batch: a download array, a few GPU
    workers on every pool of $CSDV_GPU_POOLS that take unit-years one after
    another, and a finish array (detection, the pair model's map, export).
    What is left to do is read from disk, so the same command given again
    submits only what is missing. For many small units. `csdv grid submit`
    remains the way to run a few whole quads.

    A pool with --clusters=NAME sends its workers to another Slurm cluster.
    They wait for the downloads themselves, and a gate job holds the finish
    array until they have ended.

    Options after `--` go to detect-disturbance.
    """
    import os

    from csdv_core.grid.queue import QueueOptions, cpu_options, gpu_pools, submit_queue
    from csdv_core.grid.submit import SubmitError
    from csdv_core.grid.units import grid_paths, read_batch

    _setup_logging()
    try:
        units = read_batch(batch)
        opts = QueueOptions(
            name=name or batch.stem,
            pools=gpu_pools(os.environ.get("CSDV_GPU_POOLS")),
            cpu=cpu_options(),
            run_tag=run_tag,
            start_year=start_year,
            min_coverage=min_coverage,
            min_years=min_years,
            workers_per_pool=workers_per_pool,
            worker_hours=worker_hours,
            worker_mem=worker_mem,
            exclude_nodes=tuple(
                n.strip() for n in exclude_nodes.split(",") if n.strip()
            ),
            gate_hours=gate_hours,
            download_throttle=download_throttle,
            finish_throttle=finish_throttle,
            checkpoint=checkpoint,
            priority_intervals=priority_intervals,
            quicklooks=not no_quicklooks,
            detect_args=tuple(detect_args),
            dry_run=dry_run,
        )
        plan = submit_queue(grid_paths(), units, opts)
    except (SubmitError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        f"Queue {opts.name}: {len(units)} units. To download: "
        f"{len(plan.to_download)}. Unit-years without a CHM now: {len(plan.rows)}. "
        f"To finish: {len(plan.to_finish)}."
    )
    for job in plan.jobs:
        prefix = f"   {job.step:<9}"
        click.echo(f"{prefix}{job.job_id or ''}  {shlex.join(job.command)}")
    if not plan.jobs:
        click.echo("   nothing to submit: every unit is exported")
    elif dry_run:
        click.echo("\nDry run: nothing submitted, no records written.")
    else:
        ids = ",".join(j.job_id for j in plan.jobs if j.step != "remote")
        click.echo(
            f"\nWatch: sacct -j {ids} -X --format=JobID,JobName%24,State,Elapsed,ExitCode"
        )
        away = sorted({c for c in plan.worker_clusters if c})
        if away:
            # Job IDs of another cluster mean nothing to sacct here.
            click.echo(f"       squeue -M {','.join(away)} -u $USER")
        click.echo(f"Then:  csdv grid queue-status --name {opts.name}")


@grid.command("queue-status")
@click.option("--name", required=True, help="Queue name.")
@click.option("--run-tag", default="default", show_default=True)
@click.option("--problems", is_flag=True, help="Only units that are not exported.")
def queue_status(name: str, run_tag: str, problems: bool) -> None:
    """Show where every unit of a queue stands, read from disk."""
    import pandas as pd

    from csdv_core.grid.queue import (
        MAX_ROW_FAILURES,
        _failures,
        queue_dir,
        years_on_disk,
    )
    from csdv_core.grid.status import chm_done
    from csdv_core.grid.units import grid_paths

    paths = grid_paths()
    folder = queue_dir(paths, name)
    listing = folder / "units.csv"
    if not listing.exists():
        raise click.ClickException(f"No queue at {folder}")
    rows = []
    for unit_id in pd.read_csv(listing)["unit"]:
        years = years_on_disk(paths, unit_id)
        with_chm = [y for y in years if chm_done(paths, unit_id, y)]
        failed = [
            y
            for y in years
            if y not in with_chm and _failures(folder, unit_id, y) >= MAX_ROW_FAILURES
        ]
        run_dir = paths.run_dir(unit_id, run_tag)
        rows.append(
            {
                "unit": unit_id,
                "downloaded": (folder / "downloaded" / unit_id).exists(),
                "naip": len(years),
                "chm": len(with_chm),
                "failed": ",".join(map(str, failed)),
                "run": (run_dir / "summary.json").exists(),
                "model": (run_dir / "model" / f"prob_{unit_id}.tif").exists(),
                "exported": (
                    paths.export_run_dir(unit_id, run_tag) / "export.json"
                ).exists(),
            }
        )
    table = pd.DataFrame(rows)
    left = int((table["naip"] - table["chm"]).sum()) - sum(
        len(f.split(",")) for f in table["failed"] if f
    )
    shown = table[~table["exported"]] if problems else table
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        click.echo(shown.to_string(index=False) if len(shown) else "(none)")
    click.echo(
        f"\n{len(table)} units: {int(table['downloaded'].sum())} downloaded, "
        f"{left} unit-years waiting for a CHM, {int(table['run'].sum())} detected, "
        f"{int(table['model'].sum())} with a model map, "
        f"{int(table['exported'].sum())} exported."
    )


@grid.command("local-unit", context_settings={"max_content_width": 100})
@click.option("--label", required=True, help="Unit label. The unit is p_<label>.")
@click.option("--lonlat", nargs=2, type=float, required=True, help="LON LAT.")
@click.option(
    "--buffer-km", required=True, type=float, help="Half-width of the box, km."
)
@click.option("--years", default=None, help="Comma-separated NAIP years.")
@click.option("--start-year", default=2010, show_default=True, type=int)
@click.option("--min-coverage", default=0.9, show_default=True, type=float)
@click.option("--min-years", default=2, show_default=True, type=int)
@click.option("--run-tag", default="default", show_default=True)
@click.option("--notes", default="", help="Free-text notes for the unit record.")
@click.option("--figures", is_flag=True, help="Write the figures of the run.")
def local_unit(
    label: str,
    lonlat: tuple[float, float],
    buffer_km: float,
    years: str | None,
    start_year: int,
    min_coverage: float,
    min_years: int,
    run_tag: str,
    notes: str,
    figures: bool,
) -> None:
    """Make a point unit on this machine, with no Slurm job and no GPU.

    The height models are read from the public NAIP-CHM archive as windows of
    the box. Detection and export then run as on CHPC. No NAIP is kept on
    disk: the unit record names the catalogue of each year, and
    `csdv label render` reads the imagery from there.
    """
    from csdv_core.grid.local import make_local_unit
    from csdv_core.grid.units import grid_paths

    _setup_logging()
    try:
        made = make_local_unit(
            grid_paths(),
            label=label,
            lon=lonlat[0],
            lat=lonlat[1],
            buffer_km=buffer_km,
            years=_parse_years(years),
            start_year=start_year,
            min_coverage=min_coverage,
            min_years=min_years,
            run_tag=run_tag,
            notes=notes,
            figures=figures,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise click.ClickException(str(exc)) from exc
    for year, why in sorted(made.skipped.items()):
        click.echo(f"left out {year}: {why}")
    click.echo(
        f"{made.unit.unit_id}: years {made.unit.year_list}, EPSG:{made.epsg}, "
        f"{made.export_dir}"
    )


@grid.command("sync-unit")
@click.option("--name", required=True, help="Queue name.")
@click.option("--unit", "unit_id", required=True, help="Unit ID.")
@click.option("--min-years", default=2, show_default=True, type=int)
@click.option(
    "--priority-intervals",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
)
def sync_unit(
    name: str, unit_id: str, min_years: int, priority_intervals: Path | None
) -> None:
    """Print the years of a unit that are ready for detection, and record them.

    Used by the finish job of a queue. Fails when the download or a CHM is
    still missing, too few years are left, or the unit's priority interval
    lost a date.
    """
    from csdv_core.grid.queue import queue_dir, sync_unit_years
    from csdv_core.grid.submit import SubmitError
    from csdv_core.grid.units import grid_paths, load_unit

    paths = grid_paths()
    unit = load_unit(paths, unit_id)
    if unit is None:
        raise click.ClickException(f"No unit record for {unit_id}")
    try:
        years = sync_unit_years(
            paths,
            queue_dir(paths, name),
            unit,
            min_years=min_years,
            priority_intervals=priority_intervals,
        )
    except SubmitError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(",".join(map(str, years)))


@grid.command("compare-units")
@click.option("--unit", "unit_id", required=True, help="The unit to check (a box).")
@click.option("--against", "against_id", required=True, help="The unit around it.")
@click.option(
    "--out-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Folder for chm_<unit>_vs_<against>.csv. Default: print only.",
)
@click.option(
    "--accept-rmse-m",
    default=0.05,
    show_default=True,
    type=float,
    help="Largest RMSE, away from the edge, at which the two count as equal.",
)
def compare_units_cmd(
    unit_id: str, against_id: str, out_dir: Path | None, accept_rmse_m: float
) -> None:
    """Compare the canopy heights of a unit with those of a unit around it.

    For a box cut inside a quad: the difference by distance from the box's
    edge, for every year both have. Away from the edge the two should be
    equal, because the model reads every mosaic in chips on one lattice.
    Needs the 0.6 m CHMs, so it runs on CHPC.
    """
    import pandas as pd

    from csdv_core.grid.compare import compare_units, write_comparison
    from csdv_core.grid.units import grid_paths

    _setup_logging()
    try:
        rows = compare_units(grid_paths(), unit_id, against_id)
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    table = pd.DataFrame([vars(r) for r in rows])
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        click.echo(table.drop(columns=["unit", "against"]).to_string(index=False))
    inner = table[table["band"].str.endswith("and more")]
    same = inner[inner["date_unit"] == inner["date_against"]]
    worst = float(same["rmse_m"].max()) if len(same) else float("nan")
    verdict = "equal" if worst <= accept_rmse_m else "NOT equal"
    click.echo(
        f"{unit_id} against {against_id}: {len(same)} of {len(inner)} years on the "
        f"same flight. Largest RMSE away from the edge: {worst:.3f} m ({verdict} "
        f"at {accept_rmse_m} m)."
    )
    if out_dir is not None:
        path = write_comparison(rows, out_dir / f"chm_{unit_id}_vs_{against_id}.csv")
        click.echo(f"Wrote {path}")


@grid.command("status")
@click.option("--run-tag", default=None, help="Only this run tag.")
@click.option(
    "--batch",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Only the units of this batch file.",
)
@click.option(
    "--problems", is_flag=True, help="Only rows that are not done or running."
)
@click.option("--no-sacct", is_flag=True, help="Do not ask Slurm about jobs.")
@click.option("--quiet", is_flag=True, help="Write status.csv without printing.")
def status(
    run_tag: str | None,
    batch: Path | None,
    problems: bool,
    no_sacct: bool,
    quiet: bool,
) -> None:
    """Show the progress of every unit and run tag; write status.csv."""
    import pandas as pd

    from csdv_core.grid.status import collect_status, write_status
    from csdv_core.grid.units import grid_paths, read_batch

    paths = grid_paths()
    unit_ids = [u.unit_id for u in read_batch(batch)] if batch else None
    rows = collect_status(
        paths, unit_ids=unit_ids, run_tag=run_tag, use_sacct=not no_sacct
    )
    # Only a full listing replaces status.csv.
    if unit_ids is None and run_tag is None:
        write_status(paths, rows)
    if quiet:
        return
    if not rows:
        click.echo(f"No units under {paths.grid_dir / 'units'}")
        return
    table = pd.DataFrame([vars(r) for r in rows]).drop(columns="run_dir")
    if problems:
        active = ("PENDING", "RUNNING", "REQUEUED", "CONFIGURING", "COMPLETING")
        table = table[
            (table["state"] != "done")
            & ~table["state"].str.contains("|".join(active), regex=True)
        ]
    with pd.option_context("display.max_colwidth", 120, "display.width", 250):
        click.echo(table.to_string(index=False))
    n_done = int((pd.DataFrame([vars(r) for r in rows])["state"] == "done").sum())
    click.echo(f"\n{n_done}/{len(rows)} done. Ledger: {paths.ledger}")


@grid.command("export")
@click.option("--unit", "unit_id", required=True, help="Unit ID.")
@click.option("--run-tag", default="default", show_default=True)
@click.option("--no-quicklooks", is_flag=True)
@click.option("--quicklook-res-m", default=3.0, show_default=True, type=float)
@click.option("--overwrite-quicklooks", is_flag=True)
@click.option(
    "--variant",
    default=None,
    help="Copy only the map of this other checkpoint (<run>/models/NAME) to "
    "run_layers/<unit>/<tag>/models/NAME. The default map and the rest of "
    "the export are left as they are.",
)
def export(
    unit_id: str,
    run_tag: str,
    no_quicklooks: bool,
    quicklook_res_m: float,
    overwrite_quicklooks: bool,
    variant: str | None,
) -> None:
    """Write a run's small download set to <export dir>/runs/<tag>/<unit>/."""
    from csdv_core.grid.export import export_run, export_variant
    from csdv_core.grid.units import grid_paths

    _setup_logging()
    if variant:
        try:
            files = export_variant(grid_paths(), unit_id, run_tag, variant)
        except FileNotFoundError as exc:
            raise click.ClickException(str(exc)) from exc
        where = files[0].parent if files else "nothing"
        click.echo(f"{where} ({len(files)} files)")
        return
    try:
        result = export_run(
            grid_paths(),
            unit_id,
            run_tag,
            quicklooks=not no_quicklooks,
            quicklook_res_m=quicklook_res_m,
            overwrite_quicklooks=overwrite_quicklooks,
        )
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"{result.export_dir} ({result.size_mb:.1f} MB)")


@grid.command("check")
@click.option(
    "--export-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Export folder. Default: $CSDV_EXPORT_DIR, else results/chpc_exports.",
)
@click.option("--unit", "unit_id", default=None, help="Only this unit.")
@click.option("--run-tag", default=None, help="Only this run tag.")
@click.option("--no-write", is_flag=True, help="Do not write check.md/check.json.")
@click.option("--verbose", is_flag=True, help="Print the detail of passed checks.")
def check(
    export_dir: Path | None,
    unit_id: str | None,
    run_tag: str | None,
    no_write: bool,
    verbose: bool,
) -> None:
    """Check exported runs for completeness and internal agreement.

    Writes check.md and check.json into each run's export folder and exits
    with an error when any check fails.
    """
    import os

    from csdv_core.grid.check import FAIL, PASS, check_run, find_runs, write_check
    from csdv_core.io.paths import project_paths

    _setup_logging()
    if export_dir is None:
        env = os.environ.get("CSDV_EXPORT_DIR")
        export_dir = Path(env) if env else project_paths().results_root / "chpc_exports"
    runs = find_runs(export_dir, unit_id, run_tag)
    if not runs:
        raise click.ClickException(f"No exported runs under {export_dir / 'runs'}")
    failed = []
    for unit, tag in runs:
        result = check_run(export_dir, unit, tag)
        click.echo(f"\n== {unit} {tag}: {result.status.upper()}")
        for r in result.results:
            if verbose or r.status != PASS:
                click.echo(f"   {r.status:<4}  {r.name}: {r.detail}")
            else:
                click.echo(f"   {r.status:<4}  {r.name}")
        if not no_write:
            write_check(result)
        if result.status == FAIL:
            failed.append(f"{unit} {tag}")
    if failed:
        raise click.ClickException(f"Checks failed: {', '.join(failed)}")


@grid.command("webmap")
@click.option(
    "--batch",
    "batches",
    required=True,
    multiple=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Batch file of the block. Give it once per file.",
)
@click.option("--out", "out_dir", required=True, type=click.Path(path_type=Path))
@click.option(
    "--export-dir",
    default=None,
    type=click.Path(file_okay=False, path_type=Path),
    help="Exports folder (run_layers, quicklooks). Default: $CSDV_EXPORT_DIR.",
)
@click.option(
    "--data-root",
    default=None,
    type=click.Path(file_okay=False, path_type=Path),
    help="Data folder with naip/<unit>/<year> mosaics. Without it the 3 m "
    "quicklooks of the exports are drawn.",
)
@click.option("--title", default="Disturbance map", show_default=True)
@click.option("--run-tag", default="default", show_default=True)
@click.option(
    "--naip-zoom",
    default=14,
    show_default=True,
    type=int,
    help="Deepest zoom of the image tiles. 14 is about 3.7 m at 39 degrees "
    "north. One less is a quarter of the size.",
)
@click.option("--model-zoom", default=13, show_default=True, type=int)
@click.option(
    "--threshold",
    default=90,
    show_default=True,
    type=int,
    help="Probability in percent from which a cause is drawn.",
)
@click.option("--years", default=None, help="Only these image years, e.g. 2018,2022.")
@click.option("--workers", default=4, show_default=True, type=int)
@click.option("--budget-gb", default=None, type=float, help="Stop above this size.")
@click.option("--tmp-dir", default=None, type=click.Path(path_type=Path))
@click.option(
    "--patches",
    default=None,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="patches.gpkg of the block: adds a layer with one cause per patch.",
)
@click.option(
    "--model",
    "models",
    multiple=True,
    help="Training run of a checkpoint to compare. Repeatable: the page then "
    "has a switch between the runs and a layer of their agreement. A run's "
    "map is run_layers/<unit>/<tag>/models/RUN, or the default map of a unit "
    "that is of that run.",
)
@click.option(
    "--model-patches",
    multiple=True,
    metavar="RUN=PATH",
    help="patches.gpkg of a run of --model. Repeatable.",
)
@click.option(
    "--layers",
    default=None,
    help="Only these layers of a model, e.g. cause,patch (of prob, cause, patch).",
)
@click.option(
    "--no-naip",
    is_flag=True,
    help="No image tiles: the model's layers over online imagery.",
)
@click.option(
    "--naip-url",
    default=None,
    help="Address of another page of the block: its image tiles of --years "
    "are drawn in place of tiles of this page.",
)
@click.option("--overwrite", is_flag=True, help="Cut layers again that exist.")
@click.option(
    "--overwrite-model",
    is_flag=True,
    help="Cut the model's layers again and keep the images.",
)
def webmap_cmd(
    batches: tuple[Path, ...],
    out_dir: Path,
    export_dir: Path | None,
    data_root: Path | None,
    title: str,
    run_tag: str,
    naip_zoom: int,
    model_zoom: int,
    threshold: int,
    years: str | None,
    workers: int,
    budget_gb: float | None,
    tmp_dir: Path | None,
    patches: Path | None,
    models: tuple[str, ...],
    model_patches: tuple[str, ...],
    layers: str | None,
    no_naip: bool,
    naip_url: str | None,
    overwrite: bool,
    overwrite_model: bool,
) -> None:
    """One web page for a block of quads: images, loss and cause as tiles.

    The folder it writes is static and can be served as it is.
    """
    from csdv_core.grid.blockmap import BlockmapConfig, build_blockmap
    from csdv_core.grid.units import grid_paths

    pairs: list[tuple[str, Path]] = []
    for item in model_patches:
        run, _, path = item.partition("=")
        if run not in models or not Path(path).is_file():
            raise click.ClickException(
                f"--model-patches {item}: give RUN=PATH with a run of --model "
                "and a file that exists"
            )
        pairs.append((run, Path(path)))
    try:
        result = build_blockmap(
            BlockmapConfig(
                batches=batches,
                out_dir=out_dir,
                export_dir=export_dir or grid_paths().export_dir,
                data_root=data_root,
                title=title,
                run_tag=run_tag,
                naip_zoom=naip_zoom,
                model_zoom=model_zoom,
                threshold=threshold,
                years=tuple(int(y) for y in years.split(",")) if years else None,
                workers=workers,
                budget_gb=budget_gb,
                tmp_dir=tmp_dir,
                patches=patches,
                models=models,
                model_patches=tuple(pairs),
                layers=tuple(layers.split(",")) if layers else None,
                naip=not no_naip,
                naip_url=naip_url,
                overwrite=overwrite,
                overwrite_model=overwrite_model,
            )
        )
    except (ValueError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        f"{result.quads} quads, image years {result.years}, "
        f"{len(result.intervals)} intervals, {result.megabytes:.0f} MB in {out_dir}"
    )
    if result.without_map:
        click.echo(
            f"{len(result.without_map)} quads have no model map: "
            f"{', '.join(result.without_map[:8])}"
        )
