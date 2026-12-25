"""csdv_core.label.cli: ``csdv label``, the labelling pipeline step by step."""

from __future__ import annotations

import logging
from pathlib import Path

import click

__all__ = ["label"]

#: What one verdict call cost in the example run, US dollars (two models, mixed
#: image sizes). Used only to forecast a run before it starts.
CALL_COST = 0.0081
#: What one polygon call cost in the scale test, US dollars.
POLYGON_COST = 0.0040
#: Exit codes of ``csdv label verdict`` that a job chain can tell apart: the
#: cap stopped the run, too many calls failed, too many windows lack requests.
EXIT_BUDGET = 3
EXIT_ERRORS = 4
EXIT_UNRENDERED = 5


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s"
    )
    for name in ("httpx", "rasterio", "csdv_core.download"):
        logging.getLogger(name).setLevel(logging.WARNING)


def _common(func):
    """Options that say where the label run and the disturbance runs are."""
    options = [
        click.option(
            "--label-dir",
            required=True,
            type=click.Path(file_okay=False, path_type=Path),
            help="Folder of the label run.",
        ),
        click.option(
            "--export-dir",
            default=None,
            type=click.Path(exists=True, file_okay=False, path_type=Path),
            help="Export folder with runs/<tag>/<unit>/. Default: "
            "$CSDV_EXPORT_DIR, else results/chpc_exports.",
        ),
        click.option("--run-tag", default="default", show_default=True),
        click.option(
            "--runs-dir",
            default=None,
            type=click.Path(exists=True, file_okay=False, path_type=Path),
            help="Folder with one run folder per unit, instead of an export. "
            "On CHPC: $CSDV_RESULTS_ROOT/disturbance, with --run-subdir.",
        ),
        click.option(
            "--run-subdir",
            default="",
            help="Sub-folder of each unit folder that holds the run (the run "
            "tag on CHPC).",
        ),
        click.option(
            "--layers-dir",
            default=None,
            type=click.Path(exists=True, file_okay=False, path_type=Path),
            help="Folder with pulled cell layers (<unit>/<tag>/). Default: "
            "<export-dir>/run_layers.",
        ),
        click.option(
            "--config",
            "config_path",
            default=None,
            type=click.Path(exists=True, dir_okay=False, path_type=Path),
            help="YAML with values that replace those of the packaged "
            "label.yaml (only the keys it names).",
        ),
    ]
    for option in reversed(options):
        func = option(func)
    return func


def _config(config_path: Path | None):
    """The packaged thresholds, with the values of ``config_path`` on top."""
    import yaml

    from csdv_core.config import load_label, load_yaml
    from csdv_core.config._models import LabelConfig

    if config_path is None:
        return load_label()
    merged = load_yaml("label")
    extra = yaml.safe_load(config_path.read_text()) or {}
    for section, values in extra.items():
        if isinstance(values, dict) and isinstance(merged.get(section), dict):
            merged[section] = {**merged[section], **values}
        else:
            merged[section] = values
    return LabelConfig.model_validate(merged)


def _run(
    label_dir, export_dir, run_tag, runs_dir, run_subdir, layers_dir, config_path=None
):
    from csdv_core.label.pipeline import LabelRun
    from csdv_core.review.config import default_export_dir

    if runs_dir is None:
        runs_dir = (export_dir or default_export_dir()) / "runs" / run_tag
    label_dir.mkdir(parents=True, exist_ok=True)
    return LabelRun(
        root=label_dir,
        runs_dir=runs_dir,
        run_tag=run_tag,
        run_subdir=run_subdir,
        layers_dir=layers_dir,
        cfg=_config(config_path),
    )


def _units(run, units: str | None) -> list[str]:
    if units:
        return [u.strip() for u in units.split(",") if u.strip()]
    found = []
    for folder in sorted(p for p in run.runs_dir.glob("*") if p.is_dir()):
        target = folder / run.run_subdir if run.run_subdir else folder
        if (target / "run_params.json").is_file():
            found.append(folder.name)
    return found


def _stages(stage: str | int | None) -> set[int] | None:
    """``--stage`` as a set: ``1``, or several as ``1,2``."""
    if stage is None or stage == "":
        return None
    try:
        return {int(part) for part in str(stage).split(",") if part.strip()}
    except ValueError as exc:
        raise click.BadParameter(
            f"--stage takes whole numbers such as 1 or 1,2, not {stage!r}"
        ) from exc


def _selected(
    run, windows: str | None, unit: str | None, stage: str | int | None = None
):
    table = run.windows()
    if unit:
        table = table[table["unit"] == unit]
    if windows:
        table = table[table["window_id"].isin(windows.split(","))]
    stages = _stages(stage)
    if stages is not None:
        if "stage" not in table:
            raise click.ClickException(
                "windows.csv has no stage column. It was drawn before stages "
                "existed. Select windows with --windows instead."
            )
        table = table[table["stage"].astype(int).isin(stages)]
    return table


def _stage_option(func):
    return click.option(
        "--stage",
        type=str,
        default=None,
        help="Only the windows of this stage (column `stage` of windows.csv), "
        "or of several stages as 1,2. Stage 1 is a small random part of the "
        "sample with the reviewed windows, to be judged and looked at before "
        "the rest.",
    )(func)


#: What a label folder holds once it has been rendered or judged.
_RENDERED = ("stacks", "requests", "render_done", "answers.jsonl")


@click.group()
def label() -> None:
    """Build training labels for a NAIP disturbance model.

    See docs/guides/disturbance_labels.md.
    """


@label.command("candidates")
@_common
@click.option("--units", default=None, help="Comma-separated unit IDs. Default: all.")
def candidates_cmd(units: str | None, **where) -> None:
    """Build the candidate set of every unit and report its size."""
    import pandas as pd

    _setup_logging()
    run = _run(**where)
    rows = []
    for unit_id in _units(run, units):
        frame = run.candidates(unit_id)
        big = frame[frame["area_ha"] >= run.cfg.candidates.min_ha]
        row = {"unit": unit_id, "below_min": int(len(frame) - len(big))}
        for source in ("di", "weak", "chm", "model"):
            part = big[big["source"] == source]
            row[f"{source}_n"] = len(part)
            row[f"{source}_ha"] = round(float(part["area_ha"].sum()), 1)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(run.root / "candidates" / "yield.csv", index=False)
    click.echo(table.to_string(index=False))


@label.command("sample")
@_common
@click.option("--units", default=None, help="Comma-separated unit IDs. Default: all.")
@click.option("--n-di", type=int, default=650, show_default=True)
@click.option("--n-other", type=int, default=150, show_default=True)
@click.option("--n-quiet", type=int, default=150, show_default=True)
@click.option("--seed", type=int, default=0, show_default=True)
@click.option(
    "--quiet-max-per-unit",
    type=int,
    default=25,
    show_default=True,
    help="Most quiet windows in one unit. Units with few quiet forest chips "
    "pass their share to the others, up to this number.",
)
@click.option(
    "--stage1-di",
    type=int,
    default=4,
    show_default=True,
    help="Windows per unit, seeded by a detected object, in stage 1.",
)
@click.option(
    "--stage1-other",
    type=int,
    default=2,
    show_default=True,
    help="Windows per unit, seeded by another object, in stage 1.",
)
@click.option(
    "--reviewed",
    "review_store",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Review GeoPackage of `csdv review`. Every interpreted polygon gets "
    "a window of its own, as a fixed reference inside the run.",
)
@click.option(
    "--quiet-intervals",
    "quiet_intervals_csv",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="CSV with columns unit and interval (e.g. 2016-2018). A quiet chip "
    "of a unit listed there needs to be quiet in one of its intervals only, "
    "not in all. For stable forest on off-season images.",
)
@click.option("--dry-run", is_flag=True, help="Report the sample, write nothing.")
@click.option("--overwrite", is_flag=True, help="Replace an existing windows.csv.")
@click.option(
    "--design",
    type=click.Choice(["strata", "classes"]),
    default="strata",
    show_default=True,
    help="strata: windows spread over what the detection found (the scale "
    "test). classes: windows spread over how the pair model and the "
    "detection relate, drawn larger than the budget and judged in part.",
)
@click.option(
    "--sites",
    "sites_csv",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="For --design classes: CSV with the column unit and, optionally, "
    "role (units with the role `test` are sampled without the model's map) "
    "and interval (the unit's priority interval, e.g. 2018-2021). Names the "
    "units of the sample unless --units does.",
)
@click.option(
    "--draw-per-stratum",
    type=int,
    default=8,
    show_default=True,
    help="For --design classes: seeds drawn per unit, class and priority.",
)
@click.option(
    "--stage1-per-unit",
    type=int,
    default=4,
    show_default=True,
    help="For --design classes: windows per unit in stage 1.",
)
@click.option(
    "--judged-per-window",
    type=int,
    default=2,
    show_default=True,
    help="For --design classes: candidates judged in a window, seed included.",
)
@click.option(
    "--edge-m",
    type=float,
    default=260.0,
    show_default=True,
    help="For --design classes: a seed lies mostly this far inside its unit.",
)
@click.option(
    "--quiet-offseason",
    is_flag=True,
    help="Judge quiet chips in each unit's intervals with a date outside "
    "May to September (all intervals where it has none), in place of "
    "--quiet-intervals.",
)
def sample_cmd(
    units,
    n_di,
    n_other,
    n_quiet,
    seed,
    quiet_max_per_unit,
    stage1_di,
    stage1_other,
    review_store,
    quiet_intervals_csv,
    dry_run,
    overwrite,
    design,
    sites_csv,
    draw_per_stratum,
    stage1_per_unit,
    judged_per_window,
    edge_m,
    quiet_offseason,
    **where,
) -> None:
    """Draw the sample of windows and forecast the cost of judging it.

    Window IDs follow the order of the sample, so a sample is drawn once per
    label folder. A folder that has been rendered or judged is not drawn
    again, with or without --overwrite.
    """
    from csdv_core.label.pipeline import window_parts
    from csdv_core.label.sample import SampleDesign, draw_windows

    _setup_logging()
    run = _run(**where)
    path = run.root / "windows.csv"
    if path.exists() and not (dry_run or overwrite):
        raise click.ClickException(f"{path} exists. Pass --overwrite to replace it.")
    used = [name for name in _RENDERED if (run.root / name).exists()]
    if used and not dry_run:
        raise click.ClickException(
            f"{run.root} already holds {', '.join(used)}. A new sample would "
            "give other windows the same IDs. Draw it into a new label folder."
        )
    if design == "classes":
        _sample_classes(
            run,
            units,
            sites_csv,
            quiet_intervals_csv,
            quiet_offseason,
            dry_run,
            draw_per_stratum=draw_per_stratum,
            stage1_per_unit=stage1_per_unit,
            judged_per_window=judged_per_window,
            edge_m=edge_m,
            seed=seed,
            n_quiet=n_quiet,
            quiet_max_per_unit=quiet_max_per_unit,
        )
        return
    quiet_intervals = _quiet_listed(quiet_intervals_csv)
    design = SampleDesign(
        n_di=n_di,
        n_other=n_other,
        n_quiet=n_quiet,
        seed=seed,
        quiet_max_per_unit=quiet_max_per_unit,
        stage1_di=stage1_di,
        stage1_other=stage1_other,
        quiet_intervals=quiet_intervals,
    )
    reviewed = None
    if review_store is not None:
        import geopandas as gpd

        done = set(gpd.read_file(review_store, layer="interpretations")["sample_id"])
        sample = gpd.read_file(review_store, layer="sample", ignore_geometry=True)
        sample = sample[sample["sample_id"].isin(done)]
        reviewed = [
            (str(u), int(o))
            for u, o in zip(sample["unit"], sample["object_id"], strict=True)
        ]
    table = draw_windows(run, _units(run, units), design, reviewed)
    judged = []
    for row in table.itertuples():
        parts = window_parts(run, row, with_stack=False)
        judged.append(int(parts.candidates["judged"].sum()))
    table["judged"] = judged
    table["chips"] = table["nx"] * table["ny"]
    click.echo(
        table.groupby("stratum")[["chips", "judged"]]
        .agg(["count", "sum", "mean"])
        .round(2)
        .to_string()
    )
    click.echo(
        table.pivot_table(
            index="unit",
            columns="stratum",
            values="chips",
            aggfunc="count",
            fill_value=0,
        ).to_string()
    )
    calls = 2 * int(table["judged"].sum())
    click.echo(
        f"{len(table)} windows, {int(table['chips'].sum())} chips, "
        f"{int(table['judged'].sum())} judged candidates "
        f"({table['judged'].mean():.2f} per window). Two verdicts each: {calls} "
        f"calls, about ${calls * CALL_COST:.0f} at list price."
    )
    for stage, part in table.groupby("stage"):
        n = int(part["judged"].sum())
        by = part["stratum"].value_counts().to_dict()
        click.echo(
            f"Stage {stage}: {len(part)} windows {by}, {n} judged candidates, "
            f"about ${2 * n * CALL_COST:.2f}."
        )
    if not dry_run:
        table.to_csv(path, index=False)
        _write_units(run)
        click.echo(f"Wrote {path}")


def _quiet_listed(path: Path | None) -> dict | None:
    """``--quiet-intervals`` as ``{unit: intervals}``, or None."""
    if path is None:
        return None
    import pandas as pd

    listed = pd.read_csv(path, dtype=str, comment="#")
    missing = {"unit", "interval"} - set(listed.columns)
    if missing:
        raise click.ClickException(
            f"{path} needs the columns {', '.join(sorted(missing))}"
        )
    return {
        unit: tuple(group["interval"].str.strip())
        for unit, group in listed.groupby(listed["unit"].str.strip())
    }


def _sites(sites_csv: Path | None) -> tuple[list[str] | None, set[str], dict]:
    """The units of a sites file, those set aside for testing, and the
    priority interval of each unit that has one."""
    import pandas as pd

    if sites_csv is None:
        return None, set(), {}
    sites = pd.read_csv(sites_csv, dtype=str, comment="#", keep_default_na=False)
    if "unit" not in sites:
        raise click.ClickException(f"{sites_csv} needs the column unit")
    listed = [u.strip() for u in sites["unit"] if u.strip()]
    plain: set[str] = set()
    priority: dict[str, str] = {}
    if "role" in sites:
        plain = set(sites.loc[sites["role"].str.strip() == "test", "unit"])
    if "interval" in sites:
        priority = {
            u.strip(): i.strip()
            for u, i in zip(sites["unit"], sites["interval"], strict=True)
            if i.strip()
        }
    return listed, plain, priority


def _sample_classes(
    run,
    units: str | None,
    sites_csv: Path | None,
    quiet_intervals_csv: Path | None,
    quiet_offseason: bool,
    dry_run: bool,
    *,
    draw_per_stratum: int,
    stage1_per_unit: int,
    judged_per_window: int,
    edge_m: float,
    seed: int,
    n_quiet: int,
    quiet_max_per_unit: int,
) -> None:
    """The sample by class of ``csdv label sample --design classes``."""
    import pandas as pd

    from csdv_core.label.sample import SampleDesign
    from csdv_core.label.sample_classes import (
        ClassDesign,
        class_counts,
        draw_class_windows,
        offseason_intervals,
    )

    listed, plain, priority = _sites(sites_csv)
    unit_ids = _units(run, units) if units or listed is None else listed
    have = set(_units(run, None))
    absent = [u for u in unit_ids if u not in have]
    if absent:
        click.echo(
            f"{len(absent)} units have no run here and are left out: "
            f"{', '.join(absent[:8])}{' ...' if len(absent) > 8 else ''}"
        )
        unit_ids = [u for u in unit_ids if u in have]
    if not unit_ids:
        raise click.ClickException("No unit to sample.")
    for unit_id, interval in priority.items():
        if unit_id in unit_ids and interval not in run.unit(unit_id).intervals:
            raise click.ClickException(
                f"{unit_id}: its priority interval {interval} is not among "
                f"{', '.join(run.unit(unit_id).intervals)}"
            )
    quiet_intervals = _quiet_listed(quiet_intervals_csv)
    if quiet_offseason:
        quiet_intervals = offseason_intervals(run, unit_ids)
    design = ClassDesign(
        draw_per_stratum=draw_per_stratum,
        stage1_per_unit=stage1_per_unit,
        judged_per_window=judged_per_window,
        edge_m=edge_m,
        plain_units=frozenset(plain),
        priority=priority,
        seed=seed,
        quiet=SampleDesign(
            n_di=0,
            n_other=0,
            n_quiet=n_quiet,
            seed=seed,
            quiet_max_per_unit=quiet_max_per_unit,
            quiet_intervals=quiet_intervals,
        ),
    )
    counts = class_counts(run, unit_ids, design)
    table, judged = draw_class_windows(run, unit_ids, design)
    if table.empty:
        raise click.ClickException("The sample is empty: no candidate, no quiet chip.")
    per_window = judged.groupby("window_id").size()
    table["judged"] = table["window_id"].map(per_window).fillna(0).astype(int)
    seeded = table[table["stratum"] != "quiet"]
    kind = seeded["sub_stratum"].str.rsplit("-", n=1).str[0]
    summary = (
        seeded.assign(cls=kind, staged=seeded["stage"] > 0)
        .groupby("cls")
        .agg(
            windows=("window_id", "size"),
            stage1=("staged", "sum"),
            judged=("judged", "sum"),
            units=("unit", "nunique"),
        )
    )
    pool = counts.assign(cls=counts["sub_stratum"].str.rsplit("-", n=1).str[0])
    summary["candidates"] = pool.groupby("cls")["candidates"].sum()
    click.echo(summary.to_string())
    n_quiet_drawn = int((table["stratum"] == "quiet").sum())
    stage1 = table[table["stage"] == 1]
    n1 = int(stage1["judged"].sum())
    n_all = int(table["judged"].sum())
    click.echo(
        f"{len(unit_ids)} units ({len(plain & set(unit_ids))} sampled without the "
        f"model). {len(seeded)} seeded windows drawn, {n_quiet_drawn} quiet. "
        f"Stage 1: {int((stage1['stratum'] != 'quiet').sum())} seeded windows, "
        f"{n1} judged candidates, about ${2 * n1 * CALL_COST:.2f}. Judging "
        f"every drawn window would be {n_all} candidates, about "
        f"${2 * n_all * CALL_COST:.0f}: `csdv label allocate` chooses what a "
        "later stage judges."
    )
    without = sorted(set(unit_ids) - set(seeded["unit"]))
    if without:
        click.echo(f"Units without a seeded window: {', '.join(without)}")
    if dry_run:
        return
    table.to_csv(run.root / "windows.csv", index=False)
    judged.to_csv(run.root / "judged.csv", index=False)
    counts.to_csv(run.root / "sample_strata.csv", index=False)
    _write_units(run)
    click.echo(f"Wrote {run.root / 'windows.csv'} and judged.csv")


@label.command("allocate")
@_common
@click.option(
    "--plan",
    "plan_csv",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="CSV with the columns unit, sub_stratum and n: the windows a stage "
    "adds in each stratum. An optional column season (nov-apr or may-oct) "
    "limits a row to seeds whose interval ends on an image of that season.",
)
@click.option("--stage", type=int, default=2, show_default=True)
@click.option(
    "--sites",
    "sites_csv",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="The sites file the sample was drawn with. Needed when the plan "
    "names seasons.",
)
@click.option(
    "--edge-m",
    type=float,
    default=260.0,
    show_default=True,
    help="The edge the sample was drawn with. Read when the plan names seasons.",
)
@click.option(
    "--data-root",
    default=None,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Root of the local mosaics, whose sidecars date each seed when the "
    "plan names seasons. Default: $CSDV_DATA_ROOT.",
)
@click.option("--dry-run", is_flag=True, help="Report the stage, write nothing.")
def allocate_cmd(
    plan_csv: Path,
    stage: int,
    sites_csv: Path | None,
    edge_m: float,
    data_root: Path | None,
    dry_run: bool,
    **where,
) -> None:
    """Choose the windows of a later stage of a sample by class.

    The sample was drawn larger than any budget, in a fixed order within
    each stratum. This command gives the next windows of each stratum to a
    stage, as the plan says, and updates the inclusion probabilities.
    Nothing is drawn again and no window ID changes. Windows that hold
    answers keep their stage. Given again for the same stage, it replaces
    the windows of that stage that are not judged yet.

    A plan row with a season splits its stratum by the season of the later
    image of the seed's interval, and the inclusion probabilities of that
    stratum are then counted per season. The image is that of the quad
    which covers the seed, read from the sidecar of the unit's mosaic as
    for a rendered window. The candidates of each season are listed again
    from the run, which needs the sites file and the edge of the draw. The
    command refuses when a stratum does not hold the number of candidates
    it held at the draw. A row with a season that asks for more windows
    than are left takes those that are left, and the command says so.
    """
    import shutil
    import time

    import pandas as pd

    from csdv_core.label import judge as J
    from csdv_core.label.sample_classes import (
        OFF_SEASON,
        ClassDesign,
        allocate_stage,
        seed_seasons,
    )

    _setup_logging()
    run = _run(**where)
    # Read with missing values as such: the inclusion probability of a
    # window that waits for a stage is empty, and stays a number column.
    table = pd.read_csv(run.root / "windows.csv", dtype={"window_id": str, "unit": str})
    if "rank" not in table or "stratum_n" not in table:
        raise click.ClickException(
            "windows.csv is not a sample by class (csdv label sample --design classes)."
        )
    plan = pd.read_csv(plan_csv, comment="#", dtype={"unit": str, "sub_stratum": str})
    answered = {r["window_id"] for r in J.read_records(run.answers) if not r["error"]}
    seeds = None
    if "season" in plan and plan["season"].fillna("").astype(str).str.strip().any():
        if sites_csv is None:
            raise click.ClickException("The plan names seasons: give --sites.")
        _, plain, priority = _sites(sites_csv)
        design = ClassDesign(
            edge_m=edge_m, plain_units=frozenset(plain), priority=priority
        )
        named = plan[plan["season"].fillna("").astype(str).str.strip() != ""]
        from csdv_core.io.paths import project_paths

        root = data_root or project_paths().data_root
        seeds = seed_seasons(run, sorted(set(named["unit"])), design, root)
        if seeds.attrs["run_dates"]:
            click.echo(
                f"{seeds.attrs['run_dates']} unit-years have no mosaic with a "
                f"sidecar under {root}/naip: their seeds take the season of "
                "the date the run records, the median over the unit's quads."
            )
    try:
        out = allocate_stage(table, plan, stage, judged_windows=answered, seeds=seeds)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    judged = pd.read_csv(run.root / "judged.csv", dtype=str)
    per_window = judged.groupby("window_id").size()
    chosen = out[out["stage"] == stage]
    n = int(chosen["window_id"].map(per_window).fillna(0).sum())
    kind = chosen["sub_stratum"].str.rsplit("-", n=1).str[0]
    click.echo(chosen.groupby(kind).size().rename("windows").to_string())
    click.echo(
        f"Stage {stage}: {len(chosen)} windows in {chosen['unit'].nunique()} units, "
        f"{n} judged candidates, about ${2 * n * CALL_COST:.2f} for the verdicts "
        f"and up to ${n * POLYGON_COST:.2f} for polygons."
    )
    clipped = out.attrs.get("clipped", [])
    if clipped:
        lacking = sum(asked - taken for _, _, asked, taken in clipped)
        click.echo(
            f"{len(clipped)} rows with a season asked for {lacking} more windows "
            "than their season has left, and took what is left:"
        )
        for unit_id, name, asked, taken in clipped:
            click.echo(f"  {unit_id} {name}: {asked} asked, {taken} taken")
    off = chosen[chosen["season"] == OFF_SEASON]
    if len(off):
        n_off = int(off["window_id"].map(per_window).fillna(0).sum())
        click.echo(
            f"In the strata split by season, {len(off)} of these windows and "
            f"{n_off} of the candidates end on a November to April image."
        )
    if dry_run:
        return
    path = run.root / "windows.csv"
    shutil.copy2(path, path.with_name(f"windows.{time.strftime('%Y%m%dT%H%M%S')}.csv"))
    out.to_csv(path, index=False)
    click.echo(f"Wrote {path}")


def _write_units(run) -> int:
    """Write units.csv, the list of units that have a window."""
    units = sorted(set(run.windows()["unit"]))
    (run.root / "units.csv").write_text("unit\n" + "".join(f"{u}\n" for u in units))
    return len(units)


@label.command("units")
@_common
def units_cmd(**where) -> None:
    """Write units.csv from windows.csv (after editing the windows by hand)."""
    run = _run(**where)
    click.echo(f"{_write_units(run)} units in {run.root / 'units.csv'}")


@label.command("render")
@_common
@click.option("--unit", default=None, help="Render the windows of one unit.")
@click.option("--windows", default=None, help="Comma-separated window IDs.")
@click.option(
    "--kind",
    type=click.Choice(["verdict", "polygon"]),
    default="verdict",
    show_default=True,
)
@click.option(
    "--naip-source",
    type=click.Choice(["local", "remote"]),
    default="remote",
    show_default=True,
    help="local: the unit's mosaics under the data root (CHPC). "
    "remote: Planetary Computer and the USDA service.",
)
@click.option(
    "--data-root",
    default=None,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Root of the local mosaics. Default: $CSDV_DATA_ROOT.",
)
@click.option(
    "--chips/--no-chips",
    "with_chips",
    default=False,
    help="Also write the four-band chips of every window.",
)
@click.option(
    "--check",
    is_flag=True,
    help="List the mosaics each window would read, render nothing.",
)
@_stage_option
def render_cmd(
    unit, windows, kind, naip_source, data_root, with_chips, check, stage, **where
):
    """Fetch the imagery of each window and write the request images."""
    import json

    from csdv_core.io.paths import project_paths
    from csdv_core.label.chips import write_naip_chips
    from csdv_core.label.naip import local_mosaics
    from csdv_core.label.pipeline import render_window, stack_complete
    from csdv_core.label.stacks import load_stack

    _setup_logging()
    run = _run(**where)
    table = _selected(run, windows, unit, stage)
    source = "local" if naip_source == "local" else None
    root = data_root or project_paths().data_root
    if check:
        missing, undated = 0, 0
        for unit_id in sorted(set(table["unit"])):
            for year in run.unit(unit_id).years:
                found = local_mosaics(root, unit_id, year)
                missing += not found
                note = ""
                if found and not found[0].with_suffix(".provenance.json").exists():
                    undated += 1
                    note = "  (no .provenance.json: windows take the unit's date)"
                click.echo(
                    f"{unit_id} {year}: {found[0] if found else 'MISSING'}{note}"
                )
        click.echo(
            f"{len(table)} windows, {missing} unit-years without a mosaic, "
            f"{undated} without a sidecar"
        )
        if missing:
            raise click.ClickException("Some mosaics are missing.")
        return
    if kind == "polygon":
        # Polygon requests follow the verdicts. Without them every window
        # would get an empty request list, and nothing would say why.
        from csdv_core.label import judge

        wanted = set(table["window_id"].astype(str))
        # A record with an error is a call that failed, not a verdict.
        verdicts = sum(
            rec["kind"] == "verdict"
            and rec["window_id"] in wanted
            and not rec.get("error")
            for rec in judge.read_records(run.answers)
        )
        if not verdicts:
            raise click.ClickException(
                f"{run.answers} holds no verdict for these windows. Polygon "
                "images are rendered from the verdicts: copy answers.jsonl "
                "into the label folder first (scripts/chpc/push_label_run.sh)."
            )
        click.echo(f"{verdicts} verdicts of these windows in {run.answers}")
    total = 0
    skipped: list[str] = []
    chips_written: set[str] = set()
    for n, row in enumerate(table.itertuples(), start=1):
        count = render_window(run, row, kind=kind, source=source, data_root=root)
        total += count
        if not stack_complete(run, row):
            # render_window has logged which years lack imagery.
            skipped.append(str(row.window_id))
            continue
        if with_chips:
            # A chip in two windows is written from the first, as `build` does.
            window = run.window(row)
            mine = {c.chip_id for c in window.chips()} - chips_written
            write_naip_chips(
                window,
                load_stack(run.root / "stacks" / window.window_id),
                run.root / "chips",
                only=mine,
            )
            chips_written |= mine
        logging.getLogger(__name__).info(
            "%d/%d %s: %d %s requests", n, len(table), row.window_id, count, kind
        )
    click.echo(
        f"{total} {kind} requests in {len(table) - len(skipped)} of "
        f"{len(table)} windows"
    )
    rules: dict[str, int] = {}
    mixed = 0
    for row in table.itertuples():
        meta = run.root / "stacks" / str(row.window_id) / "meta.json"
        if not meta.exists():
            continue
        for info in json.loads(meta.read_text())["years"].values():
            rule = info.get("date_rule") or "unknown"
            rules[rule] = rules.get(rule, 0) + 1
            mixed += bool(info.get("mixed_dates"))
    click.echo(
        "Dates of the window-years: "
        + ", ".join(f"{n} by {rule}" for rule, n in sorted(rules.items()))
        + f". {mixed} hold two flight dates."
    )
    if rules.get("mosaic_name"):
        click.echo(
            "Dates by mosaic_name are the unit's median date, which can be "
            "months from the window's own. Their mosaics lack a readable "
            ".provenance.json."
        )
    if skipped:
        click.echo(
            f"Skipped, imagery incomplete ({len(skipped)}): {', '.join(skipped)}. "
            "The reason for each is in stacks/<window>/meta.json under 'failed'."
        )


def _window_order(window_id: str) -> str:
    """A fixed pseudo-random order of windows.

    Calls are sent in this order, so that a run stopped by its cap or its
    walltime has judged a random part of the windows of every unit, not the
    first units of the table.
    """
    import hashlib

    return hashlib.sha1(str(window_id).encode()).hexdigest()


@label.command("verdict")
@_common
@click.option("--windows", default=None, help="Comma-separated window IDs.")
@click.option(
    "--kind",
    type=click.Choice(["verdict", "polygon"]),
    default="verdict",
    show_default=True,
)
@click.option(
    "--cap",
    type=float,
    required=True,
    help="Spending cap of this label run, US dollars. No default.",
)
@click.option("--workers", type=int, default=6, show_default=True)
@click.option("--dry-run", is_flag=True, help="Count the calls, send nothing.")
@click.option(
    "--batch-windows",
    type=int,
    default=16,
    show_default=True,
    help="Windows whose requests are sent together. The answers are written "
    "after each batch.",
)
@click.option(
    "--refuse-over-cap",
    is_flag=True,
    help="Send nothing when the expected cost of the new calls would take "
    "the run past the cap. For unattended jobs.",
)
@click.option(
    "--max-error-share",
    type=float,
    default=0.2,
    show_default=True,
    help=f"Exit with code {EXIT_ERRORS} when more than this share of the calls "
    "failed. A run in which most of the first calls fail stops at once.",
)
@click.option(
    "--max-unrendered-share",
    type=float,
    default=1.0,
    show_default=True,
    help=f"Exit with code {EXIT_UNRENDERED}, sending nothing, when more than "
    "this share of the selected windows has no request file.",
)
@_stage_option
def verdict_cmd(
    windows,
    kind,
    cap,
    workers,
    dry_run,
    batch_windows,
    refuse_over_cap,
    max_error_share,
    max_unrendered_share,
    stage,
    **where,
) -> None:
    """Send the rendered requests to the models (needs the API keys).

    Both models are called at the same time, on the requests of a batch of
    windows. Exit codes other than 0 and 1: 3 when the cap stopped the run,
    4 when too many calls failed, 5 when too many windows have no requests.
    """
    from concurrent.futures import ThreadPoolExecutor

    from csdv_core.label import judge as J
    from csdv_core.label.clients import estimate_cost
    from csdv_core.label.ledger import Ledger
    from csdv_core.label.pipeline import load_requests, request_index

    _setup_logging()
    log = logging.getLogger(__name__)
    run = _run(**where)
    ledger = Ledger(run.root, cap=cap)
    models = run.models if kind == "verdict" else (run.models[1],)
    name = "requests.jsonl" if kind == "verdict" else "polygons.jsonl"
    done = {J.record_key(r) for r in J.read_records(run.answers) if not r["error"]}
    table = _selected(run, windows, None, stage)
    window_ids = sorted((str(w) for w in table["window_id"]), key=_window_order)
    unrendered = [
        w for w in window_ids if not (run.root / "requests" / w / name).exists()
    ]
    # First the count, from the request files alone. Images are read only
    # for the batch that is about to be sent.
    todo: dict[str, dict[str, set[str]]] = {}
    calls, upper = 0, 0.0
    for wid in window_ids:
        for rec in request_index(run.root / "requests" / wid, name):
            for model in models:
                key = J.record_key(
                    {
                        "window_id": wid,
                        "cand_id": rec["cand_id"],
                        "kind": kind,
                        "model": model,
                        "extra": rec.get("extra", {}),
                    }
                )
                if key in done:
                    continue
                todo.setdefault(wid, {}).setdefault(model, set()).add(rec["cand_id"])
                calls += 1
                upper += estimate_cost(model, len(rec["images"]))
    expected = calls * (CALL_COST if kind == "verdict" else POLYGON_COST)
    click.echo(
        f"{calls} new {kind} calls, at most ${upper:.2f}, about "
        f"${expected:.2f} expected. Spent so far: ${ledger.spent():.2f} "
        f"of ${cap:.2f}."
    )
    if unrendered:
        click.echo(
            f"{len(unrendered)} of {len(table)} selected windows have no {name} "
            f"(not rendered, or not copied here) and are not counted: "
            f"{', '.join(sorted(unrendered)[:10])}"
            f"{' ...' if len(unrendered) > 10 else ''}"
        )
    if dry_run:
        return
    if len(table) and len(unrendered) / len(table) > max_unrendered_share:
        click.echo(
            f"More than {max_unrendered_share:.0%} of the windows lack {name}. "
            "Nothing was sent.",
            err=True,
        )
        raise click.exceptions.Exit(EXIT_UNRENDERED)
    if refuse_over_cap and ledger.spent() + expected > cap:
        click.echo(
            f"The expected cost would take the run to "
            f"${ledger.spent() + expected:.2f}, past the cap of ${cap:.2f}. "
            "Nothing was sent.",
            err=True,
        )
        raise click.exceptions.Exit(EXIT_BUDGET)
    sent, failed, budget_stop, gave_up = 0, 0, False, False
    pending = [w for w in window_ids if w in todo]
    for start in range(0, len(pending), max(1, batch_windows)):
        batch = pending[start : start + max(1, batch_windows)]
        items: dict[str, list] = {model: [] for model in models}
        for wid in batch:
            wanted = set().union(*todo[wid].values())
            for q in load_requests(run.root / "requests" / wid, name, only=wanted):
                for model, cand_ids in todo[wid].items():
                    if q.cand_id in cand_ids:
                        items[model].append((wid, q))
        with ThreadPoolExecutor(len(models)) as pool:
            futures = [
                pool.submit(
                    J.send_many,
                    ledger,
                    items[model],
                    model,
                    stage=kind,
                    workers=workers,
                )
                for model in models
                if items[model]
            ]
            records = [rec for future in futures for rec in future.result()]
        # A call the cap refused was never made. It leaves no record, and
        # the next run asks for it.
        budget_stop = budget_stop or any(r["error"] == "budget" for r in records)
        made = [r for r in records if r["error"] != "budget"]
        J.append_records(run.answers, made)
        sent += len(made)
        failed += sum(bool(r["error"]) for r in made)
        log.info(
            "%d of %d windows, %d calls, %d failed, $%.2f spent",
            min(start + len(batch), len(pending)),
            len(pending),
            sent,
            failed,
            ledger.spent(),
        )
        if budget_stop:
            break
        # A wrong key or a closed account fails every call. Stop early.
        if sent >= 20 and failed / sent > max(0.5, max_error_share):
            gave_up = True
            break
    click.echo(
        f"{sent} {kind} calls made, {failed} failed. Spent so far: "
        f"${ledger.spent():.2f} of ${cap:.2f}."
    )
    if budget_stop:
        click.echo("Stopped by the cap before every call was made.", err=True)
        raise click.exceptions.Exit(EXIT_BUDGET)
    # A handful of answers that cannot be read is normal (about one call in
    # 300 in the scale test) and must not stop a chain, so the share is
    # taken of at least 20 calls.
    if gave_up or failed > max_error_share * max(sent, 20):
        click.echo(
            f"{failed} of {sent} calls failed"
            f"{', stopped early' if gave_up else ''}. See the log for the errors.",
            err=True,
        )
        raise click.exceptions.Exit(EXIT_ERRORS)


@label.command("build")
@_common
@click.option("--windows", default=None, help="Comma-separated window IDs.")
@click.option(
    "--imagery/--no-imagery",
    "with_imagery",
    default=True,
    help="Use the window stacks (for missing-imagery pixels and the "
    "four-band chips). Without them only the label rasters are written.",
)
@_stage_option
def build_cmd(windows, with_imagery, stage, **where) -> None:
    """Route the answers and write the label rasters and the vector labels.

    The tables and labels.gpkg are written anew for the selected windows, so
    the last build of a run should select all of them.
    """
    import pandas as pd

    from csdv_core.label import diagnostics as D
    from csdv_core.label import export as E
    from csdv_core.label import judge as J
    from csdv_core.label.chips import write_label_chips, write_naip_chips
    from csdv_core.label.pipeline import build_window, window_dates

    _setup_logging()
    run = _run(**where)
    records = J.read_records(run.answers)
    chips: list[dict] = []
    cands: list[dict] = []
    events: list[dict] = []
    reviewed: list[dict] = []
    acquired: list[dict] = []
    intervals: list[dict] = []
    kept: list[dict] = []
    suspects: list[dict] = []
    written: set[str] = set()
    shared = 0
    for row in _selected(run, windows, None, stage).itertuples():
        built = build_window(run, row, records, with_stack=with_imagery)
        if built is None:
            continue
        window, stack = built.parts.window, built.parts.stack
        dates = (
            stack.dates
            if stack
            else (
                window_dates(run, window.window_id)
                or [built.parts.unit.dates[y] for y in built.parts.unit.years]
            )
        )
        # Two windows can hold the same chip of the lattice. The first window
        # in the order of windows.csv keeps it, so a chip has one set of
        # label rasters and one row.
        rows = write_label_chips(
            window,
            built.labels,
            run.root / "chips",
            dates=dates,
            native_m=stack.native_m if stack else None,
            skip=written,
        )
        shared += len(window.chips()) - len(rows)
        written.update(r["chip_id"] for r in rows)
        chips += rows
        if stack is not None:
            write_naip_chips(
                window, stack, run.root / "chips", only={r["chip_id"] for r in rows}
            )
            intervals += D.interval_rows(stack, window, built.labels, run.cfg)
            suspects += D.suspect_rows(stack, window, built.labels)
        kept += D.event_rows(window, built.labels, built.judged, run.cfg)
        cands += E.candidate_rows(built)
        events += E.event_rows(built, run)
        reviewed += E.reviewed_rows(built)
        acquired += E.acquisition_rows(run, window.window_id, window.unit)
    out = run.root / "labels"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(chips).to_parquet(run.root / "chips" / "chips.parquet", index=False)
    pd.DataFrame(intervals).to_csv(out / "intervals.csv", index=False)
    pd.DataFrame(kept).to_csv(out / "events_kept.csv", index=False)
    pd.DataFrame(suspects).to_csv(out / "suspects.csv", index=False)
    E.write_layers(
        out / "labels.gpkg",
        candidates=cands,
        events=events,
        reviewed=reviewed,
        acquisitions=acquired,
    )
    status = pd.Series([c["status"] for c in cands]).value_counts().to_dict()
    click.echo(f"{len(chips)} chips, {len(events)} events. Candidates: {status}")
    # Said in so many words, because a build on answers from before the
    # polygon calls looks complete and silently leaves every outline unextended.
    answered = sum(1 for rec in records if rec.get("kind") == "polygon")
    drawn = sum(
        1
        for event in events
        if str(event.get("geometry_source", "")).endswith("polygon")
    )
    click.echo(
        f"{answered} polygon answers read, {drawn} of {len(events)} events use a "
        "model polygon."
    )
    if events and not answered:
        click.echo(
            "WARNING: the answers hold no polygon. If polygons were asked for, "
            "push answers.jsonl again and build again.",
            err=True,
        )
    if run.cfg.routing.stressed_recovered == "background":
        recovered = sum(
            str(c.get("outcomes") or "").split("|").count("stressed_recovered")
            for c in cands
        )
        click.echo(
            f"{recovered} candidate intervals of recovered stress are background "
            "(routing.stressed_recovered)."
        )
    if shared:
        click.echo(
            f"{shared} chips lie in two windows and keep the labels of the first."
        )


@label.command("sheets")
@_common
@click.option("--windows", default=None, help="Comma-separated window IDs.")
@click.option(
    "--max-pairs",
    type=int,
    default=4,
    show_default=True,
    help="Pair sheets per window.",
)
@_stage_option
def sheets_cmd(windows, max_pairs, stage, **where) -> None:
    """Draw the overview and pair sheets of windows (needs their stacks)."""
    from csdv_core.label import judge as J
    from csdv_core.label import sheets as S
    from csdv_core.label.pipeline import build_window
    from csdv_core.label.requests import LOCATIONS

    _setup_logging()
    run = _run(**where)
    records = J.read_records(run.answers)
    out = run.root / "sheets"
    out.mkdir(parents=True, exist_ok=True)
    for row in _selected(run, windows, None, stage).itertuples():
        built = build_window(run, row, records)
        if built is None:
            continue
        unit, window, stack = built.parts.unit, built.parts.window, built.parts.stack
        note = getattr(row, "note", "") or getattr(row, "stratum", "")
        title = (
            f"{window.window_id}   {unit.unit} {unit.label}   "
            f"{LOCATIONS.get(unit.unit, '')}   [{note}]"
        )
        view = S.WindowView(
            window.window_id,
            title,
            window.bounds,
            stack,
            built.labels,
            built.judged,
            single_loss=2 not in run.cfg.policy.values(),
        )
        S.overview_sheet(view).save(out / f"{window.window_id}_overview.png")
        for chip, k, loss_px, ignore in S.choose_pairs(built.labels, window, max_pairs):
            notes = [S.pair_note(stack, built.labels, k, loss_px, ignore)]
            name = (
                f"{window.window_id}_pair_{chip.chip_id}_{stack.dates[k + 1][:4]}.png"
            )
            S.pair_sheet(
                view, chip.bounds, chip.chip_id, k, run.cfg.pooling, notes
            ).save(out / name)
    click.echo(f"Sheets in {out}")


#: A pixel darker than this in every band of a request image has no imagery.
_EMPTY_LEVEL = 12


@label.command("compare-renders")
@click.argument("first", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("second", type=click.Path(exists=True, file_okay=False, path_type=Path))
def compare_renders(first: Path, second: Path) -> None:
    """Compare the request images of two renders of the same windows.

    FIRST and SECOND are ``requests`` folders, for example one rendered from
    Planetary Computer and one from the mosaics on CHPC. Images are matched
    by window folder and file name.
    """
    import numpy as np
    from PIL import Image

    rows = []
    only_first = 0
    for path in sorted(first.rglob("*.jpg")):
        other = second / path.relative_to(first)
        if not other.exists():
            only_first += 1
            continue
        name = str(path.relative_to(first))
        a = np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)
        b = np.asarray(Image.open(other).convert("RGB"), dtype=np.int16)
        if a.shape != b.shape:
            rows.append((name, float("nan"), float("nan")))
            continue
        # A window on the edge of its unit is black beyond the unit's mosaic
        # in a local render and filled from the next quad in a remote one.
        # The two are compared where both have imagery.
        empty = (a.max(axis=2) < _EMPTY_LEVEL) | (b.max(axis=2) < _EMPTY_LEVEL)
        diff = np.abs(a - b).mean(axis=2)
        both = float(diff[~empty].mean()) if (~empty).any() else float("nan")
        rows.append((name, both, float(empty.mean())))
    if not rows:
        raise click.ClickException("No request image is in both folders.")
    diffs = np.array([d for _, d, _ in rows])
    gaps = np.array([g for _, _, g in rows])
    worst = sorted(rows, key=lambda r: -np.nan_to_num(r[1], nan=1e9))[:5]
    click.echo(
        f"{len(rows)} images in both, {only_first} only in the first. Mean "
        f"absolute difference per image where both have imagery: median "
        f"{np.nanmedian(diffs):.2f}, 90th percentile "
        f"{np.nanpercentile(diffs, 90):.2f} (grey levels of 255). Different "
        f"size: {int(np.isnan(gaps).sum())}."
    )
    for name, diff, _ in worst:
        click.echo(f"  {diff:6.2f}  {name}")
    partial = sorted((r for r in rows if r[2] > 0.05), key=lambda r: -r[2])
    if partial:
        windows = sorted({Path(name).parts[0] for name, _, _ in partial})
        click.echo(
            f"{len(partial)} images lack imagery over more than 5% of the view in "
            f"one of the renders (windows: {', '.join(windows)}). Largest share:"
        )
        for name, _, gap in partial[:5]:
            click.echo(f"  {gap:6.0%}  {name}")


@label.command("webmap")
@click.option(
    "--label-dir",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Folder of the label run (labels/labels.gpkg, sites.csv).",
)
@click.option(
    "--out",
    "out_dir",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Folder of the page, for example a folder under ~/public_html.",
)
@click.option(
    "--export-dir",
    default=None,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Export folder with quicklooks/ and run_layers/. Default: "
    "$CSDV_EXPORT_DIR, else results/chpc_exports.",
)
@click.option(
    "--data-root",
    default=None,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Data folder with naip/<unit>/<year>/ mosaics. Without it, or for "
    "a year without a mosaic, the 3 m quicklooks of the exports are drawn.",
)
@click.option(
    "--sites",
    "sites_csv",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Site table. Default: sites.csv of the label run.",
)
@click.option("--title", default="Training labels", show_default=True)
@click.option(
    "--resolution",
    type=float,
    default=1.2,
    show_default=True,
    help="Ground resolution of the images in metres. A 4.8 km place with "
    "eight years is about 15 MB at 1.2 m and four times that at 0.6 m.",
)
@click.option("--units", default=None, help="Comma-separated unit IDs. Default: all.")
@click.option(
    "--examples",
    type=int,
    default=12,
    show_default=True,
    help="Example events per loss type.",
)
@click.option("--run-tag", default="default", show_default=True)
@click.option("--workers", type=int, default=1, show_default=True)
@click.option("--overwrite", is_flag=True, help="Draw existing images again.")
@click.option(
    "--budget-gb",
    type=float,
    default=6.0,
    show_default=True,
    help="Stop after the first place when the whole page is projected to be "
    "larger than this. 0 for no limit.",
)
def webmap_cmd(
    label_dir,
    out_dir,
    export_dir,
    data_root,
    sites_csv,
    title,
    resolution,
    units,
    examples,
    run_tag,
    workers,
    overwrite,
    budget_gb,
) -> None:
    """Write a static map page of the label run: images, labels, model map."""
    from csdv_core.label.webmap import WebmapConfig, build_webmap
    from csdv_core.review.config import default_export_dir

    _setup_logging()
    try:
        result = build_webmap(
            WebmapConfig(
                label_dir=label_dir,
                out_dir=out_dir,
                export_dir=export_dir or default_export_dir(),
                data_root=data_root,
                sites_csv=sites_csv,
                title=title,
                resolution=resolution,
                units=tuple(u.strip() for u in units.split(",")) if units else None,
                examples=examples,
                run_tag=run_tag,
                workers=workers,
                overwrite=overwrite,
                budget_gb=budget_gb or None,
            )
        )
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    for unit in result.skipped:
        click.echo(f"{unit}: no image, left out", err=True)
    click.echo(
        f"{result.places} places, {result.events} events, {result.images} images "
        f"drawn, {result.megabytes:.0f} MB in {out_dir}"
    )
    click.echo(f"Open {out_dir / 'index.html'}, or serve the folder.")


def _hold(path: Path | None) -> list[str]:
    """Window IDs of a hold list, one per line, ``#`` starts a comment."""
    if path is None:
        return []
    lines = (line.split("#")[0].strip() for line in path.read_text().splitlines())
    return [line for line in lines if line]


def _repair_options(func):
    options = [
        click.option(
            "--label-dir",
            required=True,
            type=click.Path(exists=True, file_okay=False, path_type=Path),
            help="Built label run (chips/ with chips.parquet). It is only read.",
        ),
        click.option(
            "--heights",
            "store",
            required=True,
            type=click.Path(file_okay=False, path_type=Path),
            help="Folder of the canopy heights, one small file per window.",
        ),
        click.option(
            "--hold",
            default=None,
            type=click.Path(exists=True, dir_okay=False, path_type=Path),
            help="File with window IDs to leave as they are, one per line.",
        ),
        click.option(
            "--config",
            "config_path",
            default=None,
            type=click.Path(exists=True, dir_okay=False, path_type=Path),
            help="YAML with values that replace those of the packaged label.yaml.",
        ),
    ]
    for option in reversed(options):
        func = option(func)
    return func


@label.command("repair-heights")
@_repair_options
@click.option("--threads", default=8, show_default=True, help="Reads at once.")
def repair_heights_cmd(label_dir, store, hold, config_path, threads) -> None:
    """Fetch the canopy heights that `csdv label repair` needs.

    Reads the public NAIP-CHM archive, so it needs internet. A window on disk
    is not read again.
    """
    from csdv_core.label.repair_run import fetch_heights, jobs, read_table

    _setup_logging()
    todo, held = jobs(read_table(label_dir), _config(config_path), _hold(hold))
    done = fetch_heights(todo, store, threads=threads)
    click.echo(
        f"{len(todo)} windows with loss ({held} held): {len(done['read'])} read, "
        f"{len(done['kept'])} on disk before, {len(done['failed'])} failed."
    )
    if done["failed"]:
        raise click.ClickException("Give the command again for the failed windows.")


@label.command("repair")
@_repair_options
@click.option(
    "--samples",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Samples of the wide classifier (npz with x, y, place, unit).",
)
@click.option(
    "--out",
    "out_dir",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="New label run. The source is not changed.",
)
@click.option("--workers", default=1, show_default=True, help="Processes.")
def repair_cmd(label_dir, store, hold, config_path, samples, out_dir, workers) -> None:
    """Redraw the loss outlines of a label run, as a new label run.

    Needs the heights of `csdv label repair-heights`. Give it again after a stop
    and it goes on where it was.
    """
    from csdv_core.label.repair_run import repair_run

    _setup_logging()
    done = repair_run(
        label_dir,
        out_dir,
        store,
        samples,
        _config(config_path),
        hold=_hold(hold),
        workers=workers,
    )
    ha = done.hectares
    click.echo(
        f"{done.windows} windows, {done.intervals} intervals: {done.status}. "
        f"{done.chips_changed} chips changed, {done.chips_linked} as before."
    )
    click.echo(
        f"Loss {ha.get('loss_before_ha', 0)} ha before, "
        f"{ha.get('loss_after_ha', 0)} ha after. Background "
        f"{ha.get('background_before_ha', 0)} ha before, "
        f"{ha.get('background_after_ha', 0)} ha after. See {out_dir}/repair.csv."
    )


@label.command("repair-look")
@click.option(
    "--label-dir",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="The label run before the repair.",
)
@click.option(
    "--repaired",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="The label run that `csdv label repair` wrote.",
)
@click.option(
    "--out",
    "out_dir",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
    help="Folder of the pictures.",
)
@click.option("--n", default=45, show_default=True, help="Intervals to draw.")
def repair_look_cmd(label_dir, repaired, out_dir, n) -> None:
    """Draw intervals before and after a repair, to be looked at."""
    from csdv_core.label.repair_look import write_look

    _setup_logging()
    done = write_look(label_dir, repaired, out_dir, n=n)
    click.echo(f"{len(done)} pictures in {out_dir}")
