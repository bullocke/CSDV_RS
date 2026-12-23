"""Tests for the MySQL side of a release: the SQL text, with no server."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from csdv_core.recovery import database, schema


def _release(folder: Path) -> Path:
    """A release of two patches, with a tab and a quote in its text."""
    folder.mkdir(parents=True)
    patches = schema.conform(
        gpd.GeoDataFrame(
            {
                "layer": "blk__m",
                "patch_id": ["a", "b"],
                "unit": "q1",
                "cause": ["harvest", "wind"],
                "interval": "2014_2016",
                "area_ha": [0.36, 0.5],
                "date_a": [date(2014, 6, 1), date(2014, 6, 2)],
                "canopy_loss_frac": [0.9, 0.2],
                "on_edge": [True, False],
                "lon": [-86.0, -86.1],
                "lat": [39.0, 39.1],
            },
            geometry=[box(0, 0, 60, 60), box(100, 0, 160, 60)],
            crs=5070,
        ),
        "patches",
    )
    patches.to_parquet(folder / "patches.parquet", index=False)
    years = schema.conform(
        pd.DataFrame(
            {
                "layer": "blk__m",
                "patch_id": ["a", "a", "b"],
                "unit": "q1",
                "year": [2014, 2016, 2016],
                "chm_mean": [20.0, float("nan"), 12.5],
                "unavailable_reasons": [None, "crowns: it's\tgone", None],
            }
        ),
        "patch_years",
    )
    years.to_parquet(folder / "patch_years.parquet", index=False)
    runs = schema.conform(pd.DataFrame({"run_id": ["blk__m__k"]}), "runs")
    runs.to_parquet(folder / "runs.parquet", index=False)
    schema.columns_frame().to_csv(folder / "columns.csv", index=False)
    return folder


def test_form_names_every_field_once_and_gives_each_a_state() -> None:
    form = database.load_form()
    rows = database.form_field_rows(form)
    for view in {r["view"] for r in rows}:
        names = [r["name"] for r in rows if r["view"] == view]
        assert len(names) == len(set(names)), view
        assert names[0] == "stand_id"
    assert {r["state"] for r in rows} <= set(database.STATES)
    assert len({r["view"] for r in rows}) == 8
    # A field that is said to hold a value has an expression to take it from.
    assert all(r["source"] for r in rows if r["state"] in ("filled", "differs"))
    # The metric set of an image year is in both tabs that show a year.
    for view in ("form_pre_disturbance", "form_monitoring"):
        assert "height_cv" in [r["name"] for r in rows if r["view"] == view]


def test_form_sources_are_columns_of_the_tables() -> None:
    """Every ``alias.column`` of an expression exists in the table of the alias."""
    tables = {
        "p": "patches",
        "y": "patch_years",
        "b": "patch_years",
        "r": "runs",
        "s": "sites",
    }
    review = "traj_class_reviewed review_notes qc_flag qc_reviewer qc_date".split()
    known = {alias: set(schema.column_names(t)) for alias, t in tables.items()}
    known["v"] = {*review, "figure_dir", "viewer_config", "layer", "patch_id"}
    form = database.load_form()
    texts = [r["source"] for r in database.form_field_rows(form) if r["source"]]
    texts += [t["from"] for t in form["tabs"]] + [form["components"]["from"]]
    for part in form["components"]["parts"].values():
        texts += list(part["columns"].values())
    for text in texts:
        for alias, column in re.findall(r"\b([pybrsv])\.`?(\w+)`?", text):
            assert column in known[alias], f"{alias}.{column} in {text!r}"


def test_extent_follows_the_cutoff_of_the_settings() -> None:
    def extent(**settings) -> str:
        rows = database.form_field_rows(settings=settings)
        return next(r["source"] for r in rows if r["name"] == "dist_extent")

    assert ">= 0.75" in extent()
    assert ">= 0.6" in extent(stand_replacing_frac=0.6)


def test_script_replaces_a_layer_and_keeps_the_review_tables(tmp_path: Path) -> None:
    release = _release(tmp_path / "rel")
    statements, counts = database.release_script(release, tmp_path / "work")
    assert counts == {
        "runs": 1,
        "patches": 2,
        "patch_years": 3,
        "sites": 0,
        "patch_shots": 0,
    }
    text = "\n".join(statements)
    assert "DROP TABLE IF EXISTS `patches`" not in text
    assert "DELETE FROM `patches` WHERE layer IN ('blk__m');" in text
    assert "DELETE FROM `runs` WHERE run_id IN ('blk__m__k');" in text
    assert "PRIMARY KEY (layer, patch_id, year)" in text
    assert "`patch_id` VARCHAR(64) NOT NULL" in text
    assert "CREATE TABLE IF NOT EXISTS `review_patches`" in text
    assert "CREATE OR REPLACE VIEW `form_post_disturbance`" in text
    assert "CREATE OR REPLACE VIEW `patch_summary`" in text
    # No statement drops or empties a review table.
    for name in database.REVIEW_TABLES:
        assert not re.search(rf"(DROP TABLE|DELETE FROM|TRUNCATE)[^;]*`{name}`", text)
    loads = [s for s in statements if s.startswith("LOAD DATA")]
    assert len(loads) == 3
    assert "ST_GeomFromWKB(UNHEX(@g), 5070)" in text
    lines = (tmp_path / "work" / "patch_years.tsv").read_text().splitlines()
    assert len(lines) == 3
    assert "\\N" in lines[1] and "it's\\tgone" in lines[1]

    fresh, _ = database.release_script(release, tmp_path / "work", fresh=True)
    assert "DROP TABLE IF EXISTS `patches`;" in fresh
    assert not any("review_patches" in s for s in fresh if s.startswith("DROP TABLE"))


def test_inserts_carry_the_same_rows_without_a_file(tmp_path: Path) -> None:
    release = _release(tmp_path / "rel")
    statements, _ = database.release_script(
        release, tmp_path / "work", inserts=True, insert_rows=2
    )
    assert not (tmp_path / "work").exists()
    inserts = [s for s in statements if s.startswith("INSERT INTO `patch_years`")]
    assert len(inserts) == 2
    assert "'crowns: it''s\\tgone'" in inserts[0]
    patches = next(s for s in statements if s.startswith("INSERT INTO `patches`"))
    assert patches.count("ST_GeomFromWKB(UNHEX('") == 2
    assert ", NULL," in patches
    assert "'2014-06-01'" in patches and ", 0.36" in patches


def test_load_sends_every_statement_and_checks_the_rows(tmp_path: Path) -> None:
    release = _release(tmp_path / "rel")
    sent: list[str] = []
    rows = {"runs": 1, "patches": 2, "patch_years": 3, "sites": 0, "patch_shots": 0}

    def run(statement: str) -> str:
        sent.append(statement)
        found = re.match(r"SELECT COUNT\(\*\) FROM `(\w+)`", statement)
        return f"{rows[found.group(1)]}\n" if found else ""

    found = database.load_release(release, run, tmp_path / "work")
    assert found["patch_years"] == (3, 3)
    assert not list((tmp_path / "work").glob("*.tsv"))
    rows["patches"] = 1
    with pytest.raises(RuntimeError, match="differ"):
        database.load_release(release, run, tmp_path / "work")


def test_client_keeps_the_password_out_of_the_command() -> None:
    client = database.Client(
        "csdv", host="db.example.org", user="me", defaults_file=Path("my.cnf")
    )
    command = client.command()
    assert command[1] == "--defaults-extra-file=my.cnf"
    assert command[-1] == "csdv" and "--local-infile=1" in command
    assert not any("password" in part for part in command)


def test_summary_reads_columns_that_exist() -> None:
    text = database.summary_statement({"stand_replacing_frac": 0.6})
    assert ">= 0.6 THEN 'stand-replacing'" in text
    patches = set(schema.column_names("patches"))
    for column in re.findall(r"\bp\.`?(\w+)`?", text):
        assert column in patches, column
    years = set(schema.column_names("patch_years"))
    for column in re.findall(r"\by\.`?(\w+)`?", text):
        assert column in years, column
