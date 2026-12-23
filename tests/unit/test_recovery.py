"""Tests for the recovery tables: grid, metrics, tables and columns. No network."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from shapely.geometry import box

from csdv_core.download.naip_chm import NODATA
from csdv_core.recovery import schema, tables
from csdv_core.recovery.fetch import read_heights, year_path
from csdv_core.recovery.grid import CELL_M, CELL_PX, GSD, box_window, unit_grid
from csdv_core.recovery.metrics import MetricSettings, shot_records, unit_records
from csdv_core.recovery.version import run_key

EPSG = 26916
UNIT = "q3908662"
X0, Y0 = 1800 * CELL_M, 14000 * CELL_M
#: A 60 m patch cut between 2014 and 2016, and a later cut on its west half.
PATCH_A = box(X0 + 120, Y0 + 120, X0 + 180, Y0 + 180)
PATCH_B = box(X0 + 120, Y0 + 120, X0 + 150, Y0 + 180)
YEARS = (2012, 2014, 2016, 2018, 2020)


def _patches() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "patch_id": ["a", "b"],
            "date_a": ["2014-07-01", "2018-07-01"],
            "date_b": ["2016-07-01", "2020-07-01"],
            "interval": ["2014_2016", "2018_2020"],
            "area_ha": [0.36, 0.18],
        },
        geometry=[PATCH_A, PATCH_B],
        crs=f"EPSG:{EPSG}",
    )


def _heights(grid, year: int) -> np.ndarray:
    """Forest of 20 m, the east half of patch A cleared from 2016, 2018 failed."""
    arr = np.full((grid.height, grid.width), 20.0, dtype="float32")
    if year >= 2016:
        r0, c0, r1, c1 = box_window(
            grid, box(X0 + 150, Y0 + 120, X0 + 180, Y0 + 180).bounds
        )
        arr[r0:r1, c0:c1] = 0.5 if year == 2016 else 3.0
    if year == 2018:
        arr *= 0.3
    return arr


def _lowered_heights(grid, year: int) -> np.ndarray:
    """Patch A from 2016: east half cleared, one quarter lowered, one thinned.

    The 2016 flight reads every height at 0.8 of the other flights. The south
    west quarter falls from 20 to 6 m and the north west quarter to 11 m,
    which is 8.8 m as the 2016 flight reads it.
    """
    arr = np.full((grid.height, grid.width), 20.0, dtype="float32")
    if year >= 2016:
        for bounds, height in (
            ((X0 + 150, Y0 + 120, X0 + 180, Y0 + 180), 0.5),
            ((X0 + 120, Y0 + 120, X0 + 150, Y0 + 150), 6.0),
            ((X0 + 120, Y0 + 150, X0 + 150, Y0 + 180), 11.0),
        ):
            r0, c0, r1, c1 = box_window(grid, box(*bounds).bounds)
            arr[r0:r1, c0:c1] = height
    if year == 2016:
        arr *= 0.8
    return arr


def _oldgap_heights(grid, year: int) -> np.ndarray:
    """The heights of ``_heights`` with an old gap in the north west of patch A.

    A strip of 30 by 10 m is gap up to 2016 and grows to 4 m after.
    """
    arr = _heights(grid, year)
    r0, c0, r1, c1 = box_window(
        grid, box(X0 + 120, Y0 + 170, X0 + 150, Y0 + 180).bounds
    )
    arr[r0:r1, c0:c1] = 0.5 if year <= 2016 else 4.0
    if year == 2018:
        arr[r0:r1, c0:c1] *= 0.3
    return arr


def _crown_rows(
    points: list[tuple[float, float, float, float]], **fixed
) -> pd.DataFrame:
    """Crowns at ``(x, y, top height, biomass in kg)``."""
    return pd.DataFrame(
        {
            **fixed,
            "seed_x": [p[0] for p in points],
            "seed_y": [p[1] for p in points],
            "apex_h_m": [p[2] for p in points],
            "crown_diam_m": 6.0,
            "area_m2": 28.0,
            "agb_kg": [p[3] for p in points],
        }
    )


def _write_store(tmp_path: Path, heights=_heights):
    patches = _patches()
    grid = unit_grid(UNIT, patches, EPSG)
    for year in YEARS:
        path = year_path(tmp_path, UNIT, year)
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            dtype="uint16",
            nodata=NODATA,
            count=1,
            crs=f"EPSG:{EPSG}",
            transform=grid.transform,
            width=grid.width,
            height=grid.height,
            tiled=True,
            blockxsize=CELL_PX,
            blockysize=CELL_PX,
        ) as dst:
            dst.write((heights(grid, year) * 100).round().astype("uint16"), 1)
    return tmp_path, grid, patches


@pytest.fixture()
def store(tmp_path: Path):
    return _write_store(tmp_path)


def _records(store, **kwargs):
    folder, grid, patches = store
    cells = {
        year: pd.DataFrame(
            {
                "col": [c for c, _ in grid.cells],
                "row": [r for _, r in grid.cells],
                "item_id": f"tile_{year}",
                "date": f"{year}-07-01",
                "source_gsd": 0.6,
                "model": "m.pt",
                "n_valid": CELL_PX * CELL_PX,
                "n_sources": 1,
            }
        )
        for year in YEARS
    }
    with contextlib.ExitStack() as stack:
        datasets = {
            y: stack.enter_context(rasterio.open(year_path(folder, UNIT, y)))
            for y in YEARS
        }
        if "shots" in kwargs:
            return shot_records(datasets, grid, patches, cells=cells, **kwargs)
        return unit_records(datasets, grid, patches, cells=cells, **kwargs)


def test_grid_holds_patch_and_halo() -> None:
    grid = unit_grid(UNIT, _patches(), EPSG)
    assert grid.width % CELL_PX == 0 and grid.height % CELL_PX == 0
    r0, c0, r1, c1 = box_window(grid, PATCH_A.bounds)
    assert (r1 - r0, c1 - c0) == (round(60 / GSD), round(60 / GSD))
    assert set(grid.patch_cells) <= set(grid.cells)


def test_read_heights_gives_metres(store) -> None:
    folder, grid, _ = store
    with rasterio.open(year_path(folder, UNIT, 2012)) as src:
        arr = read_heights(src, box_window(grid, PATCH_A.bounds))
    assert arr.dtype == np.float32
    assert np.allclose(arr, 20.0)


def test_records_follow_a_loss_and_flag_a_failed_year(store) -> None:
    years, patches, timing = _records(store)
    a = years[years["patch_id"] == "a"].set_index("year")
    assert list(a.index) == list(YEARS)
    assert a.loc[2014, "crown_fraction"] == pytest.approx(1.0)
    assert a.loc[2016, "crown_fraction"] == pytest.approx(0.5, abs=0.02)
    assert a.loc[2016, "chm_mean"] == pytest.approx(10.25, abs=0.3)
    assert a.loc[2020, "newgap_cover"] == pytest.approx(1.0)
    assert a.loc[2016, "newgap_cover"] == pytest.approx(0.0)
    assert a.loc[2018, "chm_flag"] == "low"
    assert a.loc[2018, "ref_height_ratio"] == pytest.approx(0.3, abs=0.01)
    assert (a.drop(index=2018)["chm_flag"] == "ok").all()
    assert a.loc[2016, "image_date"] == "2016-07-01"
    row = patches.set_index("patch_id").loc["a"]
    assert (row["pre_year"], row["post_year"], row["last_year"]) == (2014, 2016, 2020)
    assert row["canopy_loss_frac"] == pytest.approx(0.5, abs=0.02)
    assert row["gap_patch_count"] == 1
    assert len(timing) == 2


def test_lowered_canopy_is_new_gap_and_flights_share_a_scale(tmp_path: Path) -> None:
    lowered = _write_store(tmp_path, _lowered_heights)
    years, patches, _ = _records(lowered, only=["a"])
    row = patches.iloc[0]
    assert (row["pre_year"], row["post_year"]) == (2014, 2016)
    assert row["comp_height_scale"] == pytest.approx(0.8, abs=0.005)
    # The thinned quarter (11 of 20 m) is residual only on the common scale.
    assert row["residual_frac"] == pytest.approx(0.25, abs=0.02)
    assert row["new_gap_frac"] == pytest.approx(0.75, abs=0.02)
    assert row["lowered_frac"] == pytest.approx(0.25, abs=0.02)
    assert row["canopy_loss_frac"] == pytest.approx(0.75, abs=0.02)
    a = years.set_index("year")
    # A third of the new gaps is lowered canopy of 2 m or more.
    assert a.loc[2016, "newgap_cover"] == pytest.approx(1 / 3, abs=0.02)
    assert a.loc[2016, "resid_cover"] == pytest.approx(1.0)

    # The rule of the protocol: canopy of 2 m or more in both years.
    _, plain, _ = _records(
        lowered, only=["a"], settings=MetricSettings(resid_keep_fraction=1e-6)
    )
    assert plain.iloc[0]["residual_frac"] == pytest.approx(0.5, abs=0.02)
    assert plain.iloc[0]["lowered_frac"] == pytest.approx(0.0, abs=1e-6)


def test_spread_persistence_and_loss_since_the_year_before(store) -> None:
    years, _, _ = _records(store, only=["a"])
    a = years.set_index("year")
    # Half of the patch at 20 m and half at 0.5 m.
    assert a.loc[2016, "chm_sd"] == pytest.approx(9.75, abs=0.1)
    assert a.loc[2016, "chm_cv"] == pytest.approx(9.75 / 10.25, abs=0.02)
    assert a.loc[2014, "chm_sd"] == pytest.approx(0.0, abs=1e-4)
    # The gap of 2016 is new, and the same ground is the gap of the 2018 flight.
    assert a.loc[2016, "gap_persist_share"] == pytest.approx(0.0)
    assert a.loc[2018, "gap_persist_share"] == pytest.approx(1.0)
    assert np.isnan(a.loc[2014, "gap_persist_share"])
    assert a.loc[2014, "loss_since_prev_frac"] == pytest.approx(0.0)
    assert a.loc[2016, "loss_since_prev_frac"] == pytest.approx(0.5, abs=0.02)
    # 2018 failed, so neither it nor the year after is compared.
    assert np.isnan(a.loc[2018, "loss_since_prev_frac"])
    assert np.isnan(a.loc[2020, "loss_since_prev_frac"])
    assert a.loc[2020, "resid_d_height_median_post"] == pytest.approx(0.0, abs=0.01)
    assert a.loc[2020, "newgap_d_height_median_post"] == pytest.approx(2.5, abs=0.01)
    # The patch was closed forest before the loss: there is no older gap.
    assert "oldgap_cover" not in a or a["oldgap_cover"].isna().all()


def test_older_gaps_are_followed_on_their_own(tmp_path: Path) -> None:
    years, patches, _ = _records(_write_store(tmp_path, _oldgap_heights), only=["a"])
    row = patches.iloc[0]
    assert row["preexisting_gap_frac"] == pytest.approx(300 / 3600, abs=0.01)
    a = years.set_index("year")
    assert a.loc[2016, "oldgap_cover"] == pytest.approx(0.0)
    assert a.loc[2020, "oldgap_cover"] == pytest.approx(1.0)
    assert a.loc[2020, "oldgap_height_median"] == pytest.approx(4.0, abs=0.01)
    assert a.loc[2020, "oldgap_d_height_median_post"] == pytest.approx(3.5, abs=0.01)
    # Of the gap of 2016, the strip is old and the cleared half is new.
    assert a.loc[2016, "gap_persist_share"] == pytest.approx(300 / 2100, abs=0.01)


def test_residual_crowns_and_the_biomass_of_the_reference_forest(store) -> None:
    in_patch = _crown_rows(
        [
            (X0 + 130, Y0 + 130, 20.0, 300.0),  # west half: residual canopy
            (X0 + 140, Y0 + 160, 10.0, 100.0),
            (X0 + 165, Y0 + 150, 4.0, 5.0),  # east half: new gap
        ],
        patch_id="a",
        year=2016,
    )
    near = _crown_rows(
        [
            (X0 + 102, Y0 + 130, 20.0, 500.0),  # 18 m west of the patch
            (X0 + 104, Y0 + 150, 20.0, 500.0),
            (X0 + 150, Y0 + 198, 20.0, 500.0),  # 18 m north of it
            (X0 + 150, Y0 + 104, 20.0, 500.0),  # 16 m south of it
            (X0 + 130, Y0 + 130, 20.0, 300.0),  # inside the patch
            (X0 + 115, Y0 + 150, 20.0, 900.0),  # 5 m away: before the ring starts
            (X0 + 80, Y0 + 150, 20.0, 900.0),  # 40 m away: beyond the crown zone
        ],
        year=2016,
    )
    years, _, _ = _records(
        store, only=["a"], crowns={2016: in_patch}, ring_crowns={2016: near}
    )
    a = years.set_index("year")
    assert a.loc[2016, "crown_count"] == 3
    assert a.loc[2016, "resid_crown_count"] == 2
    assert a.loc[2016, "resid_crown_height_mean"] == pytest.approx(15.0)
    assert a.loc[2016, "resid_agb_mg"] == pytest.approx(0.4)
    # The ring from 10 to 25 m around a square of 60 m, corners rounded.
    ring_ha = (240 * 15 + np.pi * (25**2 - 10**2)) / 1e4
    assert a.loc[2016, "ref_agb_mg_ha"] == pytest.approx(2.0 / ring_ha, rel=0.03)
    # A year without a table of crowns near the patches has no value.
    assert np.isnan(a.loc[2014, "ref_agb_mg_ha"])


def test_shot_footprints_see_their_own_part_of_the_patch(store) -> None:
    shots = pd.DataFrame(
        {
            "shot_number": [11, 12, 13, 14],
            "time": pd.to_datetime(
                ["2019-06-01", "2015-06-01", "2019-06-01", "2019-06-01"], utc=True
            ),
            # In the cleared half, in the kept half, on the line between
            # them, and 30 m outside the patch.
            "x": [X0 + 165, X0 + 135, X0 + 150, X0 + 90],
            "y": [Y0 + 150, Y0 + 150, Y0 + 150, Y0 + 150],
        }
    )
    near = _crown_rows(
        [(X0 + 135, Y0 + 150, 20.0, 400.0), (X0 + 137, Y0 + 152, 20.0, 600.0)],
        year=2014,
    )
    *_, rows = _records(
        store, only=["a"], shots=shots, ring_crowns={2014: near, 2020: near.iloc[:0]}
    )
    rows = rows.set_index("shot_number")
    assert sorted(rows.index) == [11, 12, 13]
    cleared, kept, line = rows.loc[11], rows.loc[12], rows.loc[13]
    assert cleared["fp_share_in"] == pytest.approx(1.0)
    assert cleared["fp_new_gap_frac"] == pytest.approx(1.0)
    assert kept["fp_residual_frac"] == pytest.approx(1.0)
    assert line["fp_new_gap_frac"] == pytest.approx(0.5, abs=0.03)
    assert line["fp_residual_frac"] == pytest.approx(0.5, abs=0.03)
    # 2018 failed, so a shot of 2019 takes 2020, where the cut is back at 3 m.
    assert cleared["fp_year"] == 2020 and cleared["fp_days_apart"] == 396
    assert cleared["fp_chm_mean"] == pytest.approx(3.0, abs=0.01)
    assert cleared["fp_cover"] == pytest.approx(1.0)
    assert cleared["fp_agb_mg_ha"] == 0.0
    assert kept["fp_year"] == 2014 and kept["fp_days_apart"] == -335
    assert kept["fp_chm_p98"] == pytest.approx(20.0, abs=0.01)
    assert kept["fp_ref_chm_mean"] == pytest.approx(20.0, abs=0.01)
    assert kept["fp_agb_mg_ha"] == pytest.approx(1.0 / (np.pi * 12.5**2 / 1e4))
    table = tables.patch_shots_table(
        rows.reset_index(), layer="blk__m", unit=UNIT, run_id="blk__m__k"
    )
    assert list(table.columns) == schema.column_names("patch_shots")
    assert list(table["shot_number"]) == [11, 12, 13]


def test_split_without_reference_forest_compares_years_as_they_are(
    tmp_path: Path,
) -> None:
    lowered = _write_store(tmp_path, _lowered_heights)
    _, patches, _ = _records(
        lowered, only=["a"], settings=MetricSettings(min_ref_pixels=10**9)
    )
    row = patches.iloc[0]
    assert row["comp_basis"] == "pre_post"
    assert np.isnan(row["comp_height_scale"])
    # 8.8 m is under half of 20 m, so the thinned quarter is lost as well.
    assert row["residual_frac"] == pytest.approx(0.0, abs=0.02)
    assert row["lowered_frac"] == pytest.approx(0.5, abs=0.02)


def test_before_year_skips_a_failed_year(store) -> None:
    _, patches, _ = _records(store, only=["b"])
    row = patches.iloc[0]
    assert row["patch_id"] == "b"
    assert row["pre_year"] == 2016
    assert row["post_year"] == 2020


def test_reference_keeps_other_patches_out(store) -> None:
    years, _, _ = _records(store, only=["b"])
    # Patch A lies beside patch B and was cut: none of it may be reference.
    assert (years["ref_cover"] == 1.0).all()


def test_few_years_get_no_flag(store) -> None:
    folder, grid, patches = store
    with rasterio.open(year_path(folder, UNIT, 2018)) as src:
        years, rows, _ = unit_records(
            {2018: src}, grid, patches, settings=MetricSettings()
        )
    assert set(years["chm_flag"]) == {"few_years"}
    rows = rows.set_index("patch_id")
    # 2018 follows the loss of patch A and has no year before it to compare with.
    assert rows.loc["a", "post_year"] == 2018
    assert rows.loc["a", "comp_basis"] == "post_only"
    assert pd.isna(rows.loc["b", "post_year"])


def test_repeat_table_finds_the_later_loss() -> None:
    repeats = tables.repeat_table(_patches()).set_index("patch_id")
    assert repeats.loc["a", "repeat_share"] == pytest.approx(0.5)
    assert str(repeats.loc["a", "repeat_date_a"]) == "2018-07-01"
    assert repeats.loc["b", "prior_share"] == pytest.approx(1.0)
    assert repeats.loc["b", "repeat_share"] == 0.0
    # Patch B belongs to the last interval: nothing later was mapped.
    assert repeats.loc["a", "later_mapped"] and not repeats.loc["b", "later_mapped"]


def test_tables_have_the_listed_columns(store, tmp_path: Path) -> None:
    raw_years, raw_patches, _ = _records(store)
    layer = _patches().to_crs(5070)
    repeats = tables.repeat_table(layer)
    years = tables.patch_years_table(
        raw_years,
        raw_patches,
        layer,
        repeats,
        layer="blk__m",
        unit=UNIT,
        run_id="blk__m__k",
    )
    assert list(years.columns) == schema.column_names("patch_years")
    a = years[years["patch_id"] == "a"].set_index("year")
    assert list(a["date_role"]) == ["earlier", "pre", "post", "monitor", "monitor"]
    assert a.loc[2016, "years_since_dist"] == 0
    assert a.loc[2016, "cover_recovery"] == pytest.approx(0.5, abs=0.02)
    assert a.loc[2016, "rel_height"] == pytest.approx(0.51, abs=0.02)
    assert not a.loc[2016, "repeat_dist_flag"] and a.loc[2020, "repeat_dist_flag"]
    assert pd.isna(a.loc[2018, "height_growth_rate"])
    assert a["stage"].isna().all()

    patches = tables.patches_table(
        years,
        raw_patches,
        layer,
        repeats,
        layer="blk__m",
        block="blk",
        run_id="blk__m__k",
    )
    assert list(patches.columns) == schema.column_names("patches")
    row = patches.set_index("patch_id").loc["a"]
    assert row["date_source"] == "naip_interval"
    assert str(row["date_best"]) == "2015-07-01"
    assert row["d_crown_fraction"] == pytest.approx(-0.5, abs=0.02)
    assert row["cover_regained"] == pytest.approx(0.5, abs=0.02)
    assert row["years_since_dist_last"] == 4
    assert row["shape_index"] == pytest.approx(4 / (2 * np.sqrt(np.pi)), abs=0.02)
    assert row["outline_parts"] == 1
    assert (str(row["pre_date"]), str(row["post_date"])) == ("2014-07-01", "2016-07-01")
    assert row["repeat_code"] == 1
    assert patches.set_index("patch_id").loc["b", "repeat_code"] == 9

    status = tables.write_unit(tmp_path / "run", UNIT, years, patches, seconds=1.0)
    assert json.loads(status.read_text())["patch_years"] == len(years)
    back = pd.read_parquet(tmp_path / "run" / "parts" / f"{UNIT}.parquet")
    assert str(back["year"].dtype) in ("int32", "Int32")


def test_runs_row_and_key() -> None:
    settings = MetricSettings().as_dict()
    key = run_key(settings, {"naipcrowns_version": "0.3.0"})
    assert len(key) == 8
    assert key != run_key(
        {**settings, "forest_m": 6.0}, {"naipcrowns_version": "0.3.0"}
    )
    row = tables.runs_row(
        run_id=f"blk__m__{key}",
        layer="blk__m",
        block="blk",
        model="m",
        patch_threshold=90,
        patch_grow=50,
        units=[UNIT],
        n_patches=2,
        n_patch_years=10,
        years=YEARS,
        chm_source="test",
        chm_models=["m.pt"],
        versions={"k": "none"},
        settings=settings,
    )
    assert list(row.columns) == schema.column_names("runs")
    assert row.loc[0, "config_hash"] == key


def test_key_follows_the_code_that_counts_and_not_the_commit() -> None:
    settings = MetricSettings().as_dict()
    versions = {"csdv_sources": "a", "csdv_commit": "1", "naipcrowns_commit": "2"}
    key = run_key(settings, versions)
    assert key == run_key(settings, {**versions, "csdv_commit": "3+dirty"})
    assert key != run_key(settings, {**versions, "csdv_sources": "b"})


def test_every_module_behind_the_records_is_counted() -> None:
    """A module that the run imports is in the key or is named as not counted."""
    import ast
    from importlib import resources

    from csdv_core.recovery import version

    def names_in(text: str) -> set[str]:
        out: set[str] = set()
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Import):
                out |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.level == 0, "a relative import hides a module here"
                out |= {node.module} | {f"{node.module}.{a.name}" for a in node.names}
        return {n for n in out if n.split(".")[0] in ("csdv_core", "naipcrowns")}

    seen: dict[str, str] = {}
    todo = ["csdv_core.recovery.run"]
    while todo:
        name = todo.pop()
        package, _, rest = name.partition(".")
        base = resources.files(package)
        stem = rest.replace(".", "/")
        choices = [f"{stem}.py", f"{stem}/__init__.py"] if stem else ["__init__.py"]
        found = next((c for c in choices if base.joinpath(c).is_file()), None)
        if name in seen or found is None:
            continue
        seen[name] = f"{package}/{found}"
        todo += names_in(base.joinpath(found).read_text())
    counted = {f"csdv_core/{f}" for f in version.CSDV_SOURCES}
    counted |= {f"naipcrowns/{f}" for f in version.NAIPCROWNS_SOURCES}
    unnamed = {
        n for n, f in seen.items() if f not in counted and n not in version.NOT_COUNTED
    }
    assert not unnamed
    assert counted - set(seen.values()) == {
        f"naipcrowns/{f}" for f in version.NAIPCROWNS_SOURCES if f.startswith("data/")
    }


def test_conform_refuses_unknown_columns() -> None:
    with pytest.raises(ValueError, match="not in recovery_columns"):
        schema.conform(
            pd.DataFrame({"patch_id": ["a"], "surprise": [1]}), "patch_years"
        )


def test_every_column_is_defined() -> None:
    frame = schema.columns_frame()
    assert (frame["definition"].str.len() > 10).all()
    assert set(frame["table"]) == set(schema.TABLES)


def test_year_with_heights_on_part_of_the_patch_is_not_used(store) -> None:
    folder, grid, _ = store
    # 2016 loses its heights on the west 40 m of patch A (a flight's edge).
    r0, c0, r1, c1 = box_window(
        grid, box(X0 + 120, Y0 + 120, X0 + 160, Y0 + 180).bounds
    )
    with rasterio.open(year_path(folder, UNIT, 2016), "r+") as dst:
        arr = dst.read(1)
        arr[r0:r1, c0:c1] = NODATA
        dst.write(arr, 1)
    years, patches, _ = _records(store, only=["a"])
    row = years[years["year"] == 2016].iloc[0]
    assert row["chm_flag"] == "partial"
    assert row["valid_share"] == pytest.approx(1 / 3, abs=0.02)
    # The first image after the loss is 2016, but it is partial and 2018 is a
    # failed flight, so the after year is 2020.
    assert patches.iloc[0]["post_year"] == 2020


def _run_folder(store, tmp_path: Path) -> tuple[Path, gpd.GeoDataFrame]:
    """A run folder of the synthetic unit, and its patch layer in EPSG:5070."""
    raw_years, raw_patches, _ = _records(store)
    layer = _patches().to_crs(5070)
    layer["cause"] = "harvest"
    layer["cause_share"] = 1.0
    layer["mean_percent"] = 80.0
    layer["change_class"] = "clear"
    layer["unit"] = UNIT
    repeats = tables.repeat_table(layer)
    run_id = "blk__m__abcd1234"
    years = tables.patch_years_table(
        raw_years, raw_patches, layer, repeats, layer="blk__m", unit=UNIT, run_id=run_id
    )
    patches = tables.patches_table(
        years, raw_patches, layer, repeats, layer="blk__m", block="blk", run_id=run_id
    )
    run_dir = tmp_path / "runs" / run_id
    tables.write_unit(run_dir, UNIT, years, patches)
    tables.runs_row(
        run_id=run_id,
        layer="blk__m",
        block="blk",
        model="m",
        patch_threshold=90,
        patch_grow=50,
        units=[UNIT],
        n_patches=len(patches),
        n_patch_years=len(years),
        years=YEARS,
        chm_source="test",
        chm_models=["m.pt"],
        versions={"k": "none"},
        settings=MetricSettings().as_dict(),
    ).to_parquet(run_dir / "runs.parquet", index=False)
    return run_dir, layer


def test_release_is_written_once_and_reads_with_sql(store, tmp_path: Path) -> None:
    import duckdb

    from csdv_core.recovery.release import build_release, example_queries

    run_dir, _ = _run_folder(store, tmp_path)
    result = build_release([run_dir], tmp_path / "releases", "r_test", note="A test.")
    assert (result.n_patches, result.n_patch_years, result.n_units) == (2, 10, 1)
    names = {p.name for p in result.path.iterdir()}
    assert names == {
        "patches.parquet",
        "patch_years.parquet",
        "runs.parquet",
        "columns.csv",
        "README.md",
        "release.json",
    }
    for _, sql in example_queries(str(result.path)):
        duckdb.sql(sql.rstrip(";")).fetchall()
    assert "A test." in (result.path / "README.md").read_text()
    with pytest.raises(FileExistsError):
        build_release([run_dir], tmp_path / "releases", "r_test")


def test_page_has_outlines_tiles_and_records(store, tmp_path: Path) -> None:
    from csdv_core.recovery.page import build_page, year_colors
    from csdv_core.recovery.release import build_release

    run_dir, layer = _run_folder(store, tmp_path)
    layer_path = tmp_path / "patches.gpkg"
    layer.to_file(layer_path, driver="GPKG")
    release = build_release([run_dir], tmp_path / "releases", "r_test")
    result = build_page(
        layer_path,
        tmp_path / "page",
        release_dir=release.path,
        min_zoom=10,
        tile_max_zoom=12,
    )
    assert (result.n_patches, result.n_records) == (2, 2)
    assert result.n_tiles >= 3
    page = json.loads((result.path / "page.json").read_text())
    assert [y["year"] for y in page["years"]] == [2016, 2020]
    assert page["vector_min_zoom"] == 13
    outlines = gpd.read_file(result.path / "patches.fgb")
    assert outlines.crs.to_epsg() == 4326
    series = json.loads(outlines.set_index("patch_id").loc["a", "series"])
    assert series["year"] == list(YEARS)
    assert series["role"][1:3] == ["pre", "post"]
    html = (result.path / "index.html").read_text()
    for column in ("rel_height", "chm_mean", "agb_mg_ha"):
        assert column in series
        assert f'chart(s, "{column}"' in html
    colors = year_colors([2014, 2016, 2025])
    assert len(set(colors.values())) == 3
    with pytest.raises(FileExistsError):
        build_page(layer_path, tmp_path / "page")


def test_server_answers_byte_ranges(tmp_path: Path) -> None:
    import threading
    import urllib.request

    from csdv_core.recovery.serve import make_server

    (tmp_path / "data.bin").write_bytes(bytes(range(200)))
    server = make_server(tmp_path)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/data.bin"
        request = urllib.request.Request(url, headers={"Range": "bytes=10-19"})
        with urllib.request.urlopen(request, timeout=10) as response:
            assert response.status == 206
            assert response.headers["Content-Range"] == "bytes 10-19/200"
            assert response.read() == bytes(range(10, 20))
        request = urllib.request.Request(url, headers={"Range": "bytes=-5"})
        with urllib.request.urlopen(request, timeout=10) as response:
            assert response.read() == bytes(range(195, 200))
        with urllib.request.urlopen(url, timeout=10) as response:
            assert response.status == 200 and len(response.read()) == 200
    finally:
        server.shutdown()
        server.server_close()


def test_recovery_commands_are_attached() -> None:
    from click.testing import CliRunner

    from csdv_core.cli import main

    result = CliRunner().invoke(main, ["recovery", "--help"])
    assert result.exit_code == 0
    for name in ("release", "page", "serve", "columns"):
        assert name in result.output
    listed = CliRunner().invoke(main, ["recovery", "columns", "--table", "runs"])
    assert "runs.run_id" in listed.output


def _block(store, tmp_path: Path, monkeypatch):
    """A block of two units on the synthetic store, crowns left out."""
    from csdv_core.recovery import crowns as crowns_module
    from csdv_core.recovery.run import BlockSpec

    folder, grid, _ = store
    for year in YEARS:
        pd.DataFrame(
            {
                "col": [c for c, _ in grid.cells],
                "row": [r for _, r in grid.cells],
                "item_id": f"tile_{year}",
                "date": f"{year}-07-01",
                "source_gsd": 0.6,
                "model": "m.pt",
                "n_valid": CELL_PX * CELL_PX,
                "n_sources": 1,
            }
        ).to_csv(year_path(folder, UNIT, year).with_suffix(".cells.csv"), index=False)
    layer = _patches().to_crs(5070)
    # A patch of a neighbouring unit, 30 m east of patch A, in a later interval.
    other = gpd.GeoDataFrame(
        {
            "patch_id": ["n"],
            "date_a": ["2018-07-01"],
            "date_b": ["2020-07-01"],
            "interval": ["2018_2020"],
            "area_ha": [0.09],
        },
        geometry=[box(X0 + 210, Y0 + 120, X0 + 240, Y0 + 150)],
        crs=f"EPSG:{EPSG}",
    ).to_crs(5070)
    layer = pd.concat([layer, other], ignore_index=True)
    layer["unit"] = [UNIT, UNIT, "q3908663"]
    layer["cause"] = "harvest"
    layer["cause_share"] = 1.0
    layer["mean_percent"] = 80.0
    layer["change_class"] = "clear"
    layer["model"] = "m"
    layer["threshold"] = 90
    layer["grow"] = 50
    path = tmp_path / "blocks" / "blk" / "patches.gpkg"
    path.parent.mkdir(parents=True)
    layer.to_file(path, driver="GPKG")
    monkeypatch.setattr(
        crowns_module,
        "segment_year",
        lambda *a, **k: (
            crowns_module._empty(),
            crowns_module._empty(crowns_module.RING_COLUMNS),
        ),
    )
    return BlockSpec(
        layer_path=path,
        block="blk",
        store=folder,
        runs_root=tmp_path / "runs",
        biome="Temperate Broadleaf & Mixed Forests",
    )


def test_unit_reads_the_patches_of_its_neighbours(store, tmp_path, monkeypatch) -> None:
    from csdv_core.recovery.run import layer_units, unit_frames

    spec = _block(store, tmp_path, monkeypatch)
    units = layer_units(spec.layer_path)
    assert units["unit"].tolist() == [UNIT, "q3908663"]
    assert units["patches"].tolist() == [2, 1]
    own, near = unit_frames(spec.layer_path, UNIT)
    assert own["patch_id"].tolist() == ["a", "b"]
    assert near["patch_id"].tolist() == ["a", "b", "n"]
    with pytest.raises(ValueError):
        unit_frames(spec.layer_path, "q0000001")


def test_block_run_computes_a_unit_once_and_collects(
    store, tmp_path, monkeypatch
) -> None:
    from csdv_core.recovery.release import build_release
    from csdv_core.recovery.run import (
        collect_step,
        compute_step,
        pending_units,
        run_id_of,
    )

    spec = _block(store, tmp_path, monkeypatch)
    run_id = run_id_of(spec)
    assert run_id.startswith("blk__m__")
    with pytest.raises(RuntimeError, match="fetch it first"):
        compute_step(spec, UNIT)
    with pytest.raises(RuntimeError, match="changed since"):
        compute_step(spec, UNIT, expect_run_id="blk__m__00000000")
    status = compute_step(spec, UNIT, expect_run_id=run_id, need_fetch_record=False)
    record = json.loads(status.read_text())
    assert (record["patches"], record["patch_years"]) == (2, 10)
    assert record["near_patches"] == 1
    written = status.stat().st_mtime_ns
    assert compute_step(spec, UNIT, need_fetch_record=False) == status
    assert status.stat().st_mtime_ns == written

    state = pending_units(spec, run_id).set_index("unit")
    assert state.loc[UNIT, "done"] and not state.loc["q3908663", "done"]
    got = collect_step(spec, run_id, note="A test.")
    assert got.units_done == [UNIT] and got.units_missing == ["q3908663"]
    runs = pd.read_parquet(got.run_dir / "runs.parquet")
    assert runs["n_patches"].iloc[0] == 2
    assert "1 of 2 units are not in the run" in runs["note"].iloc[0]
    assert (got.run_dir / "cost.csv").exists()
    # A second unit made after a commit that left the numbers alone.
    record["unit"] = "q3908663"
    record["versions"]["csdv_commit"] = "0000000000"
    (status.parent / "q3908663.json").write_text(json.dumps(record))
    collect_step(spec, run_id)
    runs = pd.read_parquet(got.run_dir / "runs.parquet")
    assert "0000000000, " in runs["csdv_commit"].iloc[0]
    (status.parent / "q3908663.json").unlink()
    first = build_release([got.run_dir], tmp_path / "rel", "t", overwrite=True)
    again = build_release([got.run_dir], tmp_path / "rel", "t", overwrite=True)
    assert first.n_patches == again.n_patches == 2


def test_fetch_record_is_written_only_when_every_year_is_read(
    store, tmp_path, monkeypatch
) -> None:
    from csdv_core.download import naip_chm
    from csdv_core.recovery import fetch as fetch_module
    from csdv_core.recovery.run import fetch_step

    spec = _block(store, tmp_path, monkeypatch)
    spec = type(spec)(spec.layer_path, spec.block, tmp_path / "heights", spec.runs_root)
    monkeypatch.setattr(naip_chm, "search_chm_items", lambda box, years=None: [])
    monkeypatch.setattr(
        naip_chm, "items_by_year", lambda items: {2016: ["t"], 2018: ["t"]}
    )
    broken = {2018}
    agents = []

    def fake_year(items, grid, year, store, **kwargs):
        agents.append(kwargs["user_agent"])
        if year in broken:
            raise OSError("no answer")
        return fetch_module.YearFetch(year, Path("x"), 4, 4, 1.0, 1000)

    monkeypatch.setattr(fetch_module, "fetch_year", fake_year)
    record = tmp_path / "heights" / UNIT / "fetch.json"
    with pytest.raises(RuntimeError, match="2018"):
        fetch_step(spec, UNIT, contact="someone@example.org")
    assert not record.exists()
    assert agents[0].endswith("contact someone@example.org")
    broken.clear()
    done = fetch_step(spec, UNIT)
    assert done["years"] == [2016, 2018] and record.exists()
    agents.clear()
    assert fetch_step(spec, UNIT)["years"] == [2016, 2018]
    assert not agents


def _archive(grid, year: int, calls: list):
    """A stand-in for the archive: one tile, heights that follow the position."""
    from csdv_core.download.naip_chm import ChmItem

    def paste(src, epsg, bounds):
        calls.append(bounds)
        west, south, east, north = bounds
        cols = np.arange(round((east - west) / GSD)) + round(west / GSD)
        rows = np.arange(round((north - south) / GSD)) + round(south / GSD)
        return ((cols[None, :] * 7 + rows[::-1][:, None] * 13) % 3000).astype("uint16")

    fields = {f: None for f in ChmItem.__dataclass_fields__}
    fields |= {"item_id": f"tile_{year}", "date": f"{year}-07-01", "href": "x"}
    fields |= {"source_gsd": 0.6, "model": "m.pt", "bbox": None}
    return ChmItem(**fields), paste


def test_shared_cells_are_copied_from_another_layers_store(
    tmp_path, monkeypatch
) -> None:
    from csdv_core.recovery import fetch as fetch_module

    first = _patches()
    second = first.copy()
    # The other model draws patch B two cells further west, so the raster has
    # another origin and some cells are new.
    second.loc[1, "geometry"] = box(
        X0 + 120 - 2 * CELL_M, Y0 + 120, X0 + 150 - 2 * CELL_M, Y0 + 180
    )
    old, new = (unit_grid(UNIT, p, EPSG) for p in (first, second))
    assert old.col0 != new.col0 and set(new.cells) - set(old.cells)
    calls: list = []
    item, paste = _archive(old, 2022, calls)
    monkeypatch.setattr(fetch_module, "paste_window", paste)
    tile = tmp_path / "x"
    with rasterio.open(
        tile, "w", driver="GTiff", dtype="uint16", count=1, width=1, height=1
    ) as dst:
        dst.write(np.zeros((1, 1, 1), "uint16"))
    item = type(item)(**{**item.__dict__, "href": str(tile)})
    a, b, c = (tmp_path / n for n in ("a", "b", "c"))
    fetch_module.fetch_year([item], old, 2022, a)
    fetch_module.fetch_year([item], new, 2022, b)
    calls.clear()
    got = fetch_module.fetch_year([item], new, 2022, c, reuse=a)
    shared = set(old.cells) & set(new.cells)
    assert got.cells_reused == len(shared) > 0
    read = {
        (round(w / CELL_M) + k, round(s / CELL_M))
        for w, s, e, _ in calls
        for k in range(round((e - w) / CELL_M))
    }
    assert set(new.cells) - shared <= read and not read & shared
    with (
        rasterio.open(year_path(b, UNIT, 2022)) as x,
        rasterio.open(year_path(c, UNIT, 2022)) as y,
    ):
        assert np.array_equal(x.read(1), y.read(1))
    pd.testing.assert_frame_equal(
        fetch_module.cell_table(b, UNIT, 2022)[["col", "row", "item_id", "n_valid"]],
        fetch_module.cell_table(c, UNIT, 2022)[["col", "row", "item_id", "n_valid"]],
    )
    # The old store does not serve the new layer.
    assert fetch_module.matches_grid(c, new, 2022)
    assert not fetch_module.matches_grid(a, new, 2022)
    with pytest.raises(ValueError, match="other patches"):
        fetch_module.fetch_year([item], new, 2022, a)


def test_heights_of_another_layer_are_refused(store, tmp_path, monkeypatch) -> None:
    from csdv_core.recovery.run import compute_step, fetch_step

    spec = _block(store, tmp_path, monkeypatch)
    (Path(spec.store) / UNIT / "fetch.json").write_text("{}")
    moved = gpd.read_file(spec.layer_path)
    inside = moved["unit"] == UNIT
    moved.loc[inside, "geometry"] = moved.loc[inside].translate(xoff=-2 * CELL_M)
    moved.to_file(spec.layer_path, driver="GPKG")
    for step in (fetch_step, compute_step):
        with pytest.raises(RuntimeError, match="store of its own"):
            step(spec, UNIT)


def test_default_maps_name_one_layer_per_block() -> None:
    path = Path(__file__).parents[2] / "config" / "grid" / "default_maps.csv"
    maps = pd.read_csv(path, comment="#")
    assert maps["block"].is_unique
    for row in maps.itertuples():
        assert row.layer in (row.block, f"{row.block}__{row.model}")
