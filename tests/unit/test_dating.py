"""csdv_core.dating on made-up series, scenes and patches with known answers."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from csdv_core.config import load_dating
from csdv_core.dating import run as run_module
from csdv_core.dating.model import STATUSES, date_patch, normal_year, scene_noise
from csdv_core.dating.places import PlaceGrid, control_places, place_matrices
from csdv_core.dating.scenes import Day, read_day, reduce_day, scene_table

A, B = 1000.0, 2000.0


def series(*steps: tuple[float, float], gap=None, seed=0, noise=0.02):
    """A patch that differs from the forest by noise, and by the steps."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.choice(np.arange(200, 2500), 230, replace=False)).astype(float)
    if gap:
        t = t[(t < gap[0]) | (t > gap[1])]
    y = rng.normal(0, noise, len(t))
    for at, size in steps:
        y = y + np.where(t >= at, size, 0)
    return t, y


def dated(t, y, noise=0.02):
    sd = np.full(len(t), noise)
    return date_patch(t, {"ndvi": 0.7 * y, "nbr": y}, {"ndvi": sd, "nbr": sd}, A, B)


# --- the model ---------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_one_loss_is_dated(seed):
    got = dated(*series((1500, -0.2), seed=seed))
    assert got.status == "dated"
    assert got.lo <= 1500 <= got.hi and got.hi - got.lo < 60
    assert got.evidence > 10 and got.drop["nbr"] < -0.1
    assert A <= got.lo <= got.best <= got.hi <= B


@pytest.mark.parametrize("seed", range(5))
def test_no_loss_and_greening_get_no_date(seed):
    assert dated(*series(seed=seed)).status == "no clear loss"
    assert dated(*series((1500, 0.2), seed=seed)).status == "no clear loss"


@pytest.mark.parametrize("seed", range(5))
def test_faint_dip_does_not_take_the_date(seed):
    """Reads of 2026-12-17: the window marked a faint dip, not the cut."""
    got = dated(*series((1250, -0.05), (1600, -0.25), seed=seed))
    assert got.status == "dated" and got.lo <= 1600 <= got.hi


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_loss_in_stages_keeps_both_windows_and_no_date(seed):
    t, y = series((1250, -0.10), (1600, -0.25), seed=seed, noise=0.01)
    got = dated(t, y, 0.01)
    assert got.status == "two dates"
    assert got.sign_lo <= 1250 <= got.sign_hi < got.lo <= 1600 <= got.hi


def test_gap_in_the_scenes_gives_a_wide_window():
    got = dated(*series((1500, -0.2), gap=(1420, 1580)))
    assert got.lo <= 1425 and got.hi >= 1575


def test_window_stays_inside_the_flights():
    got = dated(*series((A + 1, -0.2)))
    assert got.lo >= A and got.hi <= B


def test_flood_comes_back_and_slide_is_gradual():
    t, y = series()
    flood = y + np.where((t >= 1500) & (t < 1650), -0.15, 0)
    slide = y - 0.2 * np.clip((t - 1000) / 1400, 0, 1)
    assert dated(t, flood).status == "came back"
    assert dated(t, slide).status == "gradual"


def test_few_scenes_give_no_answer():
    t, y = series((1500, -0.2))
    got = dated(t[:: len(t) // 6], y[:: len(t) // 6])
    assert got.status == "too few scenes" and np.isnan(got.lo)
    assert got.status in STATUSES


def test_cloudy_dates_are_left_out():
    t, y = series((1500, -0.2))
    y = np.where(np.arange(len(y)) % 3 == 0, np.nan, y)
    assert dated(t, y).status == "dated"


def test_normal_year_knows_what_it_has_not_seen():
    t = np.arange(0, 1000, 10.0)
    y = np.where((t % 365.25) < 180, 0.1, np.nan)
    value, unsure = normal_year(t, y, np.full(len(t), 0.02), 700)
    summer = (t % 365.25 > 60) & (t % 365.25 < 120)
    winter = (t % 365.25 > 240) & (t % 365.25 < 300)
    assert np.allclose(value[summer], 0.1, atol=0.01)
    assert unsure[winter].min() > 5 * unsure[summer].max()


def test_scene_noise_finds_the_hazy_date():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.01, (100, 20)) + rng.normal(0, 0.1, (100, 1))
    x[:, 7] += rng.normal(0, 0.1, 100)
    x[:95, 3] = np.nan
    sd = scene_noise(x)
    assert sd[7] > 5 * np.median(sd) and np.isfinite(sd).all()


# --- places and scenes -------------------------------------------------------


@pytest.fixture
def unit():
    """A 4 km unit of forest with a farm in the east, and three patches."""
    import geopandas as gpd
    from shapely.geometry import box

    grid = PlaceGrid(32616, 500_000, 4_404_000, 400, 400)
    forest = np.ones((200, 200), bool)
    forest[:, 150:] = False
    shapes = [
        box(500_500, 4_402_000, 500_600, 4_402_100),
        box(501_500, 4_401_000, 501_700, 4_401_100),
        box(503_900, 4_401_000, 503_960, 4_401_060),  # in the farm
    ]
    frame = gpd.GeoDataFrame(
        {
            "patch_id": ["p0", "p1", "p2"],
            "unit": "u",
            "interval": ["2018_2020", "2018_2020", "2012_2014"],
            "date_a": ["2018-06-01", "2018-06-01", "2012-06-01"],
            "date_b": ["2020-06-01", "2020-06-01", "2014-06-01"],
            "area_ha": [1.0, 2.0, 0.36],
            "model": "m1",
        },
        geometry=shapes,
        crs=32616,
    )
    for s in shapes:  # stable forest keeps away from patches
        x0, y0, x1, y1 = s.bounds
        c0, c1 = int((x0 - grid.x0) // 20) - 2, int((x1 - grid.x0) // 20) + 2
        r0, r1 = int((grid.y1 - y1) // 20) - 2, int((grid.y1 - y0) // 20) + 2
        forest[r0:r1, c0:c1] = False
    return grid, forest, frame


def test_every_place_has_a_patch_and_a_ring(unit):
    grid, forest, frame = unit
    m = place_matrices(frame.geometry, forest, grid)
    assert np.asarray(m["p10"].sum(1)).ravel().tolist() == [100, 200, 36]
    rings = np.asarray(m["ring"].sum(1)).ravel()
    assert (rings >= 150).all()  # the farm patch borrows the nearest forest
    flat = forest.ravel().astype("float32")
    assert np.allclose(m["ring"] @ flat, rings)


def test_controls_lie_on_stable_forest(unit):
    grid, forest, frame = unit
    got = control_places(frame, forest, grid)
    assert len(got) == load_dating().places.controls
    assert set(got.date_a) <= set(frame.date_a)
    inside = place_matrices(got.geometry, forest, grid)["p20"]
    share = (inside @ forest.ravel().astype("float32")) / np.asarray(
        inside.sum(1)
    ).ravel()
    assert share.min() > 0.9


def test_reduce_day_is_patch_minus_forest_and_respects_cloud(unit):
    grid, forest, frame = unit
    m = place_matrices(frame.geometry, forest, grid)
    patch = np.asarray(m["p10"].sum(0)).ravel().reshape(400, 400) > 0
    ndvi = np.where(patch, 0.5, 0.8).astype("float32")
    nbr = np.where(patch[::2, ::2], 0.2, 0.6).astype("float32")
    clear = np.ones((200, 200), bool)
    got, level = reduce_day(ndvi, nbr, clear, m, forest)
    assert np.allclose(got["ndvi"], -0.3, atol=1e-4)
    assert np.allclose(got["nbr"], -0.4, atol=1e-4)
    assert level == pytest.approx(0.8)
    clear[90:100, 25:30] = False  # the first patch is under cloud
    ndvi[180:200, 50:60] = 0.1
    got, _ = reduce_day(ndvi, nbr, clear, m, forest)
    assert np.isnan(got["ndvi"][0]) and np.allclose(got["ndvi"][1:], -0.3, atol=1e-4)


def test_read_day_masks_landsat_and_joins_scenes(unit, monkeypatch):
    grid = unit[0]
    bands = {"red": 10_000, "nir08": 20_000, "swir22": 9_000}

    class Item:
        def __init__(self, west: bool):
            self.west = west

    def fake(item, asset, grid, scale):
        rows, cols = grid.shape(scale)
        out = np.full((rows, cols), 64 if asset == "qa_pixel" else bands[asset])
        if item.west:
            out[:, cols // 2 :] = 0  # outside this scene
        elif asset == "qa_pixel":
            out[: rows // 2] = 8  # cloud
        return out

    monkeypatch.setattr("csdv_core.dating.scenes._read", fake)
    day = Day("landsat", date(2012, 6, 1), (Item(True), Item(False)))
    ndvi, nbr, clear = read_day(day, grid)
    assert clear[:, :100].all() and not clear[:100, 100:].any()
    assert clear[100:, 100:].all()
    red, nir, swir = (v * 2.75e-5 - 0.2 for v in (10_000, 20_000, 9_000))
    assert np.allclose(ndvi[_fine(clear)], (nir - red) / (nir + red), atol=1e-4)
    assert np.allclose(nbr[clear], (nir - swir) / (nir + swir), atol=1e-4)


def test_a_broken_file_costs_a_day_and_a_dead_service_stops(unit, monkeypatch):
    grid, forest, frame = unit
    m = place_matrices(frame.geometry, forest, grid)
    days = [Day("landsat", date(2022, 1, k), (None,)) for k in range(1, 21)]
    broken = {days[3].date}

    def read(day, grid, min_clear):
        if day.date in broken:
            raise OSError("not recognized as being in a supported file format")
        return (
            np.full((400, 400), 0.8, "float32"),
            np.full((200, 200), 0.6, "float32"),
            np.ones((200, 200), bool),
        )

    monkeypatch.setattr("csdv_core.dating.scenes.read_day", read)
    values, notes = scene_table(days, grid, m, forest)
    assert notes.unreadable.sum() == 1 and values.date.nunique() == 19
    broken |= {d.date for d in days[:8]}
    with pytest.raises(RuntimeError, match="8 of 20 days"):
        scene_table(days, grid, m, forest)


def _fine(mask):
    return mask.repeat(2, 0).repeat(2, 1)


# --- the steps of a block ----------------------------------------------------


@pytest.fixture
def block(tmp_path, unit, monkeypatch):
    """A block of one unit whose scenes are made up: p0 is lost in July 2019."""
    import rasterio

    grid, forest, frame = unit
    layer = tmp_path / "blocks" / "toy__m1" / "patches.gpkg"
    layer.parent.mkdir(parents=True)
    frame.to_file(layer)
    path = tmp_path / "forest_u.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        dtype="uint8",
        count=1,
        width=200,
        height=200,
        crs="EPSG:32616",
        transform=grid.affine(20),
    ) as dst:
        dst.write(forest.astype("uint8"), 1)

    def days(sensor, lonlat, first, last):
        when = pd.date_range(first, last, freq="12D").date
        return [Day(sensor, d, (d,)) for d in when]

    def table(days, grid, matrices, forest, workers=None):
        rng, rows = np.random.default_rng(days[0].date.toordinal()), []
        n = matrices["p10"].shape[0]
        for day in days:
            v = rng.normal(0, 0.01, (2, n))
            v[:, 0] -= 0.25 * (day.date >= date(2019, 7, 15))
            rows.append(
                pd.DataFrame(
                    {"place": range(n), "date": day.date, "ndvi": v[0], "nbr": v[1]}
                )
            )
        notes = pd.DataFrame(
            {
                "date": [d.date for d in days],
                "sensor": days[0].sensor,
                "scenes": 1,
                "forest_ndvi": 0.8,
                "places": n,
                "unreadable": False,
            }
        )
        return pd.concat(rows, ignore_index=True), notes

    monkeypatch.setattr("csdv_core.dating.scenes.search_days", days)
    monkeypatch.setattr("csdv_core.dating.scenes.scene_table", table)
    return run_module.DatingSpec(
        layer,
        tmp_path / "store",
        tmp_path / "runs",
        str(tmp_path / "forest_{unit}.tif"),
    )


def test_block_from_fetch_to_table(block):
    record = run_module.fetch_step(block, "u")
    assert record["patches"] == 3 and set(record["spans"]) == {"s2", "landsat"}
    assert run_module.fetch_step(block, "u")["days_read"] == 0  # nothing again
    run_id = run_module.run_id_of(block)
    assert run_id.startswith("toy__m1__")
    note = run_module.compute_step(block, "u")
    assert note["status"]["dated"] == 1 and note["controls_dated"] == 0
    got = run_module.collect_step(block, run_id)
    assert got["units_missing"] == [] and got["patches"] == 3
    table = pd.read_parquet(block.layer_path.parent / "dates.parquet")
    assert list(table.columns) == [c.name for c in load_dating().columns]
    table = table.set_index("patch_id")
    assert table.date_source.to_dict() == {
        "p0": "sentinel-2",
        "p1": "naip_interval",
        "p2": "naip_interval",
    }
    p0, p1 = table.loc["p0"], table.loc["p1"]
    assert p0.date_strength == "strong" and pd.isna(p1.date_strength)
    assert p0.date_lo <= date(2019, 7, 15) <= p0.date_hi and p0.window_days <= 24
    assert (p1.date_lo, p1.date_hi) == (p1.date_a, p1.date_b) and pd.isna(p1.date_best)


def test_other_places_or_settings_are_fetched_again(block, monkeypatch):
    run_module.fetch_step(block, "u")
    assert run_module.pending_units(block, "x").fetched.all()
    monkeypatch.setattr(run_module, "fetch_key", lambda: "other")
    assert not run_module.pending_units(block, "x").fetched.any()
    with pytest.raises(FileNotFoundError, match="not fetched"):
        run_module.compute_step(block, "u")
    assert run_module.fetch_step(block, "u")["days_read"] > 0


def test_no_table_while_units_are_missing(block):
    run_module.fetch_step(block, "u")
    run_module.compute_step(block, "u")
    run_id = run_module.run_id_of(block)
    status = block.runs_root / run_id / "status" / "u.json"
    assert json.loads(status.read_text())["run_id"] == run_id
    status.unlink()
    with pytest.raises(FileNotFoundError, match="No unit"):
        run_module.collect_step(block, run_id)
    assert not Path(block.layer_path.parent / "dates.parquet").exists()


def test_release_takes_the_dates():
    from csdv_core.recovery.dates import add_dates

    day = pd.Timestamp
    patches = pd.DataFrame(
        {
            "layer": "toy__m1",
            "patch_id": ["p0", "p1"],
            "date_lo": day("2018-06-01"),
            "date_hi": day("2020-06-01"),
            "date_best": day("2019-06-01"),
            "date_source": "naip_interval",
        }
    )
    years = pd.DataFrame(
        {
            "layer": "toy__m1",
            "patch_id": ["p0", "p0", "p1"],
            "image_date": pd.to_datetime(["2020-07-15", None, "2020-06-01"]),
            "years_since_loss": np.array([1.1, np.nan, 1.0], "float32"),
        }
    )
    dates = pd.DataFrame(
        {
            "layer": "toy__m1",
            "patch_id": ["p0", "p1"],
            "date_status": ["dated", "gradual"],
            "date_lo": [date(2019, 7, 10), date(2018, 6, 1)],
            "date_hi": [date(2019, 7, 20), date(2020, 6, 1)],
            "date_best": [date(2019, 7, 15), None],
            "date_source": ["sentinel-2", "naip_interval"],
        }
    )
    p, y = add_dates(patches, years, dates)
    assert p.date_best.tolist() == [day("2019-07-15"), day("2019-06-01")]
    assert p.date_source.tolist() == ["sentinel-2", "naip_interval"]
    assert p.dtypes.equals(patches.dtypes) and y.dtypes.equals(years.dtypes)
    assert y.years_since_loss[0] == pytest.approx(1.0, abs=0.01)
    assert np.isnan(y.years_since_loss[1]) and y.years_since_loss[2] == 1.0
    with pytest.raises(ValueError, match="another patch layer"):
        add_dates(patches, years, dates.assign(layer="toy__m2"))


def test_settings_load_and_columns_are_unique():
    cfg = load_dating()
    names = [c.name for c in cfg.columns]
    assert len(names) == len(set(names)) and cfg.s2_from == date(2017, 1, 1)
    assert run_module.sensor_of("2015-12-31") == "landsat"
    assert run_module.sensor_of("2017-01-01") == "s2"
