"""The page of a block of quads: layers rendered from a model map."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from csdv_core.grid import blockmap
from csdv_core.grid.blockmap import (
    PROB_FLOOR,
    BlockmapConfig,
    _interval_key,
    _render_model,
    _tiles,
    tile_resolution,
)


def test_tile_resolution_halves_per_zoom() -> None:
    assert tile_resolution(13) == 2 * tile_resolution(14)
    assert 4.7 < tile_resolution(14) < 4.8


def test_interval_key() -> None:
    assert _interval_key("2012-06-07_2014-07-05") == "2012_2014"


def test_render_model_colours_by_threshold(tmp_path: Path) -> None:
    unit = "q0000001"
    folder = tmp_path / "exports/run_layers" / unit / "default/model"
    folder.mkdir(parents=True)
    profile = {
        "driver": "GTiff", "height": 2, "width": 3, "count": 1, "dtype": "uint8",
        "crs": "EPSG:26916", "transform": from_origin(500000, 4300000, 9.6, 9.6),
        "nodata": 255,
    }  # fmt: skip
    prob = np.array([[[0, PROB_FLOOR, 95], [255, 60, 100]]], dtype=np.uint8)
    agent = np.array([[[1, 1, 3], [1, 2, 1]]], dtype=np.uint8)
    for name, data in (("prob_forest", prob), ("agent", agent)):
        with rasterio.open(folder / f"{name}_{unit}.tif", "w", **profile) as dst:
            dst.write(data)
            dst.set_band_description(1, "2018-08-12_2020-06-12")
    cfg = BlockmapConfig((), tmp_path / "site", tmp_path / "exports", threshold=90)
    out = tmp_path / "tmp"
    out.mkdir()
    rendered, dates = _render_model(cfg, unit, out)
    assert dates == {"2018": "2018-08-12", "2020": "2020-06-12"}
    with rasterio.open(rendered["2018_2020"]["prob"]) as src:
        alpha = src.read(4)
    # Below the floor and without a value: transparent. Rising with probability.
    assert alpha[0, 0] == 0 and alpha[1, 0] == 0
    assert 0 < alpha[0, 1] < alpha[1, 1] < alpha[0, 2] < alpha[1, 2]
    with rasterio.open(rendered["2018_2020"]["cause"]) as src:
        cause = src.read()
    assert (cause[3] > 0).tolist() == [[False, False, True], [False, False, True]]
    assert cause[:3, 0, 2].tolist() == [227, 73, 72]  # fire
    assert cause[:3, 1, 2].tolist() == [237, 161, 0]  # harvest


def test_a_layer_that_was_not_finished_is_cut_again(
    tmp_path: Path, monkeypatch
) -> None:
    """Tiles land under the layer's name only when the cut has ended."""
    out = tmp_path / "t" / "naip_2016"
    calls: list[str] = []

    def stopped(command: list[str]) -> None:
        folder = Path(command[-1])
        calls.append(folder.name)
        (folder / "8").mkdir(parents=True)
        (folder / "8" / "stale.webp").write_bytes(b"x")
        raise RuntimeError("the job ran out of time")

    def finished(command: list[str]) -> None:
        folder = Path(command[-1])
        calls.append(folder.name)
        assert not folder.exists()  # the half-cut folder was removed first
        (folder / "8").mkdir(parents=True)
        (folder / "8" / "0.webp").write_bytes(b"x")

    monkeypatch.setattr(blockmap, "_tool", lambda name: name)
    kwargs = dict(resampling="average", driver="WEBP", quality=80, workers=1)
    monkeypatch.setattr(blockmap, "_run", stopped)
    with pytest.raises(RuntimeError):
        _tiles(tmp_path / "m.tif", out, (8, 14), **kwargs)
    assert not out.exists() and (tmp_path / "t" / "naip_2016.part").is_dir()
    monkeypatch.setattr(blockmap, "_run", finished)
    _tiles(tmp_path / "m.tif", out, (8, 14), **kwargs)
    assert calls == ["naip_2016.part", "naip_2016.part"]
    assert [p.name for p in out.rglob("*.webp")] == ["0.webp"]
    assert not (tmp_path / "t" / "naip_2016.part").exists()


def test_render_model_draws_only_the_cells_of_the_units_box(tmp_path: Path) -> None:
    from pyproj import Transformer

    unit = "q0000002"
    folder = tmp_path / "exports/run_layers" / unit / "default/model"
    folder.mkdir(parents=True)
    transform = from_origin(500000, 4300000, 9.6, 9.6)
    profile = {
        "driver": "GTiff", "height": 4, "width": 6, "count": 1, "dtype": "uint8",
        "crs": "EPSG:26916", "transform": transform, "nodata": 255,
    }  # fmt: skip
    with rasterio.open(folder / f"prob_forest_{unit}.tif", "w", **profile) as dst:
        dst.write(np.full((1, 4, 6), 95, dtype=np.uint8))
        dst.set_band_description(1, "2018-08-12_2020-06-12")
    # A box that holds the centres of the three western columns only.
    to_degrees = Transformer.from_crs(26916, 4326, always_xy=True)
    west, south = to_degrees.transform(500000 - 50, 4300000 - 100)
    east, north = to_degrees.transform(500000 + 3 * 9.6, 4300000 + 50)
    cfg = BlockmapConfig((), tmp_path / "site", tmp_path / "exports", threshold=90)
    out = tmp_path / "tmp"
    out.mkdir()
    rendered, _ = _render_model(cfg, unit, out, (west, south, east, north))
    with rasterio.open(rendered["2018_2020"]["prob"]) as src:
        alpha = src.read(4)
    assert (alpha[:, :3] > 0).all() and (alpha[:, 3:] == 0).all()


def test_render_model_draws_a_patch_in_the_colour_of_its_cause(tmp_path: Path) -> None:
    import geopandas as gpd
    from shapely.geometry import box

    unit = "q0000003"
    folder = tmp_path / "exports/run_layers" / unit / "default/model"
    folder.mkdir(parents=True)
    transform = from_origin(500000, 4300000, 9.6, 9.6)
    profile = {
        "driver": "GTiff", "height": 4, "width": 6, "count": 1, "dtype": "uint8",
        "crs": "EPSG:26916", "transform": transform, "nodata": 255,
    }  # fmt: skip
    # Cells of mixed cause: harvest and wind side by side.
    agent = np.array([[[1, 2, 1, 2, 1, 2]] * 4], dtype=np.uint8)
    for name, data in (
        ("prob_forest", np.full((1, 4, 6), 95, dtype=np.uint8)),
        ("agent", agent),
    ):
        with rasterio.open(folder / f"{name}_{unit}.tif", "w", **profile) as dst:
            dst.write(data)
            dst.set_band_description(1, "2022-06-21_2025-08-31")
    # One patch named wind over the four western columns, in the block's CRS,
    # and one of another interval that must not be drawn.
    west = box(500000, 4300000 - 4 * 9.6, 500000 + 4 * 9.6, 4300000)
    layer = gpd.GeoDataFrame(
        {"interval": ["2022_2025", "2020_2022"], "cause": ["wind", "harvest"]},
        geometry=[west, box(500000, 4300000 - 40, 500000 + 60, 4300000)],
        crs=26916,
    ).to_crs(5070)
    path = tmp_path / "patches.gpkg"
    layer.to_file(path, driver="GPKG")
    cfg = BlockmapConfig((), tmp_path / "site", tmp_path / "exports", patches=path)
    out = tmp_path / "tmp"
    out.mkdir()
    patches = blockmap.read_patches(path)
    assert patches[1] == "cause"
    rendered, _ = _render_model(cfg, unit, out, None, patches)
    with rasterio.open(rendered["2022_2025"]["patch"]) as src:
        drawn = src.read()
    assert (drawn[3][:, :4] > 0).all() and (drawn[3][:, 4:] == 0).all()
    assert drawn[:3, 0, 0].tolist() == [42, 120, 214]  # wind, whatever the cell says
    assert drawn[:3, 2, 3].tolist() == [42, 120, 214]


def _write_map(folder: Path, unit: str, prob: np.ndarray, run: str) -> None:
    """A map of one interval with harvest in every cell, of a training run."""
    folder.mkdir(parents=True)
    profile = {
        "driver": "GTiff", "height": prob.shape[0], "width": prob.shape[1],
        "count": 1, "dtype": "uint8", "crs": "EPSG:26916",
        "transform": from_origin(500000, 4300000, 9.6, 9.6), "nodata": 255,
    }  # fmt: skip
    for name, data in (("prob_forest", prob), ("agent", np.ones_like(prob))):
        with rasterio.open(folder / f"{name}_{unit}.tif", "w", **profile) as dst:
            dst.write(data[None])
            dst.set_band_description(1, "2018-08-12_2020-06-12")
    (folder / "checkpoint.txt").write_text(run, encoding="utf-8")


def test_model_dir_of_a_run_is_its_own_folder_or_the_default_map(
    tmp_path: Path,
) -> None:
    cfg = BlockmapConfig((), tmp_path / "site", tmp_path / "exports")
    base = tmp_path / "exports/run_layers/q1/default"
    (base / "model").mkdir(parents=True)
    (base / "model/checkpoint.txt").write_text("run_a\n", encoding="utf-8")
    (base / "models/run_b").mkdir(parents=True)
    assert blockmap._model_dir(cfg, "q1") == base / "model"
    assert blockmap._model_dir(cfg, "q1", "run_b") == base / "models/run_b"
    # The default map is of run_a, so that run needs no folder of its own.
    assert blockmap._model_dir(cfg, "q1", "run_a") == base / "model"
    assert not blockmap._model_dir(cfg, "q1", "run_c").exists()


def test_agree_codes_name_the_models_that_flag_a_cell() -> None:
    a = np.array([True, True, True, False, False])
    b = np.array([True, True, False, True, False])
    c = np.array([True, False, False, False, False])
    assert blockmap.agree_codes([a, b, c]).tolist() == [255, 254, 1, 2, 0]
    # Two models: a cell is flagged by both or by one, never by "some".
    assert blockmap.agree_codes([a, b]).tolist() == [255, 255, 1, 2, 0]


def test_a_page_of_several_models_has_a_folder_per_model_and_their_agreement(
    tmp_path: Path, monkeypatch
) -> None:
    import json

    batch = tmp_path / "block.csv"
    batch.write_text("label,lon,lat,buffer_km,cell,notes\nsite,-86,39,1,,\n")
    unit = blockmap.read_batch(batch)[0].unit_id
    base = tmp_path / "exports/run_layers" / unit / "default"
    _write_map(base / "model", unit, np.array([[95, 95, 10]], dtype=np.uint8), "run_a")
    _write_map(
        base / "models/run_b", unit, np.array([[95, 10, 10]], dtype=np.uint8), "run_b"
    )
    drawn: dict[str, np.ndarray] = {}

    def mosaic(sources, out, zoom, **kwargs) -> None:
        with rasterio.open(sources[0]) as src:
            drawn[out.stem] = src.read()
        out.write_bytes(b"x")

    def cut(mosaic, out, zooms, **kwargs) -> None:
        out.mkdir(parents=True)

    monkeypatch.setattr(blockmap, "_mosaic", mosaic)
    monkeypatch.setattr(blockmap, "_tiles", cut)
    cfg = BlockmapConfig(
        (batch,), tmp_path / "site", tmp_path / "exports",
        models=("run_a", "run_b"), layers=("cause",), naip=False,
    )  # fmt: skip
    result = blockmap.build_blockmap(cfg)
    assert result.years == [] and result.intervals == ["2018_2020"]
    made = sorted(
        str(p.relative_to(tmp_path / "site/t"))
        for p in (tmp_path / "site/t").glob("**/*_2018_2020")
    )
    assert made == ["agree_2018_2020", "run_a/cause_2018_2020", "run_b/cause_2018_2020"]
    # Both flag the first cell, run_a alone the second, neither the third.
    agree = drawn["agree_2018_2020"]
    assert agree[:3, 0, 0].tolist() == list(blockmap.AGREE_ALL)
    assert agree[:3, 0, 1].tolist() == list(blockmap.AGREE_ONE[0])
    assert agree[3, 0].tolist() == [235, 235, 0]
    assert (drawn["run_b_cause_2018_2020"][3, 0] > 0).tolist() == [True, False, False]
    page = json.loads((tmp_path / "site/page.js").read_text().split("=", 1)[1][:-1])
    assert page["variants"] == ["run_a", "run_b"]
    assert page["kinds"] == ["agree", "cause"] and page["years"] == []
    assert [o["model"] for o in page["agree"]["one"]] == ["run_a", "run_b"]
    assert page["agree"]["some"] is None


def test_a_page_of_the_default_map_still_needs_an_image(tmp_path: Path) -> None:
    batch = tmp_path / "block.csv"
    batch.write_text("label,lon,lat,buffer_km,cell,notes\nsite,-86,39,1,,\n")
    cfg = BlockmapConfig((batch,), tmp_path / "site", tmp_path / "exports")
    with pytest.raises(ValueError, match="NAIP mosaic or quicklook"):
        blockmap.build_blockmap(cfg)
