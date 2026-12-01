"""Tests for the pair model's map of a box made without mosaics. No network."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio

from csdv_core.grid.export import write_cog
from csdv_core.label.inputs import fill_forest_dips, load_unit_inputs
from csdv_core.pairmodel import local
from csdv_core.pairmodel.predict import NODATA, cells_at_centres

UNIT = "q4407159"


def test_the_grid_of_a_point_lies_on_the_lattice() -> None:
    grid = local.point_grid(-96.96927, 34.57378, 1.8)
    assert grid.epsg == 26914 and grid.cell_px == 16
    left, bottom, right, top = grid.bounds
    for edge in (left, bottom, right, top):
        assert abs(edge / 9.6 - round(edge / 9.6)) < 1e-6
    assert 3600.0 <= right - left <= 3600.0 + 2 * 9.6
    assert grid.rows == grid.cols == round((right - left) / 9.6)


def test_a_known_source_skips_the_search() -> None:
    src = local.find_year(2025, (-87.0, 39.0, -86.9, 39.1), "rest")
    assert (src.year, src.source, src.items) == (2025, "rest", [])


def test_a_unit_map_is_masked_with_the_forest_layer(
    label_export: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = label_export / "runs" / "default" / UNIT
    unit = load_unit_inputs(run_dir)
    calls = []

    def fake_map_box(name, grid, years, out_dir, *, checkpoint, sources, **options):
        calls.append({"years": list(years), "sources": sources, "grid": grid})
        data = np.full((len(years) - 1, grid.rows, grid.cols), 80, dtype="uint8")
        data[:, :2] = NODATA
        write_cog(
            Path(out_dir) / f"prob_{name}.tif",
            data,
            crs=f"EPSG:{grid.epsg}",
            transform=grid.transform,
            nodata=NODATA,
            descriptions=["2015-08-01_2018-08-02", "2018-08-02_2021-08-03"],
        )
        (Path(out_dir) / "run.json").write_text('{"years": [2015, 2018, 2021]}')
        return {"unit": name, "years": list(years)}

    monkeypatch.setattr(local, "map_box", fake_map_box)
    monkeypatch.setattr(local, "_cell_px", lambda checkpoint: 16)
    out = tmp_path / "model"
    out.mkdir()
    summary = local.map_unit(tmp_path / "best.pt", run_dir, out)
    assert calls[0]["years"] == unit.years
    # The catalogue of each year comes from the unit record.
    assert calls[0]["sources"] == dict.fromkeys(unit.years, "pc")
    grid = calls[0]["grid"]
    assert summary["forest_map"] == str(out / f"prob_forest_{UNIT}.tif")
    with rasterio.open(out / f"prob_forest_{UNIT}.tif") as src:
        masked = src.read()
        assert src.crs.to_epsg() == unit.epsg and src.count == len(unit.years) - 1
    forest, inside = cells_at_centres(
        fill_forest_dips(unit.layer("forest")), unit.grid.cell_transform, grid
    )
    for k in range(masked.shape[0]):
        mapped = masked[k] != NODATA
        assert (masked[k][mapped & inside & ~forest[k]] == 0).all()
        assert (masked[k][mapped & inside & forest[k]] == 80).all()
        assert (masked[k][:2] == NODATA).all()
    assert (masked == 0).any() and (masked == 80).any()

    # A second call keeps the map and only writes the masked copy again.
    local.map_unit(tmp_path / "best.pt", run_dir, out)
    assert len(calls) == 1
