"""Tests for a unit made on one machine. No network, no detection run."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from csdv_core.grid.local import make_local_unit
from csdv_core.grid.units import GridPaths, load_unit


@pytest.fixture()
def paths(tmp_path: Path) -> GridPaths:
    return GridPaths(
        grid_dir=tmp_path / "grid",
        export_dir=tmp_path / "exports",
        data_root=tmp_path / "data",
        results_root=tmp_path / "results",
    )


@pytest.fixture()
def calls(monkeypatch: pytest.MonkeyPatch, paths: GridPaths) -> dict[str, list[Any]]:
    """Stand-ins for the catalogues, the archive, detection and export."""
    from csdv_core.disturbance import pipeline
    from csdv_core.download import naip_auto, naip_chm
    from csdv_core.grid import export

    seen: dict[str, list[Any]] = {"chm": [], "detect": [], "export": []}
    monkeypatch.setattr(
        naip_auto,
        "discover_years",
        lambda bbox: ({2016: 1.0, 2018: 1.0, 2020: 0.4}, {2025: 1.0}),
    )

    def fake_chm(bbox, *, site, out_root, years, epsg, pad_m):
        seen["chm"].append({"site": site, "years": list(years), "epsg": epsg})
        ok = {y: Path(out_root) / site / str(y) / "x.tif" for y in years if y != 2025}
        return ok, {y: "nothing in the archive" for y in years if y == 2025}

    def fake_detect(params, site, output_dir, **kwargs):
        seen["detect"].append({"site": site, "years": list(params.inputs.years)})
        Path(output_dir).mkdir(parents=True)
        (Path(output_dir) / "summary.json").write_text("{}")

    def fake_export(paths_, unit_id, run_tag, *, quicklooks):
        seen["export"].append({"unit": unit_id, "quicklooks": quicklooks})
        return SimpleNamespace(export_dir=paths_.export_run_dir(unit_id, run_tag))

    monkeypatch.setattr(naip_chm, "download_chm_years", fake_chm)
    monkeypatch.setattr(pipeline, "run_detection", fake_detect)
    monkeypatch.setattr(export, "export_run", fake_export)
    return seen


def test_a_unit_keeps_the_years_both_sources_have(
    paths: GridPaths, calls: dict[str, list[Any]]
) -> None:
    made = make_local_unit(
        paths, label="t_ok", lon=-96.97, lat=34.57, buffer_km=1.8, start_year=2010
    )
    assert made.unit.unit_id == "p_t_ok" and made.epsg == 26914 and made.detected
    # 2020 covers too little of the box, 2025 has no height model.
    assert made.unit.year_list == [2016, 2018]
    assert set(made.skipped) == {2020, 2025}
    assert "no height model" in made.skipped[2025]
    assert calls["chm"] == [
        {"site": "p_t_ok", "years": [2016, 2018, 2025], "epsg": 26914}
    ]
    assert calls["detect"] == [{"site": "p_t_ok", "years": [2016, 2018]}]
    assert calls["export"] == [{"unit": "p_t_ok", "quicklooks": False}]
    record = json.loads(paths.unit_json("p_t_ok").read_text())
    # The label steps read the imagery from the catalogue named here.
    assert record["years"] == {
        "2016": {"source": "pc", "coverage": 1.0},
        "2018": {"source": "pc", "coverage": 1.0},
    }
    assert record["buffer_km"] == 1.8


def test_a_finished_unit_is_only_exported_again(
    paths: GridPaths, calls: dict[str, list[Any]]
) -> None:
    make_local_unit(paths, label="t_ok", lon=-96.97, lat=34.57, buffer_km=1.8)
    again = make_local_unit(paths, label="t_ok", lon=-96.97, lat=34.57, buffer_km=1.8)
    assert not again.detected and again.unit.year_list == [2016, 2018]
    assert len(calls["detect"]) == 1 and len(calls["export"]) == 2
    assert load_unit(paths, "p_t_ok").year_list == [2016, 2018]


def test_too_few_years_is_an_error(
    paths: GridPaths, calls: dict[str, list[Any]]
) -> None:
    with pytest.raises(ValueError, match="fewer than 2"):
        make_local_unit(
            paths,
            label="t_ok",
            lon=-96.97,
            lat=34.57,
            buffer_km=1.8,
            years=[2018, 2025],
        )
    assert calls["detect"] == []
