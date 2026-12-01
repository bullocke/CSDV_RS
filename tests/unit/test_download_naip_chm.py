"""Tests for the reader of the public NAIP-CHM archive. No network calls."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
import requests
from affine import Affine

from csdv_core.disturbance.inputs import parse_acquisition_date
from csdv_core.download import naip_chm
from csdv_core.download.naip_chm import (
    NODATA,
    ChmItem,
    box_grid,
    download_chm_year,
    download_chm_years,
    items_by_year,
    read_chm_window,
    search_chm_items,
    utm_epsg,
)

EPSG = 26916
#: A box of about 300 m in zone 16.
BOX = (-86.5010, 38.9990, -86.4975, 39.0017)


class _Response:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._payload


def _feature(name: str, year: int, date: str) -> dict[str, Any]:
    return {
        "id": name,
        "properties": {
            "naip:year": str(year),
            "datetime": f"{date}T00:00:00Z",
            "proj:code": f"EPSG:{EPSG}",
            "chm:model": "model_20251016.pt",
            "chm:source_gsd": 0.6,
        },
        "assets": {"chm": {"href": f"https://example.org/{name}_chm.tif"}},
    }


def test_search_follows_the_next_link_and_filters_years(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages = {
        naip_chm.STAC_SEARCH_URL: {
            "features": [_feature("b_20180812", 2018, "2018-08-12")],
            "links": [{"rel": "next", "href": "https://example.org/page2"}],
        },
        "https://example.org/page2": {
            "features": [
                _feature("a_20160904", 2016, "2016-09-04"),
                _feature("b_20180812", 2018, "2018-08-12"),
                {"id": "broken", "properties": {}, "assets": {}},
            ],
            "links": [],
        },
    }
    calls: list[tuple[str, Any]] = []

    def fake_get(url: str, params: Any = None, **kwargs: Any) -> _Response:
        calls.append((url, params))
        return _Response(pages[url])

    monkeypatch.setattr(requests, "get", fake_get)
    items = search_chm_items(BOX)
    assert [i.item_id for i in items] == ["a_20160904", "b_20180812"]
    assert items[0] == ChmItem(
        "a_20160904",
        2016,
        "2016-09-04",
        "https://example.org/a_20160904_chm.tif",
        EPSG,
        "model_20251016.pt",
        0.6,
    )
    assert calls[0][1]["collections"] == naip_chm.COLLECTION
    # The link of the next page is asked as it is.
    assert calls[1] == ("https://example.org/page2", None)
    assert [i.year for i in search_chm_items(BOX, years=[2018])] == [2018]
    assert list(items_by_year(items)) == [2016, 2018]


def test_utm_zone_of_a_longitude() -> None:
    assert utm_epsg(-86.5) == 26916
    assert utm_epsg(-96.97) == 26914
    assert utm_epsg(-75.47) == 26918


def test_the_grid_of_a_box_lies_on_the_lattice() -> None:
    bounds = box_grid(BOX, EPSG, pad_m=150.0)
    assert all(abs(v / 3.0 - round(v / 3.0)) < 1e-9 for v in bounds)
    plain = box_grid(BOX, EPSG, pad_m=0.0)
    assert bounds[0] <= plain[0] - 150.0 and bounds[3] >= plain[3] + 150.0


def _tile(path: Path, x0: float, y1: float, value: int, size: int = 400) -> Path:
    """A height raster with its origin off the lattice."""
    data = np.full((size, size), value, dtype="uint16")
    data[:10] = NODATA
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        dtype="uint16",
        count=1,
        width=size,
        height=size,
        crs=f"EPSG:{EPSG}",
        transform=Affine(0.6, 0.0, x0, 0.0, -0.6, y1),
        nodata=NODATA,
    ) as dst:
        dst.write(data, 1)
    return path


def test_windows_are_pasted_first_source_first(tmp_path: Path) -> None:
    bounds = (543000.0, 4317000.0, 543240.0, 4317240.0)
    # West tile, off the lattice by a third of a pixel, covers x < 543119.8.
    west = _tile(tmp_path / "west.tif", 542999.8, 4317240.2, 1500, size=200)
    # A tile over the whole grid.
    whole = _tile(tmp_path / "whole.tif", 542999.7, 4317240.1, 2500, size=402)
    data, filled = read_chm_window([west, whole], EPSG, bounds)
    assert data.shape == (400, 400) and data.dtype == np.uint16
    assert filled[0] > 0 and filled[1] > 0
    # The first source wins where it has data, the second fills the rest.
    assert data[100, 50] == 1500
    assert data[100, 300] == 2500
    assert data[300, 50] == 2500
    # Rows without data in both tiles stay without data.
    assert (data[:9] == NODATA).all()
    assert sum(filled) == int((data != NODATA).sum())


def test_a_year_is_written_where_detection_reads_it(tmp_path: Path) -> None:
    bounds = box_grid(BOX, EPSG)
    tile = _tile(tmp_path / "t.tif", bounds[0] - 30.2, bounds[3] + 30.1, 1800, 1200)
    items = [ChmItem("m_x_20180812", 2018, "2018-08-12", str(tile), EPSG)]
    out_root = tmp_path / "naip_chm"
    path = download_chm_year(
        BOX, site="p_test", year=2018, out_root=out_root, items=items, epsg=EPSG
    )
    assert path.parent == out_root / "p_test" / "2018"
    assert parse_acquisition_date(path).isoformat() == "2018-08-12"
    with rasterio.open(path) as src:
        assert src.dtypes[0] == "uint16" and src.nodata == NODATA
        assert src.crs.to_epsg() == EPSG
        assert tuple(src.bounds) == pytest.approx(bounds)
        assert abs(src.transform.a) == pytest.approx(0.6)
        assert src.scales == (1.0,)
        data = src.read(1)
    assert (data[data != NODATA] == 1800).all()
    note = json.loads(path.with_suffix(".provenance.json").read_text())
    assert note["date"] == "2018-08-12" and note["items"][0]["pixels"] > 0
    # A second call keeps the file.
    again = download_chm_year(
        BOX, site="p_test", year=2018, out_root=out_root, items=[], epsg=EPSG
    )
    assert again == path


def test_a_year_without_heights_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bounds = box_grid(BOX, EPSG)
    tile = _tile(tmp_path / "t.tif", bounds[0] - 30.2, bounds[3] + 30.1, 900, 1200)
    far = _tile(tmp_path / "far.tif", bounds[0] + 50000.0, bounds[3], 900, 100)
    found = [
        ChmItem("m_a_20160904", 2016, "2016-09-04", str(tile), EPSG),
        ChmItem("m_b_20180812", 2018, "2018-08-12", str(far), EPSG),
    ]
    monkeypatch.setattr(naip_chm, "search_chm_items", lambda *a, **k: found)
    paths, failed = download_chm_years(
        BOX, site="p_test", out_root=tmp_path / "naip_chm", years=[2016, 2018, 2020]
    )
    assert list(paths) == [2016]
    assert sorted(failed) == [2018, 2020]
