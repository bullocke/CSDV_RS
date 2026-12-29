"""Synthetic TIFFs for mask alignment and exact pixel counting."""

from __future__ import annotations

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from csdv_core.training_database.masks import components


def test_components(tmp_path):
    files = {}
    days = ["2018-04-04", "2020-04-04"]
    label = "_".join(days)
    for kind, values in {
        "change": [[0, 0, 1, 255]],
        "reason": [[42, 43, 12, 34]],
        "agent": [[255, 255, 2, 255]],
        "aux": [[0] * 4, [0, 1, 1, 0], [0, 1, 0, 0]],
    }.items():
        path = tmp_path / f"{kind}.tif"
        files[f"{kind}/id"] = path
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=2,
            height=2,
            count=len(values),
            dtype="uint8",
            crs="EPSG:5070",
            transform=from_origin(100, 100, 1, 1),
        ) as ds:
            ds.write(np.array(values, dtype=np.uint8).reshape((-1, 2, 2)))
            ds.descriptions = (
                ("prob_" + label, "forest_" + days[0], "forest_" + days[1])
                if kind == "aux"
                else (label,)
            )
    rows = list(components(files, "id", days, [(7, (2, 1, 0, 1))]))
    assert len(rows) == 4
    assert (7, 1, 12, 2, 1, 0, 1) in rows
    assert (7, 0, 43, 255, 1, 1, 1) in rows
    with pytest.raises(ValueError, match="totals"):
        list(components(files, "id", days, [(7, (3, 1, 0, 0))]))
    with pytest.raises(ValueError, match="dates"):
        list(components(files, "id", days[::-1], [(7, (2, 1, 0, 1))]))
