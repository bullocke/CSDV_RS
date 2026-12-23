"""Tests for the site summaries of a patch. Arrays in memory, no network."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from affine import Affine
from shapely.geometry import LineString, box

from csdv_core.recovery import site

#: A grid of 10 m pixels, 20 rows by 30 columns, north up, origin (0, 200).
TRANSFORM = Affine(10.0, 0.0, 0.0, 0.0, -10.0, 200.0)
SHAPE = (20, 30)
#: 40 by 40 m: columns 5 to 8, rows 10 to 13.
PATCH = box(50, 60, 90, 100)
#: 4 by 4 m, inside the pixel of row 1, column 2. It holds no pixel centre.
SMALL = box(21, 181, 25, 185)
OFF_GRID = box(1000, 1000, 1040, 1040)


def test_patch_pixels_are_those_whose_centre_lies_inside() -> None:
    rows, cols = site.patch_pixels(PATCH, TRANSFORM, SHAPE)
    assert sorted(set(rows)) == [10, 11, 12, 13]
    assert sorted(set(cols)) == [5, 6, 7, 8]
    assert rows.size == 16
    rows, cols = site.patch_pixels(SMALL, TRANSFORM, SHAPE)
    assert (list(rows), list(cols)) == ([1], [2])
    rows, _ = site.patch_pixels(OFF_GRID, TRANSFORM, SHAPE)
    assert rows.size == 0


def test_zonal_mean_skips_pixels_without_a_value() -> None:
    array = np.tile(np.arange(30, dtype="float32"), (20, 1))
    array[10, 5] = np.nan
    means = site.zonal_mean([PATCH, SMALL, OFF_GRID], array, TRANSFORM)
    assert means[0] == pytest.approx((4 * (5 + 6 + 7 + 8) - 5) / 15)
    assert means[1] == pytest.approx(2.0)
    assert np.isnan(means[2])


def test_zonal_majority_and_share() -> None:
    codes = np.full(SHAPE, 41, dtype="uint8")
    codes[10:12, :] = 81  # the two northern rows of the patch
    codes[12, 5:8] = 0  # three pixels without a class
    code, share = site.zonal_majority([PATCH, OFF_GRID], codes, TRANSFORM, nodata=0)
    assert code[0] == 81 and share[0] == pytest.approx(8 / 13)
    assert code[1] == -1 and np.isnan(share[1])
    wet = site.zonal_share([PATCH, SMALL], codes == 81, TRANSFORM)
    assert wet[0] == pytest.approx(0.5) and wet[1] == 0.0


def test_nearest_distance_is_zero_where_they_meet() -> None:
    road = LineString([(0, 150), (300, 150)])
    crossing = LineString([(70, 0), (70, 300)])
    away = site.nearest_distance([PATCH, SMALL], [road])
    assert away[0] == pytest.approx(50.0) and away[1] == pytest.approx(31.0)
    assert site.nearest_distance([PATCH], [road, crossing])[0] == 0.0
    assert np.isnan(site.nearest_distance([PATCH], [])[0])


def test_distance_to_mask_counts_from_the_pixels_of_the_patch() -> None:
    developed = np.zeros(SHAPE, dtype=bool)
    developed[12, 20] = True  # 12 columns east of the patch's last column
    assert site.distance_to_mask([PATCH], developed, TRANSFORM)[0] == pytest.approx(
        120.0
    )
    developed[11, 6] = True
    assert site.distance_to_mask([PATCH], developed, TRANSFORM)[0] == 0.0
    assert np.isnan(site.distance_to_mask([PATCH], np.zeros(SHAPE, bool), TRANSFORM)[0])


def test_ring_share_leaves_the_patch_out() -> None:
    forest = np.zeros(SHAPE, dtype=bool)
    forest[10:14, 5:9] = True  # the patch itself is forest, its ring is not
    assert site.ring_share([PATCH], forest, TRANSFORM, ring_m=30.0)[0] == 0.0
    forest[:, :] = True
    forest[:, 9:] = False  # east of the patch is open
    share = site.ring_share([PATCH], forest, TRANSFORM, ring_m=30.0)[0]
    assert 0.5 < share < 0.75
    valid = np.zeros(SHAPE, dtype=bool)
    valid[:, :9] = True
    assert site.ring_share([PATCH], forest, TRANSFORM, ring_m=30.0, valid=valid)[
        0
    ] == pytest.approx(1.0)


def test_soil_summary_weights_map_units_by_area() -> None:
    mukey = np.full(SHAPE, 100, dtype="int32")
    mukey[10, :] = 200  # a quarter of the patch
    mukey[11, 5:7] = 300  # two pixels of a map unit the table lacks
    units = pd.DataFrame(
        {
            "drainage_class": ["Well drained", "Poorly drained"],
            "parent_material": ["residuum", "alluvium"],
            "awc_cm": [20.0, 10.0],
            "hydric_pct": [0.0, 90.0],
        },
        index=[100, 200],
    )
    out = site.soil_summary([PATCH, OFF_GRID], mukey, TRANSFORM, units)
    row = out.iloc[0]
    assert row["soil_drainage_class"] == "Well drained"
    assert row["parent_material"] == "residuum"
    assert row["soil_known_frac"] == pytest.approx(14 / 16)
    assert row["awc_cm"] == pytest.approx((10 * 20 + 4 * 10) / 14)
    assert row["hydric_frac"] == pytest.approx(4 * 0.9 / 14)
    assert pd.isna(out.iloc[1]["soil_drainage_class"])
    assert np.isnan(out.iloc[1]["awc_cm"])
