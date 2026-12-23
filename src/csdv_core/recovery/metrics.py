"""csdv_core.recovery.metrics: the record of a patch in every image year.

For each patch of a unit and each year that has a height raster
(:mod:`.fetch`), the heights inside the patch are summarised with the stand
functions that exist (:mod:`csdv_core.zonal.pixel`, ``components``,
``spatial``, ``crowns``), the crowns of :mod:`.crowns` are counted and their
raw biomass is summed, and the height model of that year is checked against
forest near the patch that did not change.

Three things are worked out here and nowhere else:

* **Reference forest.** Ground 10 to 60 m from the patch that no patch of the
  layer covers and that is 5 m or taller in at least half of the image years.
  Its cover and height per year show a flight on which the height model
  failed, since closed forest then reads as low or open.
* **Before and after year.** The latest image year up to the year of the
  patch's first date, and the earliest from the year of its second date,
  that are not flagged low.
* **Components.** The patch split into residual canopy and new gaps by the
  heights of those two years (:func:`csdv_core.zonal.components.classify_components`).
  Residual canopy is canopy in both years that kept at least half of its
  height, with the after year put on the scale of the before year by the
  reference forest of the two.

Heights are read year by year, so memory is one window of the patch at a
time for large patches. Small windows are kept in memory and read once.

Inputs: open year rasters, the unit's grid, its patches, crown tables and
cell tables by year. Outputs: two DataFrames, one row per patch and year and
one row per patch, with raw measures only. Ratios against the before year
and the tables' other columns are added by :mod:`.tables`.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from csdv_core.recovery.fetch import read_heights
from csdv_core.recovery.grid import GSD, UnitGrid, box_window

logger = logging.getLogger(__name__)

__all__ = [
    "MetricSettings",
    "unit_records",
]


@dataclass(frozen=True)
class MetricSettings:
    """Settings of the patch metrics. They go into the ``runs`` table.

    Attributes:
        forest_m: Height from which a pixel counts as forest for the reference.
        ring_inner_m: Distance from the patch at which the reference ring
            starts. Keeps the patch's blurred edge out of the reference.
        ring_outer_m: Distance at which the ring ends. Not above the halo of
            the fetched cells (:data:`csdv_core.recovery.grid.HALO_M`).
        other_buffer_m: Ground around every patch of the layer that is kept
            out of the reference.
        max_ring_px: Reference pixels kept per patch. A larger ring is thinned
            by a seeded draw.
        min_ref_pixels: Reference pixels below which a year has no reference.
        low_cover_ratio: A year is flagged low when the canopy cover of its
            reference falls below this share of the median over the years.
        low_height_ratio: The same for the mean height of the reference. It is
            set to catch a failed flight and not the shift in level that
            height models show between flights (0.8 to 1.1 of the median on
            the first quad), which the ratio columns carry.
        min_flag_years: Years with a reference that a median needs.
        min_valid_share: A year is flagged partial when heights cover less
            than this share of the patch (the edge of a flight, a hole in
            the height model). Its means describe a part of the patch only.
        resid_keep_fraction: Share of its height in the before year that
            canopy must keep in the after year to count as residual canopy.
            Former canopy below it is a new gap, also at 2 m or more.
        min_gap_px: Smallest new gap that is counted, in pixels (25 is 9 m2).
        slope_within_m: Distance to residual canopy within which the slope of
            gap height against distance is fitted.
        min_slope_px: Pixels that fit needs.
        cache_mb: Windows of a patch are kept in memory when all years
            together stay under this size.
        spatial: Compute edge density, linearity and row direction.
        seed: Seed of the draw that thins a large ring.
    """

    forest_m: float = 5.0
    ring_inner_m: float = 10.0
    ring_outer_m: float = 60.0
    other_buffer_m: float = 10.0
    max_ring_px: int = 2_000_000
    min_ref_pixels: int = 1000
    low_cover_ratio: float = 0.7
    low_height_ratio: float = 0.5
    min_flag_years: int = 3
    min_valid_share: float = 0.9
    resid_keep_fraction: float = 0.5
    min_gap_px: int = 25
    slope_within_m: float = 10.0
    min_slope_px: int = 50
    cache_mb: float = 300.0
    spatial: bool = True
    seed: int = 0

    def as_dict(self) -> dict[str, Any]:
        """The settings as a plain dictionary."""
        return asdict(self)


#: Flags of a year that is not used as before, after or latest.
UNUSABLE = ("low", "partial")


def _nan() -> float:
    return float("nan")


def _valid_geometry(geom: Any) -> Any:
    return geom if geom.is_valid else geom.buffer(0)


def _cell_lookup(cells: Any) -> dict[tuple[int, int], tuple[str, str, float, str]]:
    """``(col, row)`` to ``(date, item, gsd, model)`` for the cells with data."""
    out: dict[tuple[int, int], tuple[str, str, float, str]] = {}
    if cells is None:
        return out
    for rec in cells.itertuples(index=False):
        if int(rec.n_valid) <= 0:
            continue
        gsd = rec.source_gsd
        out[(int(rec.col), int(rec.row))] = (
            str(rec.date),
            str(rec.item_id),
            float(gsd) if gsd == gsd and gsd != "" else _nan(),
            str(rec.model),
        )
    return out


def _image_of(
    patch_cells: Sequence[tuple[int, int]],
    lookup: Mapping[tuple[int, int], tuple[str, str, float, str]],
) -> dict[str, Any]:
    """Image date, tile and pixel size of the cells a patch touches."""
    found = [lookup[c] for c in patch_cells if c in lookup]
    if not found:
        return {
            "image_date": None,
            "n_image_dates": 0,
            "native_res_m": _nan(),
            "chm_item": None,
            "chm_model": None,
        }
    counts: dict[tuple[str, str, float, str], int] = {}
    for rec in found:
        counts[rec] = counts.get(rec, 0) + 1
    main = max(sorted(counts), key=lambda rec: counts[rec])
    return {
        "image_date": main[0] or None,
        "n_image_dates": len({rec[0] for rec in found}),
        "native_res_m": main[2],
        "chm_item": main[1] or None,
        "chm_model": main[3] or None,
    }


def _crown_metrics(
    crowns: Any | None,
    segmented: bool,
    area_ha: float,
    components: np.ndarray | None,
    inverse: Any,
) -> tuple[dict[str, Any], list[str]]:
    """Crown counts, diameter statistics and raw biomass of one patch and year."""
    from csdv_core.zonal.components import RESIDUAL
    from csdv_core.zonal.crowns import crown_diameter_stats

    empty = {
        "crown_count": None,
        "crown_density_ha": _nan(),
        "crown_mean": _nan(),
        "crown_cv": _nan(),
        "crown_p90": _nan(),
        "crown_height_sd": _nan(),
        "crown_height_top25_mean": _nan(),
        "resid_crown_density_ha": _nan(),
        "agb_mg": _nan(),
        "agb_mg_ha": _nan(),
    }
    if not segmented:
        return empty, ["crowns: not segmented"]
    reasons: list[str] = []
    n = 0 if crowns is None else len(crowns)
    out = dict(empty)
    out["crown_count"] = n
    out["crown_density_ha"] = n / area_ha if area_ha > 0 else _nan()
    out["agb_mg"] = 0.0
    out["agb_mg_ha"] = 0.0 if area_ha > 0 else _nan()
    if n == 0:
        return out, reasons
    stats = crown_diameter_stats(crowns)
    if stats.reason:
        reasons.append(f"crown diameters: {stats.reason}")
    out["crown_mean"] = stats.mean
    out["crown_cv"] = stats.cv
    out["crown_p90"] = stats.p90
    apex = np.sort(crowns["apex_h_m"].to_numpy(dtype=float))
    if n >= 2:
        out["crown_height_sd"] = float(apex.std())
    out["crown_height_top25_mean"] = float(apex[-max(1, math.ceil(n / 4)) :].mean())
    agb = float(np.nansum(crowns["agb_kg"].to_numpy(dtype=float))) / 1000.0
    out["agb_mg"] = agb
    out["agb_mg_ha"] = agb / area_ha if area_ha > 0 else _nan()
    if components is not None:
        cols, rows = inverse * (
            crowns["seed_x"].to_numpy(dtype=float),
            crowns["seed_y"].to_numpy(dtype=float),
        )
        rows = np.floor(rows).astype(int)
        cols = np.floor(cols).astype(int)
        ok = (
            (rows >= 0)
            & (rows < components.shape[0])
            & (cols >= 0)
            & (cols < components.shape[1])
        )
        in_residual = int((components[rows[ok], cols[ok]] == RESIDUAL).sum())
        out["resid_crown_density_ha"] = in_residual / area_ha if area_ha > 0 else _nan()
    return out, reasons


def _height_scale(
    before: Mapping[str, Any], after: Mapping[str, Any], s: MetricSettings
) -> float | None:
    """How the after year's height model reads against the before year's.

    The ratio of the mean heights of the reference forest (after over
    before). None when either year has too few reference pixels, so the
    caller compares the two years as they are.
    """
    if min(before["ref_n_pixels"], after["ref_n_pixels"]) < s.min_ref_pixels:
        return None
    was, now = float(before["ref_chm_mean"]), float(after["ref_chm_mean"])
    if not (np.isfinite(was) and np.isfinite(now) and was > 0 and now > 0):
        return None
    return now / was


def _flags(
    years: Sequence[int], ref: Mapping[int, dict[str, Any]], s: MetricSettings
) -> None:
    """Add the ratios and ``chm_flag`` to the reference numbers, in place."""
    with_ref = [y for y in years if ref[y]["ref_n_pixels"] >= s.min_ref_pixels]
    enough = len(with_ref) >= s.min_flag_years
    med_cover = (
        float(np.median([ref[y]["ref_cover"] for y in with_ref])) if enough else _nan()
    )
    med_height = (
        float(np.median([ref[y]["ref_chm_mean"] for y in with_ref]))
        if enough
        else _nan()
    )
    for year in years:
        rec = ref[year]
        rec["ref_cover_ratio"] = _nan()
        rec["ref_height_ratio"] = _nan()
        if rec["ref_n_pixels"] < s.min_ref_pixels:
            rec["chm_flag"] = "no_reference"
            continue
        if not enough:
            rec["chm_flag"] = "few_years"
            continue
        rec["ref_cover_ratio"] = (
            rec["ref_cover"] / med_cover if med_cover > 0 else _nan()
        )
        rec["ref_height_ratio"] = (
            rec["ref_chm_mean"] / med_height if med_height > 0 else _nan()
        )
        low = (
            rec["ref_cover_ratio"] < s.low_cover_ratio
            or rec["ref_height_ratio"] < s.low_height_ratio
        )
        rec["chm_flag"] = "low" if low else "ok"


def _patch_records(
    patch: Any,
    datasets: Mapping[int, Any],
    grid: UnitGrid,
    tree: Any,
    buffered_others: Any,
    crowns: Mapping[int, Mapping[str, Any]],
    lookups: Mapping[int, Mapping[tuple[int, int], tuple[str, str, float, str]]],
    s: MetricSettings,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Year rows and the patch row of one patch."""
    import shapely
    from affine import Affine
    from rasterio.features import rasterize

    from csdv_core.recovery.grid import _cells_of
    from csdv_core.zonal import components as comp
    from csdv_core.zonal import pixel
    from csdv_core.zonal.spatial import stand_spatial_metrics

    canopy_m = pixel.CANOPY_HEIGHT_THRESHOLD_M
    geom = _valid_geometry(patch.geometry)
    pad = math.ceil(s.ring_outer_m / GSD) + 1
    r0, c0, r1, c1 = box_window(grid, geom.bounds, pad_px=pad)
    shape = (r1 - r0, c1 - c0)
    if shape[0] <= 0 or shape[1] <= 0:
        return [], None
    window = (r0, c0, r1, c1)
    transform = grid.transform * Affine.translation(c0, r0)
    mask = rasterize(
        [(geom, 1)], out_shape=shape, transform=transform, fill=0, dtype="uint8"
    ).astype(bool)
    n_all = int(mask.sum())
    if n_all == 0:
        return [], None

    west, north = transform * (0, 0)
    east, south = transform * (shape[1], shape[0])
    near = tree.query(shapely.box(west, south, east, north))
    ring_geom = geom.buffer(s.ring_outer_m).difference(geom.buffer(s.ring_inner_m))
    ring = rasterize(
        [(ring_geom, 1)], out_shape=shape, transform=transform, fill=0, dtype="uint8"
    ).astype(bool)
    if len(near):
        ring &= ~rasterize(
            [(g, 1) for g in buffered_others[near]],
            out_shape=shape,
            transform=transform,
            fill=0,
            dtype="uint8",
        ).astype(bool)
    ring_idx = np.flatnonzero(ring)
    del ring
    if ring_idx.size > s.max_ring_px:
        rng = np.random.default_rng(s.seed)
        ring_idx = np.sort(rng.choice(ring_idx, size=s.max_ring_px, replace=False))

    all_years = sorted(datasets)
    keep = shape[0] * shape[1] * 4 * len(all_years) <= s.cache_mb * 1e6
    cache: dict[int, np.ndarray] = {}

    def load(year: int) -> np.ndarray:
        if year in cache:
            return cache[year]
        arr = read_heights(datasets[year], window)
        if keep:
            cache[year] = arr
        return arr

    # First pass: which years have heights on the patch, and the ring's values.
    years: list[int] = []
    ring_values: dict[int, np.ndarray] = {}
    n_valid: dict[int, int] = {}
    for year in all_years:
        arr = load(year)
        count = int(np.isfinite(arr[mask]).sum())
        if count == 0:
            continue
        years.append(year)
        n_valid[year] = count
        ring_values[year] = arr.ravel()[ring_idx]
    if not years:
        return [], None
    tall = np.zeros(ring_idx.size, dtype=np.int16)
    seen = np.zeros(ring_idx.size, dtype=np.int16)
    for values in ring_values.values():
        seen += np.isfinite(values)
        tall += values >= s.forest_m
    forest = (seen > 0) & (tall * 2 >= seen)
    ref: dict[int, dict[str, Any]] = {}
    for year in years:
        values = ring_values[year][forest]
        values = values[np.isfinite(values)]
        if values.size:
            ref[year] = {
                "ref_n_pixels": int(values.size),
                "ref_cover": float(np.mean(values >= canopy_m)),
                "ref_chm_mean": float(values.mean()),
                "ref_height_p90": float(np.percentile(values, 90)),
            }
        else:
            ref[year] = {
                "ref_n_pixels": 0,
                "ref_cover": _nan(),
                "ref_chm_mean": _nan(),
                "ref_height_p90": _nan(),
            }
    del ring_values
    _flags(years, ref, s)
    for year in years:
        if n_valid[year] < s.min_valid_share * n_all:
            ref[year]["chm_flag"] = "partial"

    year_a = int(str(patch.date_a)[:4])
    year_b = int(str(patch.date_b)[:4])
    usable = [y for y in years if ref[y]["chm_flag"] not in UNUSABLE]
    before = [y for y in usable if y <= year_a]
    after = [y for y in usable if y >= year_b]
    pre_year = max(before) if before else None
    post_year = min(after) if after else None

    components: np.ndarray | None = None
    distance: np.ndarray | None = None
    patch_row: dict[str, Any] = {
        "patch_id": patch.patch_id,
        "comp_basis": None,
        "pre_year": pre_year,
        "post_year": post_year,
        "last_year": max(usable) if usable else None,
        "n_years": len(years),
        "n_years_low": sum(1 for y in years if ref[y]["chm_flag"] == "low"),
    }
    if post_year is not None:
        scale = (
            _height_scale(ref[pre_year], ref[post_year], s)
            if pre_year is not None
            else None
        )
        components = comp.classify_components(
            load(post_year),
            mask,
            chm_ref=None if pre_year is None else load(pre_year),
            threshold_m=canopy_m,
            keep_fraction=s.resid_keep_fraction,
            height_scale=1.0 if scale is None else scale,
        )
        patch_row["comp_height_scale"] = _nan() if scale is None else scale
        n_res = int((components == comp.RESIDUAL).sum())
        n_new = int((components == comp.NEW_GAP).sum())
        n_old = int((components == comp.PREEXISTING_GAP).sum())
        total = n_res + n_new + n_old
        patch_row["comp_basis"] = "pre_post" if pre_year is not None else "post_only"
        if total:
            patch_row["residual_frac"] = n_res / total
            patch_row["new_gap_frac"] = n_new / total
            patch_row["preexisting_gap_frac"] = n_old / total
            if pre_year is not None:
                lowered = comp.lowered_canopy(
                    load(post_year), components, threshold_m=canopy_m
                )
                patch_row["lowered_frac"] = int(lowered.sum()) / total
                del lowered
        if pre_year is not None and n_res + n_new:
            patch_row["canopy_loss_frac"] = n_new / (n_res + n_new)
        labels = comp.gap_patches(components, min_area_px=s.min_gap_px)
        areas = np.bincount(labels.ravel())[1:] * GSD * GSD
        del labels
        patch_row["gap_patch_count"] = int(areas.size)
        if areas.size:
            patch_row["gap_patch_area_mean"] = float(areas.mean())
            patch_row["gap_patch_area_p90"] = float(np.percentile(areas, 90))
        if n_res and n_new:
            distance = comp.distance_to_residual(components, GSD)
            in_gap = distance[components == comp.NEW_GAP]
            patch_row["dist_residual_mean"] = float(in_gap.mean())
            patch_row["dist_residual_max"] = float(in_gap.max())

    # The pattern metrics take the patch's own bounding box, without the ring.
    in_rows = np.flatnonzero(mask.any(axis=1))
    in_cols = np.flatnonzero(mask.any(axis=0))
    tight = (
        slice(int(in_rows[0]), int(in_rows[-1]) + 1),
        slice(int(in_cols[0]), int(in_cols[-1]) + 1),
    )
    patch_cells = sorted(_cells_of([geom]))
    area_px_ha = GSD * GSD / 1e4
    inverse = ~transform
    rows: list[dict[str, Any]] = []
    previous: np.ndarray | None = None
    for year in years:
        arr = load(year)
        reasons: list[str] = []
        values = pixel.stand_values(arr, mask)
        area_ha = values.size * area_px_ha
        row: dict[str, Any] = {
            "patch_id": patch.patch_id,
            "year": year,
            **_image_of(patch_cells, lookups.get(year, {})),
            "n_pixels": int(values.size),
            "valid_share": values.size / n_all,
            "crown_fraction": float(np.mean(values >= canopy_m)),
            "gap_fraction": float(np.mean(values < canopy_m)),
            "shrub_fraction": pixel.shrub_fraction(arr, mask),
            "small_tree_fraction": pixel.small_tree_fraction(arr, mask),
            "mid_canopy_fraction": pixel.mid_canopy_fraction(arr, mask),
            "tall_canopy_fraction": pixel.tall_canopy_fraction(arr, mask),
            "chm_mean": float(values.mean()),
            "chm_median": float(np.median(values)),
            "chm_p90": float(np.percentile(values, 90)),
        }
        heights = pixel.height_stats(arr, mask)
        row.update(heights)
        row["height_sd"] = heights["height_cv"] * heights["height_mean"]
        if not np.isfinite(heights["height_mean"]):
            reasons.append("canopy heights: under 10 canopy pixels")
        if s.spatial:
            spatial, _, why = stand_spatial_metrics(
                arr[tight], mask[tight], pixel_size_m=GSD
            )
            row.update(spatial)
            reasons.extend(f"{name}: {text}" for name, text in why.items())
        row["gap_persistence"] = (
            pixel.gap_persistence(previous, arr, mask)
            if previous is not None
            else _nan()
        )
        if components is not None:
            for code, prefix in ((comp.RESIDUAL, "resid"), (comp.NEW_GAP, "newgap")):
                stats = comp.component_stats(
                    arr, components, code, threshold_m=canopy_m
                )
                row[f"{prefix}_cover"] = stats["canopy_fraction"]
                row[f"{prefix}_height_median"] = stats["height_median"]
                row[f"{prefix}_height_p90"] = stats["height_p90"]
                row[f"{prefix}_height_sd"] = stats["height_cv"] * stats["height_mean"]
            if post_year is not None and year >= post_year:
                cover = row["resid_cover"]
                row["resid_loss_frac"] = 1.0 - cover if np.isfinite(cover) else _nan()
            if distance is not None:
                sel = (
                    (components == comp.NEW_GAP)
                    & np.isfinite(arr)
                    & (distance > 0)
                    & (distance <= s.slope_within_m)
                )
                if (
                    int(sel.sum()) >= s.min_slope_px
                    and float(np.ptp(distance[sel])) > 0
                ):
                    row["newgap_height_dist_slope"] = float(
                        np.polyfit(distance[sel], arr[sel], 1)[0]
                    )
        else:
            reasons.append("components: no after year")
        year_crowns = crowns.get(year)
        crown_cols, why_crowns = _crown_metrics(
            None if year_crowns is None else year_crowns.get(patch.patch_id),
            year_crowns is not None,
            area_ha,
            components,
            inverse,
        )
        row.update(crown_cols)
        reasons.extend(why_crowns)
        row.update(ref[year])
        row["unavailable_reasons"] = " | ".join(reasons) if reasons else None
        rows.append(row)
        previous = arr
    if post_year is not None:
        at_post = next(
            (r.get("newgap_height_median") for r in rows if r["year"] == post_year),
            None,
        )
        for row in rows:
            median = row.get("newgap_height_median")
            if at_post is not None and median is not None and row["year"] >= post_year:
                row["newgap_d_height_median_post"] = median - at_post
    return rows, patch_row


def unit_records(
    datasets: Mapping[int, Any],
    grid: UnitGrid,
    patches: Any,
    *,
    crowns: Mapping[int, Any] | None = None,
    cells: Mapping[int, Any] | None = None,
    only: Sequence[str] | None = None,
    settings: MetricSettings | None = None,
) -> tuple[Any, Any, Any]:
    """Records of a unit's patches in every image year.

    Args:
        datasets: Open year rasters of the unit by image year.
        grid: The unit's grid.
        patches: GeoDataFrame of every patch of the layer on the unit, in the
            grid's CRS, with ``patch_id``, ``date_a`` and ``date_b``. All of
            them are kept out of the reference forest.
        crowns: Crown tables by year (:func:`csdv_core.recovery.crowns.year_crowns`).
            A year without a table gets empty crown and biomass columns.
        cells: Cell tables by year (:func:`csdv_core.recovery.fetch.cell_table`),
            the source of image dates.
        only: Patch IDs to compute. Default: all.
        settings: Settings. Default: :class:`MetricSettings`.

    Returns:
        ``(years, patches, timing)``: one row per patch and year with a height
        inside the patch, one row per patch that has at least one such year,
        and the seconds each patch took.
    """
    import pandas as pd
    import shapely

    s = settings or MetricSettings()
    if s.ring_outer_m > 60.0 + 1e-9:
        logger.warning(
            "The ring (%.0f m) reaches beyond the fetched halo", s.ring_outer_m
        )
    geoms = np.array(
        [_valid_geometry(g) for g in patches.geometry.values], dtype=object
    )
    tree = shapely.STRtree(geoms)
    buffered = shapely.buffer(geoms, s.other_buffer_m)
    grouped: dict[int, dict[str, Any]] = {}
    for year, table in (crowns or {}).items():
        grouped[year] = {
            pid: part for pid, part in table.groupby("patch_id", sort=False)
        }
    lookups = {year: _cell_lookup(table) for year, table in (cells or {}).items()}
    wanted = None if only is None else set(only)
    year_rows: list[dict[str, Any]] = []
    patch_rows: list[dict[str, Any]] = []
    timing: list[dict[str, Any]] = []
    start = time.perf_counter()
    for patch in patches.itertuples(index=False):
        if wanted is not None and patch.patch_id not in wanted:
            continue
        t0 = time.perf_counter()
        rows, patch_row = _patch_records(
            patch, datasets, grid, tree, buffered, grouped, lookups, s
        )
        year_rows.extend(rows)
        if patch_row is not None:
            patch_rows.append(patch_row)
        timing.append(
            {
                "patch_id": patch.patch_id,
                "area_ha": float(patch.geometry.area) / 1e4,
                "years": len(rows),
                "seconds": time.perf_counter() - t0,
            }
        )
    frame = pd.DataFrame(year_rows)
    logger.info(
        "Unit %s: %d patch years of %d patches in %.0f s",
        grid.unit,
        len(frame),
        len(patch_rows),
        time.perf_counter() - start,
    )
    return frame, pd.DataFrame(patch_rows), pd.DataFrame(timing)
