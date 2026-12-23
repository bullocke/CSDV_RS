"""csdv_core.recovery.crowns: tree tops and crown biomass on a unit's patches.

One year of a unit is segmented block by block with ``naipcrowns``
(:func:`naipcrowns.tiles.segment_block`, default parameters). Heights more
than :data:`SEGMENT_RING_M` from every patch are blanked first, so only the
patches and the ring that shapes their edge crowns are segmented. A crown is
kept when its tree top lies inside a patch, and it takes the raw Tallo biomass
of its biome (:func:`naipcrowns.agb.crown_agb_kg`). No scaling factor K is
applied: the raw value is stored, so a factor is a multiplication later.

Crowns are kept as tree-top points with their attributes, not as outlines.

The crowns within :data:`RING_CROWN_M` of a patch are kept a second time, in
a small table of their own, each once and whether inside a patch or not. The
metrics take the biomass of the reference forest from them.

Inputs: an open year raster, the unit's grid and its patches. Outputs: a
DataFrame of crowns, one row per crown and patch that holds its tree top, and
the table of crowns near the patches.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from csdv_core.recovery.fetch import read_heights
from csdv_core.recovery.grid import CELL_PX, GSD, UnitGrid

logger = logging.getLogger(__name__)

__all__ = [
    "BLOCK_CELLS",
    "CROWN_COLUMNS",
    "RING_COLUMNS",
    "RING_CROWN_M",
    "SEGMENT_RING_M",
    "crown_settings",
    "segment_year",
    "year_crowns",
]

#: Ground around a patch that is segmented with it, metres: the halo of the
#: default parameters (three crown radii and the smoothing kernel, 37.8 m),
#: rounded up.
SEGMENT_RING_M = 40.0
#: Crowns this close to a patch are kept for the reference forest, metres.
#: Beyond it a crown's neighbours may lie in the blanked ground.
RING_CROWN_M = 25.0
RING_COLUMNS = ["year", "seed_x", "seed_y", "apex_h_m", "agb_kg"]
#: Cells along one side of a segmentation block.
BLOCK_CELLS = 4
CROWN_COLUMNS = [
    "patch_id",
    "year",
    "seed_x",
    "seed_y",
    "apex_h_m",
    "crown_diam_m",
    "area_m2",
    "agb_kg",
    "biome",
    "model_biome",
]


def crown_settings() -> dict[str, str]:
    """Versions and keys that name the crowns and their biomass."""
    import naipcrowns
    from naipcrowns.national.agbpass import allometry_key
    from naipcrowns.params import DEFAULT_PARAMS

    return {
        "naipcrowns_version": naipcrowns.__version__,
        "segmentation_key": DEFAULT_PARAMS.key,
        "allometry_key": allometry_key(),
        "k": "none",
    }


def _empty(columns: list[str] = CROWN_COLUMNS) -> Any:
    import pandas as pd

    return pd.DataFrame({c: [] for c in columns})


def year_crowns(
    dataset: Any,
    grid: UnitGrid,
    patches: Any,
    year: int,
    *,
    biome_layer: Any | None = None,
    biome: str | None = None,
    lonlat_bounds: tuple[float, float, float, float] | None = None,
) -> Any:
    """Crowns of one year whose tree top lies inside a patch.

    The first table of :func:`segment_year`, which has the arguments.
    """
    return segment_year(
        dataset,
        grid,
        patches,
        year,
        biome_layer=biome_layer,
        biome=biome,
        lonlat_bounds=lonlat_bounds,
    )[0]


def segment_year(
    dataset: Any,
    grid: UnitGrid,
    patches: Any,
    year: int,
    *,
    biome_layer: Any | None = None,
    biome: str | None = None,
    lonlat_bounds: tuple[float, float, float, float] | None = None,
) -> tuple[Any, Any]:
    """Crowns of one year in the patches, and the crowns near the patches.

    Args:
        dataset: The unit's open raster of that year.
        grid: The unit's grid.
        patches: GeoDataFrame of the unit's patches in the grid's CRS, with
            ``patch_id``.
        year: NAIP program year, written into the table.
        biome_layer: Biomes from ``naipcrowns.national.biomes.load_biome_layer``.
        biome: One biome name for every crown, used when there is no layer.
        lonlat_bounds: ``(west, south, east, north)`` of the unit in degrees,
            needed with ``biome_layer``.

    Returns:
        ``(crowns, ring)``. ``crowns`` has :data:`CROWN_COLUMNS`, and a crown
        inside two patches (two intervals on the same ground) has two rows.
        ``ring`` has :data:`RING_COLUMNS` and one row per crown within
        :data:`RING_CROWN_M` of a patch, those inside a patch included.

    Raises:
        ValueError: If neither a biome layer nor a biome name is given.
    """
    import geopandas as gpd
    import pandas as pd
    import shapely
    from affine import Affine
    from naipcrowns.agb import crown_agb_kg, model_biomes
    from naipcrowns.params import DEFAULT_PARAMS
    from naipcrowns.tiles import default_overlap_px, segment_block
    from rasterio.features import rasterize

    if biome_layer is None and biome is None:
        raise ValueError("Give a biome layer or a biome name")
    halo = default_overlap_px(DEFAULT_PARAMS, GSD)
    block = BLOCK_CELLS * CELL_PX
    ringed = patches.geometry.buffer(SEGMENT_RING_M)
    tree = shapely.STRtree(ringed.values)
    crs = f"EPSG:{grid.epsg}"
    base = grid.transform
    found: list[Any] = []
    for r0 in range(0, grid.height, block):
        for c0 in range(0, grid.width, block):
            interior = (
                r0,
                c0,
                min(r0 + block, grid.height),
                min(c0 + block, grid.width),
            )
            window = (
                max(r0 - halo, 0),
                max(c0 - halo, 0),
                min(interior[2] + halo, grid.height),
                min(interior[3] + halo, grid.width),
            )
            transform = base * Affine.translation(window[1], window[0])
            shape = (window[2] - window[0], window[3] - window[1])
            west, north = transform * (0, 0)
            east, south = transform * (shape[1], shape[0])
            near = tree.query(shapely.box(west, south, east, north))
            if len(near) == 0:
                continue
            keep = rasterize(
                [(g, 1) for g in ringed.values[near]],
                out_shape=shape,
                transform=transform,
                fill=0,
                all_touched=True,
                dtype="uint8",
            ).astype(bool)
            if not keep.any():
                continue
            chm = read_heights(dataset, window)
            chm[~keep] = np.nan
            if not np.isfinite(chm).any():
                continue
            crowns = segment_block(
                chm,
                transform,
                crs,
                window=window,
                interior=interior,
                raster_width_px=grid.width,
                params=DEFAULT_PARAMS,
            )
            if len(crowns):
                found.append(
                    pd.DataFrame(
                        crowns[
                            ["seed_x", "seed_y", "apex_h_m", "crown_diam_m", "area_m2"]
                        ]
                    )
                )
    if not found:
        return _empty(), _empty(RING_COLUMNS)
    crowns = pd.concat(found, ignore_index=True)
    if biome_layer is not None:
        if lonlat_bounds is None:
            raise ValueError("lonlat_bounds is needed with a biome layer")
        from naipcrowns.national.biomes import crown_biomes

        crowns["biome"] = crown_biomes(
            crowns["seed_x"].to_numpy(),
            crowns["seed_y"].to_numpy(),
            crs,
            lonlat_bounds,
            biome_layer,
        )
    else:
        crowns["biome"] = np.full(len(crowns), biome, dtype=object)
    crowns["model_biome"], _ = model_biomes(crowns["biome"].to_numpy(dtype=object))
    crowns["agb_kg"] = crown_agb_kg(
        crowns["apex_h_m"].to_numpy(),
        crowns["crown_diam_m"].to_numpy(),
        crowns["model_biome"].to_numpy(dtype=object),
    ).astype("float32")
    points = gpd.GeoDataFrame(
        crowns,
        geometry=gpd.points_from_xy(crowns["seed_x"], crowns["seed_y"]),
        crs=crs,
    )
    close = shapely.STRtree(patches.geometry.values).query(
        points.geometry.values, predicate="dwithin", distance=RING_CROWN_M
    )[0]
    ring = crowns.iloc[np.unique(close)]
    ring = pd.DataFrame(
        {
            "year": int(year),
            "seed_x": ring["seed_x"].to_numpy(),
            "seed_y": ring["seed_y"].to_numpy(),
            "apex_h_m": ring["apex_h_m"].to_numpy(dtype="float32"),
            "agb_kg": ring["agb_kg"].to_numpy(dtype="float32"),
        }
    )[RING_COLUMNS]
    inside = gpd.sjoin(
        points, patches[["patch_id", "geometry"]], predicate="within", how="inner"
    )
    if inside.empty:
        return _empty(), ring
    names = inside["biome"].to_numpy(dtype=object)
    model = inside["model_biome"].to_numpy(dtype=object)
    out = pd.DataFrame(
        {
            "patch_id": inside["patch_id"].to_numpy(),
            "year": int(year),
            "seed_x": inside["seed_x"].to_numpy(),
            "seed_y": inside["seed_y"].to_numpy(),
            "apex_h_m": inside["apex_h_m"].to_numpy(dtype="float32"),
            "crown_diam_m": inside["crown_diam_m"].to_numpy(dtype="float32"),
            "area_m2": inside["area_m2"].to_numpy(dtype="float32"),
            "agb_kg": inside["agb_kg"].to_numpy(dtype="float32"),
            "biome": names,
            "model_biome": model,
        }
    )
    logger.info(
        "Unit %s, %d: %d crowns in patches, %d near them (%d segmented), "
        "halo %d px, ring %.0f m",
        grid.unit,
        year,
        len(out),
        len(ring),
        len(crowns),
        halo,
        math.ceil(SEGMENT_RING_M),
    )
    return out[CROWN_COLUMNS], ring
