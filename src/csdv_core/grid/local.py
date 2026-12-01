"""csdv_core.grid.local: a unit made on one machine, without Slurm or a GPU.

``csdv grid queue`` builds a unit on CHPC: NAIP mosaics, height models
predicted on a GPU, detection, export. Since the NAIP-CHM archive is public
(:mod:`csdv_core.download.naip_chm`) the height models of a small box can be
read as windows, and the rest of the chain runs on a laptop in a minute or
two. :func:`make_local_unit` does that for a box around a point and leaves
the same files a CHPC unit leaves after ``csdv grid export``: the run folder,
its exported copy with ``unit.json``, and the cell layers the label steps
read.

No NAIP is written to disk. The unit record names the catalogue each year's
imagery comes from (``pc`` or ``rest``), so ``csdv label render`` reads the
imagery remotely.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from csdv_core.grid.units import GridPaths, Unit, load_unit, save_unit

logger = logging.getLogger(__name__)

__all__ = ["LocalUnit", "make_local_unit"]


@dataclass
class LocalUnit:
    """What :func:`make_local_unit` made.

    Attributes:
        unit: The unit record, with its years and their NAIP source.
        epsg: CRS of the unit's rasters.
        run_dir: The detection run folder.
        export_dir: Its exported copy, the folder ``csdv label`` reads.
        skipped: Years left out, with the reason.
        detected: Whether detection ran now (False: the run existed).
    """

    unit: Unit
    epsg: int
    run_dir: Path
    export_dir: Path
    skipped: dict[int, str] = field(default_factory=dict)
    detected: bool = False


def make_local_unit(
    paths: GridPaths,
    *,
    label: str,
    lon: float,
    lat: float,
    buffer_km: float,
    years: Sequence[int] | None = None,
    start_year: int = 2010,
    min_coverage: float = 0.9,
    min_years: int = 2,
    run_tag: str = "default",
    notes: str = "",
    figures: bool = False,
    pad_m: float = 150.0,
) -> LocalUnit:
    """Height models from the archive, detection and export of a point unit.

    A year is kept when a NAIP catalogue covers the box (so that the label
    steps can read its imagery) and the archive has a height model of it.
    A step that is already done is not repeated: height models on disk are
    kept, and a finished run is only exported again.

    Args:
        paths: Where data, runs and exports live.
        label: Unit label. The unit is ``p_<label>``.
        lon: Longitude of the centre.
        lat: Latitude of the centre.
        buffer_km: Half-width of the box.
        years: NAIP program years wanted. Default: every year from
            ``start_year`` on that both sources have.
        start_year: First year considered when ``years`` is None.
        min_coverage: Smallest share of the box a NAIP year must cover.
        min_years: Fewest years a unit needs.
        run_tag: Name of the run.
        notes: Free text for the unit record.
        figures: Write the PNG figures of the detection run.
        pad_m: Widening of the box for the rasters, as for a mosaic.

    Raises:
        ValueError: If fewer than ``min_years`` years are usable.
    """
    from csdv_core.disturbance.params import resolve_params
    from csdv_core.disturbance.pipeline import run_detection
    from csdv_core.download import naip_auto, naip_chm
    from csdv_core.grid.export import export_run

    unit = Unit.point(lon, lat, buffer_km, label=label, notes=notes)
    uid = unit.unit_id
    epsg = naip_chm.utm_epsg(lon)
    run_dir = paths.run_dir(uid, run_tag)
    saved = load_unit(paths, uid)
    skipped: dict[int, str] = {}

    if (run_dir / "summary.json").is_file() and saved is not None and saved.years:
        unit = saved
        logger.info("%s: the run exists, exporting it again", uid)
        detected = False
    else:
        pc, rest = naip_auto.discover_years(unit.bbox_4326)
        plan = naip_auto.plan_years(
            pc, rest, years=years, start_year=start_year, min_coverage=min_coverage
        )
        skipped.update({int(y): str(why) for y, why in plan.skipped.items()})
        chm_paths, failed = naip_chm.download_chm_years(
            unit.bbox_4326,
            site=uid,
            out_root=paths.data_root / "naip_chm",
            years=plan.year_list,
            epsg=epsg,
            pad_m=pad_m,
        )
        skipped.update({y: f"no height model: {why}" for y, why in failed.items()})
        usable = [p for p in plan.years if p.year in chm_paths]
        if len(usable) < max(2, min_years):
            raise ValueError(
                f"{uid}: {len(usable)} usable years, fewer than {min_years} "
                f"(left out: {skipped})"
            )
        unit.years = {
            p.year: {"source": p.source, "coverage": round(p.coverage, 4)}
            for p in usable
        }
        unit.skipped_years = dict(skipped)
        save_unit(paths, unit)
        params = resolve_params(
            None,
            {
                "inputs.years": [p.year for p in usable],
                "figures.enabled": figures,
            },
        )
        run_detection(
            params,
            uid,
            run_dir,
            command_line=f"csdv grid local-unit --label {label} (height models "
            "of the NAIP-CHM v1 archive)",
        )
        detected = True

    result = export_run(paths, uid, run_tag, quicklooks=False)
    return LocalUnit(
        unit=unit,
        epsg=epsg,
        run_dir=run_dir,
        export_dir=result.export_dir,
        skipped=skipped,
        detected=detected,
    )
