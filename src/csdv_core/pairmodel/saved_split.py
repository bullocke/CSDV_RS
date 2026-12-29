"""Save and validate a training database split against a merged chip folder.

Inputs are a saved manifest, the full chip table and the site's reservations.
Output is a pinned assignment for every chip, including ineligible chips.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from csdv_core.pairmodel import data as D
from csdv_core.training_database.catalog import canonical

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SavedSplit:
    """Verified block assignments and the digest of the file actually read."""

    digest: str
    units: D.Split
    sides: pd.Series


def _unique(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in saved split")
    return result


def _layout(table: pd.DataFrame) -> str:
    if "run" not in table:
        raise ValueError("Saved splits require a merged chip table with a run column")
    layout = {}
    for chip in table.itertuples():
        bounds = json.loads(chip.bounds)
        side = math.isqrt(chip.pixels)
        if (
            not chip.window_id.startswith(f"{chip.run}:")
            or side**2 != chip.pixels
            or side == 0
            or len(bounds) != 4
            or any(
                not math.isclose(bounds[i + 2] - bounds[i], side * D.GSD, abs_tol=1e-5)
                for i in (0, 1)
            )
        ):
            raise ValueError("Changed chip grid or source run")
        layout[chip.chip_id] = dict(
            window=chip.window_id,
            unit=chip.unit,
            epsg=chip.epsg,
            bounds=bounds,
            dates=json.loads(chip.dates),
        )
    return hashlib.sha256(canonical(layout).encode()).hexdigest()


def load_saved_split(
    path: Path,
    chips_dir: Path,
    *,
    holdout_units: tuple[str, ...] = (),
    hold_roles: tuple[str, ...] = (),
) -> SavedSplit:
    """Load saved assignments without regenerating blocks or reading rasters.

    Args:
        path: Split manifest under its SHA-256 directory or named by its SHA-256.
        chips_dir: Merged chip folder with chips.parquet and sites.csv.
        holdout_units: Additional units the caller requires to be held out.
        hold_roles: Additional reserved site roles. Test sites are always reserved.
    Returns:
        Training and validation unit pools, test units and all non-test chip sides.
    Raises:
        ValueError: Identity, layout, chip membership or site reservations differ.
    """
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    spec = json.loads(raw, object_pairs_hook=_unique)
    if not isinstance(spec, dict) or spec.get("schema") != "csdv-saved-split-1":
        raise ValueError("Expected a csdv-saved-split-1 manifest")
    if digest not in (path.parent.name, path.stem):
        raise ValueError("Saved split SHA-256 differs from its directory or file name")
    table = pd.read_parquet(chips_dir / "chips.parquet")
    if _layout(table) != spec.get("layout"):
        raise ValueError("Saved split layout differs in chip owner, grid or dates")
    return _validate(spec, digest, table, chips_dir, holdout_units, hold_roles)


def _validate(
    spec: dict,
    digest: str,
    table: pd.DataFrame,
    chips_dir: Path,
    holdout_units: tuple[str, ...],
    hold_roles: tuple[str, ...],
) -> SavedSplit:
    sites_path = chips_dir / D.SITES_FILE
    if hashlib.sha256(sites_path.read_bytes()).hexdigest() != spec.get("sites_sha256"):
        raise ValueError("Site definitions differ from the saved split")
    sides = spec.get("assignments")
    if (
        not isinstance(sides, dict)
        or table.chip_id.duplicated().any()
        or set(sides) != set(table.chip_id)
        or any(v not in ("train", "val", "test", "dropped") for v in sides.values())
    ):
        raise ValueError("Invalid or incomplete saved chip assignments")
    test = spec.get("test_units")
    if (
        not isinstance(test, list)
        or not all(isinstance(u, str) for u in test)
        or len(set(test)) != len(test)
    ):
        raise ValueError("Invalid saved test units")
    known = set(table.unit)
    held = set(test)
    sites = D.load_sites(chips_dir)
    required = set(holdout_units) | (
        set(D.role_units(sites, ("test", *hold_roles))) & known
    )
    required |= set(D.tied_units(sites, sorted(held))) & known
    if (
        not required <= held
        or not held <= known
        or not (table.unit.isin(held) == table.chip_id.map(sides).eq("test")).all()
    ):
        raise ValueError("Saved split differs from required test reservations")
    _check_blocks(table, sides)
    pool = tuple(sorted(known - held))
    assignments = pd.Series(
        {k: v for k, v in sides.items() if v != "test"}, dtype=object
    )
    logger.info("Using saved chip split %s", digest)
    return SavedSplit(digest, D.Split(pool, pool, tuple(sorted(held))), assignments)


def _check_blocks(table: pd.DataFrame, sides: dict[str, str]) -> None:
    """Enforce the block planner's window and one-chip separation rules."""
    windows = {}
    train, val = set(), set()
    for chip in table.itertuples():
        side = sides[chip.chip_id]
        if side == "dropped":
            continue
        if windows.setdefault(chip.window_id, side) != side:
            raise ValueError("Saved split sends a window to multiple sides")
        if side != "test":
            bounds = json.loads(chip.bounds)
            width = math.isqrt(chip.pixels) * D.GSD
            cell = (chip.epsg, round(bounds[0] / width), round(bounds[1] / width))
            (train if side == "train" else val).add(cell)
    if any(
        (epsg, x + dx, y + dy) in train
        for epsg, x, y in val
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
    ):
        raise ValueError("Saved training and validation chips touch or overlap")


def save_block_split(
    directory: Path, chips_dir: Path, sides: pd.Series, test_units: tuple[str, ...]
) -> Path:
    """Freeze the trainer's block assignments in a content-addressed directory.

    Args:
        directory: Parent directory for split IDs.
        chips_dir: Merged chip folder with chips.parquet and sites.csv.
        sides: Training, validation and dropped assignments indexed by chip ID.
        test_units: Units held out of block assignment.
    Returns:
        Path of the verified split manifest.
    Raises:
        ValueError: Assignments are incomplete or conflict with reservations,
            or an existing file differs from the proposed manifest.
    """
    table = pd.read_parquet(chips_dir / "chips.parquet")
    reserved = table.loc[table.unit.isin(test_units), "chip_id"]
    if sides.index.has_duplicates or sides.index.isin(reserved).any():
        raise ValueError("Duplicate or reserved chip in block assignments")
    spec = dict(
        schema="csdv-saved-split-1",
        assignments={**sides.to_dict(), **dict.fromkeys(reserved, "test")},
        test_units=sorted(test_units),
        sites_sha256=hashlib.sha256(
            (chips_dir / D.SITES_FILE).read_bytes()
        ).hexdigest(),
        layout=_layout(table),
    )
    payload = canonical(spec).encode()
    digest = hashlib.sha256(payload).hexdigest()
    _validate(spec, digest, table, chips_dir, test_units, ())
    path = directory / digest / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(payload)
    except FileExistsError:
        if path.read_bytes() != payload:
            raise ValueError(f"Existing split differs from its ID at {path}") from None
    return path
