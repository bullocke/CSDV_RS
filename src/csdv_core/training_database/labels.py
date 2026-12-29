"""Load one legacy label run, preserving its native row keys.

Inputs are sampling CSVs, a GeoPackage, stack metadata and chip parquet.
Outputs are coverage rows for one snapshot, including unbuilt windows.
"""

from __future__ import annotations

import csv
import json
import logging
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import date
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely

from .catalog import alias, canonical
from .masks import components

logger = logging.getLogger(__name__)


def _rows(path: Path | None) -> list[dict]:
    if path is None or not path.is_file():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(line for line in stream if not line.startswith("#")))


def _project(geom, epsg):
    if geom is None or geom.is_empty:
        return None, None, None, "empty"
    from pyproj import Transformer
    from shapely.ops import transform

    valid = geom.is_valid
    if epsg != 5070:
        geom = transform(
            Transformer.from_crs(epsg, 5070, always_xy=True).transform, geom
        )
    work = geom
    method = "original"
    if not work.is_valid:
        method = f"make_valid shapely {shapely.__version__} GEOS {shapely.geos_version_string}"
        work = shapely.make_valid(work)
    parts = [
        g
        for g in shapely.get_parts(shapely.get_parts(work))
        if g.geom_type == "Polygon"
    ]
    work = shapely.union_all(parts) if parts else None
    if work is None or not work.area or not work.is_valid:
        return None, valid, None, method
    return work, valid, work.area - geom.area, method


def _events(db, batch, family, path, windows):
    frame = gpd.read_file(path, layer="events", engine="pyogrio", fid_as_index=True)
    epsg = frame.crs.to_epsg()
    for fid, row in zip(frame.index, frame.to_dict("records"), strict=True):
        name = row["window_id"]
        if name not in windows:
            continue
        win, unit = windows[name]
        if unit != row["unit"]:
            raise ValueError(f"Event {fid} unit differs from its window")
        original = row.pop("geometry")
        row = {k: None if pd.isna(v) else v for k, v in row.items()}
        candidate = row["candidate_ids"]
        event = alias(db, family, "event", unit, candidate)
        work, valid, delta, method = _project(original, epsg)
        key = db.execute(
            "INSERT INTO occurrence VALUES(NULL,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                win,
                event,
                candidate,
                row["event_id"],
                int(fid),
                row["outcomes"],
                row["loss_intervals"],
                row["severity"],
                row["agent"],
                canonical(row),
                shapely.to_wkb(original),
                epsg,
                shapely.to_wkb(work),
                valid,
                delta,
                method,
            ),
        ).lastrowid
        if work is None:
            db.execute(
                "INSERT INTO issue VALUES(?,?,?)",
                (batch, row["event_id"], "unusable geometry"),
            )
        else:
            x, y, X, Y = work.bounds
            db.execute("INSERT INTO event_index VALUES(?,?,?,?,?)", (key, x, X, y, Y))


def _pairs(db, batch, paths, windows):
    by_window = defaultdict(list)
    path = paths["labels"]
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    ) as src:
        src.row_factory = sqlite3.Row
        for row in src.execute("SELECT * FROM acquisitions ORDER BY window_id,year"):
            if row["window_id"] in windows:
                by_window[row["window_id"]].append(row)
        has_events = src.execute(
            "SELECT 1 FROM gpkg_contents WHERE table_name='events'"
        ).fetchone()
    shares = {
        (r["window_id"], r["interval"]): canonical(r)
        for r in _rows(paths.get("intervals"))
    }
    if not shares:
        db.execute(
            "INSERT INTO issue VALUES(?,?,?)", (batch, "intervals", "no window shares")
        )
    sequences = {}
    for name, rows in by_window.items():
        win, unit = windows[name]
        stack = paths.get(f"stack/{name}")
        meta = json.loads(stack.read_text()) if stack else {}
        if meta and (meta["unit"], meta["window_id"]) != (unit, name):
            raise ValueError(f"Wrong stack for {name}")
        days = []
        for k, r in enumerate(rows):
            day = r["acquisition_date"]
            if r["unit"] != unit:
                raise ValueError(f"Wrong acquisition unit for {name}")
            year = meta.get("years", {}).get(str(r["year"]))
            if year and year["date"] != day:
                db.execute(
                    "INSERT INTO issue VALUES(?,?,?)",
                    (batch, f"{name}/{day}", "stack date mismatch"),
                )
                year = None
            db.execute(
                "INSERT INTO acquisition VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    win,
                    k,
                    day,
                    r["year"],
                    r["native_m"],
                    r["naip_source"],
                    r["item_ids"],
                    r["fid"],
                    canonical(year) if year else None,
                ),
            )
            if k:
                interval = f"{days[-1]}_{day}"
                length = (date.fromisoformat(day) - date.fromisoformat(days[-1])).days
                db.execute(
                    "INSERT INTO pair VALUES(?,?,?,?,?)",
                    (win, k - 1, k, length, shares.get((name, interval))),
                )
            days.append(day)
        sequences[name] = days
    return sequences, has_events


def _chip(db, batch, paths, row, windows, sequences):
    name, chip = row["window_id"], row["chip_id"]
    win, unit = windows[name]
    days = json.loads(row["dates"])
    if row["unit"] != unit or days != sequences[name]:
        raise ValueError(f"Wrong owner or dates for {chip}")
    key = db.execute(
        "INSERT INTO chip VALUES(NULL,?,?,?,?,?,?,?)",
        (batch, chip, win, row["epsg"], row["bounds"], row["pixels"], canonical(row)),
    ).lastrowid
    arrays = [json.loads(row[field]) for field in ("background", "partial", "full")]
    samples = []
    for k, b, p, f in zip(range(len(days) - 1), *arrays, strict=True):
        ignore = row["pixels"] - b - p - f
        sample = db.execute(
            "INSERT INTO sample VALUES(NULL,?,?,?,?,?,?,?)",
            (key, win, k, b, p, f, ignore),
        ).lastrowid
        samples.append((sample, (b, p, f, ignore)))
    if f"change/{chip}" in paths:
        db.executemany(
            "INSERT INTO component VALUES(?,?,?,?,?,?,?)",
            components(paths, chip, days, samples),
        )


def load_labels(
    db: sqlite3.Connection,
    batch: int,
    paths: dict[str, Path],
    *,
    family: str,
    reserved: set[str],
    excluded: bool = False,
    selection: set[str] | None = None,
) -> None:
    """Insert one sampling effort, optionally restricting it to selected windows.

    Args:
        db: Open import transaction.
        batch: Snapshot being added.
        paths: Named paths in the input inventory.
        family: Documented sampling family for cross-variant identity.
        reserved: Units held out beside explicit test sites.
        excluded: Exclude a control run regardless of its original roles.
        selection: Window IDs for a small import, or all windows.
    Raises:
        ValueError: Conflicting owners, dates or mask counts.
    """
    sites = {r["unit"]: r for r in _rows(paths.get("sites"))}
    locations = {r["unit"]: r for r in _rows(paths.get("locations"))}
    rows = _rows(paths["windows"])
    if selection is not None:
        rows = [r for r in rows if r["window_id"] in selection]
        if {r["window_id"] for r in rows} != selection:
            raise ValueError("Missing requested windows")
    units = {r["unit"] for r in rows}
    if selection is None:
        units.update(r["unit"] for r in _rows(paths["units"]))
        units.update(sites)
        # A context lookup can contain other sites from the parent sample.
        # Only the roster, site registry and windows establish membership.
    for unit in sorted(units):
        site = sites.get(unit, {})
        role = site.get("role", "train")
        if excluded:
            role = "excluded"
        elif unit in reserved:
            role = "test"
        identity = alias(db, family, "place", unit)
        db.execute(
            "INSERT INTO place VALUES(?,?,?,?,?,?,?)",
            (
                batch,
                unit,
                identity,
                role,
                site.get("holdout_with") or None,
                canonical(site) if site else None,
                canonical(locations.get(unit)),
            ),
        )
    windows = {}
    for r in rows:
        key = db.execute(
            "INSERT INTO window VALUES(NULL,?,?,?,?)",
            (batch, r["unit"], r["window_id"], canonical(r)),
        ).lastrowid
        windows[r["window_id"]] = (key, r["unit"])
    if not paths["labels"].is_file():
        if paths["chips"].is_file():
            raise ValueError("Cannot verify chip dates without acquisitions")
        return
    sequences, events = _pairs(db, batch, paths, windows)
    if events:
        _events(db, batch, family, paths["labels"], windows)
    if paths["chips"].is_file():
        for row in pd.read_parquet(paths["chips"]).to_dict("records"):
            if selection is None or row["window_id"] in selection:
                _chip(db, batch, paths, row, windows, sequences)
