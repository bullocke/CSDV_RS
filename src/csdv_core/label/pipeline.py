"""csdv_core.label.pipeline: the labelling steps over a folder of windows.

A label run is one folder:

    windows.csv              the windows (written by the sampler, editable)
    candidates/<unit>.gpkg   the unit's candidates, in its UTM CRS
    stacks/<window_id>/      four-band NAIP of each window (where rendered)
    requests/<window_id>/    request JPEGs and ``requests.jsonl``
    answers.jsonl            one record per model answer
    ledger.jsonl, responses/ cost ledger and response cache
    chips/                   training chips
    labels/                  vector labels and tables
    locations.csv            location text of units (optional, see requests)
    judged.csv               the candidates to judge per window (optional)

Rendering needs the imagery and no API key. Asking the models needs the
request files and the keys, but no imagery. Building the labels needs
neither. The three can therefore run on different machines.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

from csdv_core.config import load_label
from csdv_core.config._models import LabelConfig
from csdv_core.label import candidates as C
from csdv_core.label import judge as J
from csdv_core.label.inputs import UnitInputs, load_unit_inputs
from csdv_core.label.labels import JudgedCandidate, WindowLabels, window_labels
from csdv_core.label.lattice import GSD, Window
from csdv_core.label.requests import Request, context_of, load_locations
from csdv_core.label.stacks import (
    CELL_NDVI_FILE,
    CellNdvi,
    WindowStack,
    build_stack,
    load_cell_ndvi,
    load_stack,
    unit_cell_ndvi,
    write_cell_ndvi,
)
from csdv_core.label.views import View

logger = logging.getLogger(__name__)

WINDOW_COLUMNS = ["window_id", "unit", "epsg", "ix0", "iy0", "nx", "ny"]
#: Location text of the run's units, read when the run is opened.
LOCATIONS_FILE = "locations.csv"
#: The candidates to judge in each window (columns ``window_id``, ``cand_id``).
JUDGED_FILE = "judged.csv"

__all__ = [
    "WINDOW_COLUMNS",
    "LabelRun",
    "WindowParts",
    "build_window",
    "load_requests",
    "render_window",
    "request_index",
    "window_parts",
]


@dataclass
class LabelRun:
    """One label run: its folder, the disturbance runs it draws on, its thresholds.

    Attributes:
        root: Folder of the label run.
        runs_dir: Folder holding one disturbance run folder per unit. For
            exported runs that is ``<export_dir>/runs/<run_tag>``. On CHPC
            pass ``<results>/disturbance`` and ``run_subdir=<run_tag>``.
        run_tag: Run tag of the disturbance runs.
        run_subdir: Sub-folder of each unit folder that holds the run.
        layers_dir: Folder with pulled cell layers (``<unit>/<tag>/``), when
            they are not inside the run folders.
        models: The two models whose verdicts are combined.
    """

    root: Path
    runs_dir: Path
    run_tag: str = "default"
    run_subdir: str = ""
    layers_dir: Path | None = None
    models: tuple[str, str] = ("gem37", "terra")
    cfg: LabelConfig = field(default_factory=load_label)
    _units: dict[str, UnitInputs] = field(default_factory=dict, repr=False)
    _fire: Any = field(default=None, repr=False)
    _causes: Any = field(default=None, repr=False)
    _cands: dict[str, gpd.GeoDataFrame] = field(default_factory=dict, repr=False)
    _judged: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        locations = Path(self.root) / LOCATIONS_FILE
        if locations.is_file():
            n = load_locations(locations)
            logger.info("%d unit locations read from %s", n, locations)

    @property
    def answers(self) -> Path:
        return self.root / "answers.jsonl"

    def judged_list(self) -> dict[str, set[str]] | None:
        """The candidates to judge per window, or None when every one is.

        ``judged.csv`` is written by the sampler when a window is to be
        judged in part: the seed and a few more, each candidate in one
        window only. A candidate of a window that the file does not name
        is left unjudged there, which the label rules treat like any
        candidate without a verdict (unlabelled in the interval that
        flagged it). A window the file does not name at all has no judged
        candidate.
        """
        if self._judged is None:
            path = self.root / JUDGED_FILE
            if not path.is_file():
                self._judged = False
            else:
                table = pd.read_csv(path, dtype=str, keep_default_na=False)
                missing = {"window_id", "cand_id"} - set(table.columns)
                if missing:
                    raise ValueError(f"{path} lacks the columns {sorted(missing)}")
                self._judged = {
                    str(wid): set(group["cand_id"])
                    for wid, group in table.groupby("window_id")
                }
        return self._judged or None

    def fire_perimeters(self) -> Any:
        """The fire perimeters of ``routing.fire_perimeters``, or None.

        Raises:
            FileNotFoundError: If the configured file is missing, so that a
                build never runs without a rule it was asked to apply.
        """
        name = self.cfg.routing.fire_perimeters
        if not name:
            return None
        if self._fire is None:
            from csdv_core.label.fire import FirePerimeters

            path = Path(name)
            if not path.is_absolute():
                path = self.root / path
            if not path.exists():
                raise FileNotFoundError(
                    f"routing.fire_perimeters names {path}, which does not exist"
                )
            self._fire = FirePerimeters.read(
                path, self.cfg.routing.fire_perimeter_share
            )
        return self._fire

    def cause_overrides(self) -> dict[str, Any]:
        """The causes of ``routing.cause_overrides`` by candidate, or none.

        Raises:
            FileNotFoundError: If the configured file is missing, so that a
                build never runs without a table it was asked to apply.
        """
        name = self.cfg.routing.cause_overrides
        if not name:
            return {}
        if self._causes is None:
            from csdv_core.label.cause import read_cause_overrides

            path = Path(name)
            if not path.is_absolute():
                path = self.root / path
            if not path.exists():
                raise FileNotFoundError(
                    f"routing.cause_overrides names {path}, which does not exist"
                )
            self._causes = read_cause_overrides(path)
            logger.info("%d cause overrides read from %s", len(self._causes), path)
        return self._causes

    def unit(self, unit_id: str) -> UnitInputs:
        if unit_id not in self._units:
            run_dir = self.runs_dir / unit_id
            if self.run_subdir:
                run_dir = run_dir / self.run_subdir
            layers = (
                self.layers_dir / unit_id / self.run_tag if self.layers_dir else None
            )
            self._units[unit_id] = load_unit_inputs(
                run_dir, layers_root=layers, run_tag=self.run_tag
            )
        return self._units[unit_id]

    def candidates(self, unit_id: str) -> gpd.GeoDataFrame:
        """Candidates of a unit: the saved file, else computed and saved."""
        if unit_id not in self._cands:
            path = self.root / "candidates" / f"{unit_id}.gpkg"
            if path.exists():
                frame = gpd.read_file(path)
            else:
                unit = self.unit(unit_id)
                frame = C.unit_candidates(unit, self.cfg.candidates)
                # Without the cell layers the set is incomplete (detected
                # objects only), so it is not saved as the unit's candidates.
                if unit.has_layers:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    frame.to_file(path, layer="candidates")
            self._cands[unit_id] = frame
        return self._cands[unit_id]

    def windows(self) -> pd.DataFrame:
        table = pd.read_csv(self.root / "windows.csv", keep_default_na=False)
        missing = [c for c in WINDOW_COLUMNS if c not in table]
        if missing:
            raise ValueError(f"windows.csv lacks the columns {missing}")
        return table

    def window(self, row: Any) -> Window:
        return Window(
            str(row.window_id),
            str(row.unit),
            int(row.epsg),
            int(row.ix0),
            int(row.iy0),
            int(row.nx),
            int(row.ny),
            self.cfg.chips.chip_px,
        )


@dataclass
class WindowParts:
    """A window with what the steps need of it."""

    unit: UnitInputs
    window: Window
    candidates: gpd.GeoDataFrame
    stack: WindowStack | None = None


def window_parts(
    run: LabelRun,
    row: Any,
    *,
    with_stack: bool = True,
    keep_model: set[str] | None = None,
) -> WindowParts | None:
    """Unit, window, candidates and (optionally) imagery of one window.

    Candidates are those that reach into the window or its collar. Only
    those with enough area inside the window are marked ``judged``. The
    others still keep their ring of unlabelled ground.

    Args:
        run: The label run.
        row: A row of ``windows.csv``.
        with_stack: Load the window's imagery.
        keep_model: ``model`` candidates to keep although this window does
            not judge them, because another window does (see
            :func:`build_window`).

    Returns:
        None when the imagery is wanted and lacks a year of the unit, since
        the cell layers and the verdict states are indexed by those years.
    """
    cfg = run.cfg
    unit = run.unit(str(row.unit))
    window = run.window(row)
    stack = None
    if with_stack:
        stack = load_stack(run.root / "stacks" / window.window_id)
        if stack.years != unit.years:
            logger.warning(
                "%s: stack years %s differ from the unit's %s, skipped",
                window.window_id,
                stack.years,
                unit.years,
            )
            return None
    pad = cfg.chips.collar_px * GSD
    x0, y0, x1, y1 = window.bounds
    every = run.candidates(unit.unit)
    near = C.window_candidates(
        every, (x0 - pad, y0 - pad, x1 + pad, y1 + pad), cfg.candidates.min_ha
    )
    inside = C.window_candidates(every, window.bounds, cfg.candidates.min_ha)
    visible = inside.set_index("cand_id")["visible_ha"]
    near["visible_ha"] = near["cand_id"].map(visible).fillna(0.0)
    near["judged"] = (near["area_ha"] >= cfg.candidates.min_ha) & (
        near["visible_ha"] >= cfg.candidates.min_ha
    )
    listed = run.judged_list()
    if listed is not None:
        near["judged"] &= near["cand_id"].isin(listed.get(window.window_id, set()))
    near["clipped"] = near["visible_ha"] < 0.98 * near["area_ha"]
    # A `model` candidate is a place to ask about, not evidence. Where it is
    # not judged it leaves the labels as they would be without the model's
    # map: no unlabelled patch, no ring. Otherwise the stable forest that
    # the model flags on an off-season image, which is the ground most
    # wanted as background, would all be left out.
    kept = (near["source"] != "model") | near["judged"]
    if keep_model:
        kept |= near["cand_id"].isin(keep_model)
    near = near[kept].reset_index(drop=True)
    return WindowParts(unit, window, near, stack)


def _save_requests(folder: Path, requests: list[Request], name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for q in requests:
        files = []
        for i, img in enumerate(q.images):
            file = f"{q.cand_id}_{q.kind[0]}{i}.jpg"
            (folder / file).write_bytes(img)
            files.append(file)
        lines.append(
            json.dumps(
                {
                    "cand_id": q.cand_id,
                    "kind": q.kind,
                    "prompt": q.prompt,
                    "images": files,
                    "dates": q.dates,
                    "view": [*q.view.bounds, q.view.px],
                    "extra": q.extra,
                }
            )
        )
    (folder / name).write_text("\n".join(lines) + ("\n" if lines else ""))


def request_index(folder: Path, name: str = "requests.jsonl") -> list[dict[str, Any]]:
    """The requests of a window as written, without reading their images."""
    path = folder / name
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def load_requests(
    folder: Path, name: str = "requests.jsonl", only: set[str] | None = None
) -> list[Request]:
    """Requests written by :func:`render_window`, with their image bytes.

    Args:
        folder: ``requests/<window_id>`` of a label run.
        name: ``requests.jsonl`` or ``polygons.jsonl``.
        only: Candidate IDs to read. Default: every request.
    """
    out = []
    for rec in request_index(folder, name):
        if only is not None and rec["cand_id"] not in only:
            continue
        *bounds, px = rec["view"]
        out.append(
            Request(
                rec["cand_id"],
                rec["kind"],
                rec["prompt"],
                [(folder / f).read_bytes() for f in rec["images"]],
                rec["dates"],
                View(tuple(bounds), int(px)),
                rec.get("extra", {}),
            )
        )
    return out


def render_window(
    run: LabelRun,
    row: Any,
    *,
    kind: str = "verdict",
    source: str | None = None,
    data_root: Path | None = None,
) -> int:
    """Fetch a window's imagery and write its requests. Returns their number.

    ``kind="verdict"`` writes one request per judged candidate
    (``requests.jsonl``). ``kind="polygon"`` reads the answers so far and
    writes a polygon request for every accepted candidate whose outline the
    models doubt (``polygons.jsonl``).
    """
    unit = run.unit(str(row.unit))
    window = run.window(row)
    meta = build_stack(
        unit,
        window,
        run.root / "stacks" / window.window_id,
        collar_px=run.cfg.chips.collar_px,
        source=source,
        data_root=data_root,
    )
    if meta["failed"]:
        logger.warning(
            "%s: years without imagery: %s", window.window_id, meta["failed"]
        )
    parts = window_parts(run, row)
    if parts is None or parts.stack is None:
        return 0
    stack_folder = run.root / "stacks" / window.window_id
    if not (stack_folder / CELL_NDVI_FILE).exists():
        write_cell_ndvi(parts.unit, parts.stack, stack_folder)
    folder = run.root / "requests" / window.window_id
    if kind == "verdict":
        requests = J.verdict_requests(
            parts.unit, parts.stack, parts.candidates, run.cfg
        )
        _save_requests(folder, requests, "requests.jsonl")
    elif kind == "polygon":
        verdicts = J.verdicts_of(
            J.read_records(run.answers),
            window.window_id,
            context=context_of(parts.unit.unit),
        )
        routed = J.route_candidates(
            parts.unit, parts.candidates, verdicts, run.models, run.cfg
        )
        requests = J.polygon_requests(
            parts.unit, parts.stack, parts.candidates, routed, run.cfg
        )
        _save_requests(folder, requests, "polygons.jsonl")
    else:
        raise ValueError(f"Unknown request kind {kind!r}")
    return len(requests)


@dataclass
class BuiltWindow:
    """Labels of a window with what led to them."""

    parts: WindowParts
    judged: list[JudgedCandidate]
    labels: WindowLabels
    verdicts: dict[str, dict]


def stack_complete(run: LabelRun, row: Any) -> bool:
    """True when the rendered stack of a window holds every year of its unit.

    A window whose stack lacks a year cannot be judged or labelled, because
    the cell layers and the verdict states are indexed by the unit's years.
    """
    meta = run.root / "stacks" / str(row.window_id) / "meta.json"
    if not meta.exists():
        return False
    years = sorted(int(y) for y in json.loads(meta.read_text())["years"])
    return years == list(run.unit(str(row.unit)).years)


def window_dates(run: LabelRun, window_id: str) -> list[str] | None:
    """Acquisition dates recorded when a window was rendered, or None."""
    meta = run.root / "stacks" / window_id / "meta.json"
    if not meta.exists():
        return None
    years = json.loads(meta.read_text())["years"]
    return [years[y]["date"] for y in sorted(years, key=int)]


def window_cell_ndvi(run: LabelRun, parts: WindowParts) -> CellNdvi | None:
    """Cell NDVI of a window: the stored file, else from the stack if loaded."""
    stored = load_cell_ndvi(run.root / "stacks" / parts.window.window_id)
    if stored is not None:
        return stored
    if parts.stack is not None:
        return unit_cell_ndvi(parts.unit.grid, parts.stack)
    return None


def build_window(
    run: LabelRun, row: Any, records: list[dict[str, Any]], *, with_stack: bool = True
) -> BuiltWindow | None:
    """Route the answers of a window and build its label rasters.

    In a run that judges each candidate in one window only (``judged.csv``)
    a window also uses the verdicts and polygons that another window asked
    for, for every candidate it holds. Windows overlap, and a chip in two
    windows takes its labels from the first, so without this a verdict
    asked through the second window would be lost on the shared ground.
    """
    shared = run.judged_list() is not None
    answered: set[str] = set()
    if shared:
        answered = {
            rec["cand_id"]
            for rec in records
            if rec["kind"] == "verdict" and not rec.get("error")
        }
    parts = window_parts(run, row, with_stack=with_stack, keep_model=answered)
    if parts is None:
        return None
    wid = parts.window.window_id
    borrow = set(parts.candidates["cand_id"]) & answered if shared else None
    verdicts = J.verdicts_of(
        records, wid, borrow=borrow, context=context_of(parts.unit.unit)
    )
    if shared:
        cands = parts.candidates
        lent = cands["cand_id"].isin(verdicts) & (
            cands["area_ha"] >= run.cfg.candidates.min_ha
        )
        cands["judged"] = cands["judged"] | lent
    routed = J.route_candidates(
        parts.unit, parts.candidates, verdicts, run.models, run.cfg
    )
    judged = J.judged_candidates(
        parts.unit, parts.candidates, routed, records, wid, run.cfg, any_window=shared
    )
    dates = None
    if parts.stack is None:
        dates = window_dates(run, wid)
        if dates is not None and len(dates) != len(parts.unit.years):
            # Rendered, and a year had no imagery. With the imagery such a
            # window is left out (window_parts), so it is left out here too.
            logger.warning(
                "%s: its stack holds %d of the unit's %d years, skipped",
                wid,
                len(dates),
                len(parts.unit.years),
            )
            return None
        dates = dates or [parts.unit.dates[y] for y in parts.unit.years]
    perimeters = run.fire_perimeters()
    if perimeters is not None:
        from csdv_core.label.fire import settle_fire_agent

        image_dates = list(parts.stack.dates) if parts.stack is not None else dates
        for cand in judged:
            cand.routed = settle_fire_agent(
                cand.routed, cand.geometry, parts.unit.epsg, image_dates, perimeters
            )
    causes = run.cause_overrides()
    if causes:
        from csdv_core.label.cause import apply_cause_override

        for cand in judged:
            if cand.cand_id in causes:
                cand.routed = apply_cause_override(cand.routed, causes[cand.cand_id])
    cell_ndvi = None
    if run.cfg.rules.never_green_ndvi is not None:
        cell_ndvi = window_cell_ndvi(run, parts)
        if cell_ndvi is None:
            logger.warning(
                "%s: no cell NDVI, so the never-green rule is not applied", wid
            )
    labels = window_labels(
        parts.unit,
        parts.window,
        parts.stack,
        judged,
        run.cfg,
        dates=dates,
        cell_ndvi=cell_ndvi,
    )
    return BuiltWindow(parts, judged, labels, verdicts)
