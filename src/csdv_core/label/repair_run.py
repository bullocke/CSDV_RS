"""csdv_core.label.repair_run: redraw the loss of a whole label run.

Inputs: a built label run (``chips/`` with its five rasters per chip and
``chips.parquet``), the public NAIP-CHM height models, and a file of samples for
the wide classifier (:func:`csdv_core.label.repair.fit_wide`).

Two steps, because compute nodes have no internet:

- :func:`fetch_heights` reads the heights of every window with loss into one
  small file per window.
- :func:`repair_run` writes a **new** label run. Chips with redrawn loss get new
  ``_change``, ``_agent`` and ``_reason`` rasters. Every other file is a link to
  the source, and the source is never changed. ``repair.csv`` lists what changed
  in every interval.

Windows on the hold list keep their labels as they are, and nothing of them is
read: a window is redrawn from the chips it owns and from no others.

The inputs of a run (source labels, samples, hold list, settings, code) are written
to ``repair_inputs.json``. A run that is given again with other inputs is refused.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import shutil
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from csdv_core.config._models import LabelConfig
from csdv_core.label import repair as R
from csdv_core.label.lattice import GSD
from csdv_core.label.rules import IGNORE, Reason, to_change

logger = logging.getLogger(__name__)

__all__ = [
    "Job",
    "RepairSummary",
    "fetch_heights",
    "jobs",
    "repair_run",
    "run_inputs",
]

NO_HEIGHT = 65535
LABEL_PARTS = ("change", "agent", "reason")
PARTS = ("naip", "aux", *LABEL_PARTS)
#: Small tables that travel with a label run, where they exist.
TABLES = (
    "sites.csv",
    "windows.csv",
    "units.csv",
    "judged.csv",
    "locations.csv",
    "config.yaml",
    "cause_overrides.csv",
)
#: Share of the labelled loss that needs photos and heights on both dates.
MIN_SEEN = 0.5


@dataclass(frozen=True)
class Job:
    """A window with loss to redraw.

    Attributes:
        window_id: Window of the label run.
        unit: Its unit.
        epsg: UTM zone.
        bounds: Extent of the chips it owns.
        dates: Dates of its chips.
        intervals: Intervals that hold enough loss, counted from 0.
        chips: The chips it owns.
    """

    window_id: str
    unit: str
    epsg: int
    bounds: tuple[float, float, float, float]
    dates: tuple[str, ...]
    intervals: tuple[int, ...]
    chips: tuple[str, ...]

    @property
    def shape(self) -> tuple[int, int]:
        w, s, e, n = self.bounds
        return round((n - s) / GSD), round((e - w) / GSD)

    @property
    def needed(self) -> list[str]:
        """Dates on either side of an interval to redraw, and the next one."""
        return sorted({d for k in self.intervals for d in self.dates[k : k + 3]})


@dataclass
class RepairSummary:
    """What a repair of a label run did."""

    source: str
    windows: int
    held: int
    intervals: int
    status: dict[str, int]
    chips_changed: int
    chips_linked: int
    hectares: dict[str, float]
    settings: dict[str, Any] = field(default_factory=dict)
    inputs: dict[str, str] = field(default_factory=dict)


def read_table(label_dir: Path) -> pd.DataFrame:
    """``chips.parquet`` with bounds, dates and counts as Python lists."""
    table = pd.read_parquet(Path(label_dir) / "chips" / "chips.parquet")
    for name in ("bounds", "dates", "partial", "full"):
        table[name] = [json.loads(v) for v in table[name]]
    return table


def jobs(
    table: pd.DataFrame, cfg: LabelConfig, hold: Iterable[str] = ()
) -> tuple[list[Job], int]:
    """Windows with loss to redraw, and how many the hold list keeps out.

    Args:
        table: From :func:`read_table`.
        cfg: Thresholds.
        hold: Window IDs to leave as they are.
    """
    hold = set(hold)
    found, held = [], 0
    for window_id, own in table.groupby("window_id", sort=True):
        dates = {tuple(d) for d in own.dates}
        if len(dates) != 1:
            raise ValueError(f"The chips of {window_id} differ in their dates")
        pixels = np.sum(
            [np.add(p, f) for p, f in zip(own.partial, own.full, strict=True)], axis=0
        )
        wanted = np.flatnonzero(pixels * GSD**2 >= cfg.repair.min_seed_m2)
        if not wanted.size:
            continue
        if window_id in hold:
            held += 1
            continue
        boxes = np.array(own.bounds.tolist())
        bounds = (*boxes[:, :2].min(axis=0), *boxes[:, 2:].max(axis=0))
        found.append(
            Job(
                window_id=str(window_id),
                unit=str(own.unit.iloc[0]),
                epsg=int(own.epsg.iloc[0]),
                bounds=tuple(round(float(v), 1) for v in bounds),
                dates=dates.pop(),
                intervals=tuple(int(k) for k in wanted),
                chips=tuple(own.chip_id),
            )
        )
    return found, held


# ---------------------------------------------------------------------------
# Heights
# ---------------------------------------------------------------------------


def _height_path(store: Path, job: Job) -> Path:
    return Path(store) / f"{job.window_id}.npz"


def _has_heights(store: Path, job: Job) -> bool:
    path = _height_path(store, job)
    if not path.is_file():
        return False
    with np.load(path) as z:
        return set(job.needed) <= set(z["dates"].tolist())


def _fetch_one(job: Job, store: Path) -> dict[str, Any]:
    from rasterio.warp import transform_bounds

    from csdv_core.download.naip_chm import read_chm_window, search_chm_items

    path = _height_path(store, job)
    box = transform_bounds(f"EPSG:{job.epsg}", "EPSG:4326", *job.bounds)
    items = search_chm_items(box)
    known = {}
    if path.is_file():
        with np.load(path) as z:
            known = dict(zip(z["dates"].tolist(), z["cm"], strict=True))
    layers, share = [], {}
    for date in job.needed:
        if date in known:
            layers.append(known[date])
            share[date] = round(float((known[date] != NO_HEIGHT).mean()), 3)
            continue
        # The model of the photo's own flight, else of the same year.
        own = [i.href for i in items if i.date == date]
        own = own or [i.href for i in items if i.date[:4] == date[:4]]
        if own:
            layer, _ = read_chm_window(own, job.epsg, job.bounds)
        else:
            layer = np.full(job.shape, NO_HEIGHT, "uint16")
        layers.append(layer)
        share[date] = round(float((layer != NO_HEIGHT).mean()), 3)
    partial = path.with_suffix(f".{os.getpid()}.tmp")
    with partial.open("wb") as handle:
        np.savez_compressed(handle, cm=np.stack(layers), dates=np.array(job.needed))
    partial.replace(path)
    return {"window_id": job.window_id, "covered": min(share.values())}


def fetch_heights(
    todo: list[Job], store: Path, *, threads: int = 8
) -> dict[str, list[str]]:
    """Read the heights of every window from the public archive.

    Dates on disk are not read again, so the step can be given again.

    Returns:
        Window IDs under ``read``, ``kept`` and ``failed``.
    """
    import rasterio

    store = Path(store)
    store.mkdir(parents=True, exist_ok=True)
    out: dict[str, list[str]] = {"read": [], "kept": [], "failed": []}
    new = []
    for job in todo:
        done = _has_heights(store, job)
        out["kept"].append(job.window_id) if done else new.append(job)

    def one(job: Job) -> tuple[str, str]:
        try:
            with rasterio.Env(GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2"):
                note = _fetch_one(job, store)
            if note["covered"] < 1:
                logger.info("%(window_id)s: heights on %(covered)s of the ground", note)
            return "read", job.window_id
        except Exception as error:  # noqa: BLE001 - one window must not stop the rest
            logger.warning("%s: %s", job.window_id, str(error)[:200])
            return "failed", job.window_id

    with ThreadPoolExecutor(threads) as pool:
        for k, (state, name) in enumerate(pool.map(one, new), 1):
            out[state].append(name)
            if k % 100 == 0:
                logger.info("%d of %d windows", k, len(new))
    return out


def read_heights(store: Path, job: Job, dates: Sequence[str]) -> np.ndarray:
    """Heights (m) of a window on some dates, NaN unknown."""
    with np.load(_height_path(store, job)) as z:
        known = z["dates"].tolist()
        raw = z["cm"][[known.index(d) for d in dates]]
    if raw.shape[1:] != job.shape:
        raise ValueError(f"The heights of {job.window_id} are of another extent")
    return np.where(raw == NO_HEIGHT, np.nan, raw / 100).astype("float32")


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------


class _Reader:
    """Chips of a label run, by the window that owns them."""

    def __init__(self, label_dir: Path, table: pd.DataFrame) -> None:
        self.chips = Path(label_dir) / "chips"
        self.bounds = dict(zip(table.chip_id, table.bounds, strict=True))

    def place(self, chip_id: str, job: Job) -> tuple[slice, slice]:
        w, s, e, n = self.bounds[chip_id]
        left, _, _, top = job.bounds
        return (
            slice(round((top - n) / GSD), round((top - s) / GSD)),
            slice(round((w - left) / GSD), round((e - left) / GSD)),
        )

    def raster(self, chip_id: str, part: str, bands: list[int] | None = None):
        import rasterio

        with rasterio.open(self.chips / f"{chip_id}_{part}.tif") as src:
            return src.read(bands)


def _years(first: str, second: str) -> float:
    days = dt.date.fromisoformat(second) - dt.date.fromisoformat(first)
    return days.days / 365.25


def _hectares(mask: np.ndarray) -> float:
    return round(float(mask.sum()) * GSD**2 / 1e4, 4)


def repair_window(
    job: Job, reader: _Reader, store: Path, wide: R.WideModel, cfg: LabelConfig
) -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    """Redraw the loss of one window.

    Returns:
        One row per interval, and the new label rasters of every changed chip.
    """
    count = len(job.dates) - 1
    old = {p: np.full((count, *job.shape), IGNORE, "uint8") for p in LABEL_PARTS}
    old["reason"][:] = Reason.UNSET
    for chip in job.chips:
        r, c = reader.place(chip, job)
        for part in LABEL_PARTS:
            old[part][:, r, c] = reader.raster(chip, part)
    new = {p: a.copy() for p, a in old.items()}
    rows = []
    for k in job.intervals:
        pair = (job.dates[k], job.dates[k + 1])
        photos = np.zeros((2, 4, *job.shape), "uint8")
        bands = [4 * k + b for b in range(1, 9)]
        for chip in job.chips:
            r, c = reader.place(chip, job)
            photos[..., r, c] = reader.raster(chip, "naip", bands).reshape(
                2, 4, r.stop - r.start, c.stop - c.start
            )
        heights = read_heights(store, job, pair)
        scene = R.build_scene(
            photos, heights, old["change"][k], old["reason"][k], cfg.repair
        )
        row = {
            "window_id": job.window_id,
            "unit": job.unit,
            "interval": k,
            "start": pair[0],
            "end": pair[1],
            "status": "redrawn",
        }
        failed = False
        if k + 2 < len(job.dates):
            third = read_heights(store, job, job.dates[k + 2 : k + 3])
            years = _years(pair[1], job.dates[k + 2])
            scene.back, failed = R.canopy_back(
                np.concatenate([heights, third]), years, cfg.repair
            )
        lost = np.isin(old["reason"][k], R.LOSS_REASONS)
        seen = scene.valid.repeat(cfg.repair.pool_px, 0).repeat(cfg.repair.pool_px, 1)
        if (seen & lost).sum() < MIN_SEEN * lost.sum():
            row["status"] = "no_heights"
        elif failed:
            row["status"] = "canopy_back"
        else:
            if scene.blind(cfg.repair):
                row["status"] = "redrawn_no_reference"
            loss, calm = R.repair_interval(scene, wide, job.unit, cfg.repair)
            # Loss of any other interval, as labelled and as redrawn so far, so
            # that ground dropped in one interval does not return in another.
            both = np.concatenate([old["reason"], new["reason"]])
            others = np.delete(both, (k, k + count), axis=0)
            new["reason"][k], new["agent"][k] = R.relabel(
                old["reason"][k],
                old["agent"][k],
                scene,
                loss,
                calm,
                cfg.repair,
                taken=np.isin(others, R.LOSS_REASONS).any(axis=0),
            )
            moved = new["reason"][k] != old["reason"][k]
            fresh = to_change(new["reason"][k], cfg.policy)
            new["change"][k] = np.where(moved, fresh, old["change"][k])
        for name, state in (("before", old), ("after", new)):
            values = state["change"][k]
            row[f"loss_{name}_ha"] = _hectares((values == 1) | (values == 2))
            row[f"background_{name}_ha"] = _hectares(values == 0)
        added = np.isin(
            new["reason"][k], (Reason.REPAIR_ADDED_FULL, Reason.REPAIR_ADDED_PARTIAL)
        )
        row["added_ha"] = _hectares(added)
        dropped = new["reason"][k] == Reason.REPAIR_LOSS_DROPPED
        row["dropped_ha"] = _hectares(dropped)
        rows.append(row)
    changed = {}
    for chip in job.chips:
        r, c = reader.place(chip, job)
        if (new["reason"][:, r, c] != old["reason"][:, r, c]).any():
            changed[chip] = {p: new[p][:, r, c] for p in LABEL_PARTS}
    return rows, changed


def _write_like(source: Path, target: Path, data: np.ndarray) -> None:
    """A raster with the layout and band names of ``source`` and other values."""
    import rasterio

    with rasterio.open(source) as src:
        profile, names = src.profile, src.descriptions
    partial = target.with_name(f".{target.name}.{os.getpid()}.tif")
    with rasterio.open(partial, "w", **profile) as dst:
        dst.write(data)
        dst.descriptions = names
    partial.replace(target)


_WORK: dict[str, Any] = {}


def _start(
    label_dir: Path, out_dir: Path, store: Path, wide: R.WideModel, cfg: LabelConfig
) -> None:
    from threadpoolctl import threadpool_limits

    # The wide classifier would otherwise take every core in every worker.
    _WORK["limits"] = threadpool_limits(cfg.repair.threads)
    table = read_table(label_dir)
    _WORK.update(
        reader=_Reader(label_dir, table),
        out=Path(out_dir),
        store=Path(store),
        wide=wide,
        cfg=cfg,
    )


def _work(job: Job) -> str:
    out, reader = _WORK["out"], _WORK["reader"]
    try:
        rows, changed = repair_window(
            job, reader, _WORK["store"], _WORK["wide"], _WORK["cfg"]
        )
    except FileNotFoundError as error:
        return f"{job.window_id}: {error}"
    counts = {}
    for chip, parts in changed.items():
        for part, data in parts.items():
            name = f"{chip}_{part}.tif"
            _write_like(reader.chips / name, out / "chips" / name, data)
        change = parts["change"]
        counts[chip] = {
            "background": json.dumps((change == 0).sum(axis=(1, 2)).tolist()),
            "partial": json.dumps((change == 1).sum(axis=(1, 2)).tolist()),
            "full": json.dumps((change == 2).sum(axis=(1, 2)).tolist()),
            "ignore_share": float((change == IGNORE).mean()),
        }
    # Written last: a window with this file is done.
    path = out / "repair_windows" / f"{job.window_id}.json"
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps({"rows": rows, "chips": counts}))
    partial.replace(path)
    return ""


def load_wide(samples: Path) -> R.WideModel:
    """Train the wide classifiers on a saved table of samples (about a minute)."""
    with np.load(samples) as z:
        return R.fit_wide(z["x"], z["y"], z["place"], z["unit"])


def run_inputs(
    label_dir: Path, samples: Path, cfg: LabelConfig, hold: Iterable[str]
) -> dict[str, str]:
    """SHA-256 of everything that decides the result of a repair.

    The source is known by its ``chips.parquet``, which holds the loss and
    background of every chip and interval.
    """

    def digest(*parts: bytes) -> str:
        return hashlib.sha256(b"\0".join(parts)).hexdigest()

    here = Path(__file__).parent
    code = [here / name for name in ("repair.py", "repair_run.py", "rules.py")]
    settings = {"repair": cfg.repair.model_dump(), "policy": cfg.policy}
    return {
        "source": digest((Path(label_dir) / "chips" / "chips.parquet").read_bytes()),
        "samples": digest(Path(samples).read_bytes()),
        "hold": digest("\n".join(sorted(set(hold))).encode()),
        "settings": digest(json.dumps(settings, sort_keys=True).encode()),
        "code": digest(*(path.read_bytes() for path in code)),
    }


def _check_inputs(out_dir: Path, inputs: dict[str, str]) -> None:
    """Write the inputs of a new run, or compare them with those of an old one."""
    path = out_dir / "repair_inputs.json"
    if path.is_file():
        known = json.loads(path.read_text())
        other = [name for name, value in inputs.items() if known.get(name) != value]
        if other:
            raise FileExistsError(
                f"{out_dir} was made from another {', '.join(other)}. "
                "Give the new repair a folder of its own"
            )
        return
    if (out_dir / "repair_windows").exists() or (out_dir / "chips").exists():
        raise FileExistsError(f"{out_dir} holds labels of unknown inputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(inputs, indent=1))


def repair_run(
    label_dir: Path,
    out_dir: Path,
    store: Path,
    samples: Path,
    cfg: LabelConfig,
    *,
    hold: Iterable[str] = (),
    workers: int = 1,
) -> RepairSummary:
    """Write a new label run with redrawn loss.

    A stopped run goes on where it was when it is given again, and a complete one
    is left as it is, if the inputs are the same.

    Args:
        label_dir: Built label run. It is only read.
        out_dir: New label run.
        store: Heights from :func:`fetch_heights`.
        samples: Samples of the wide classifier (``x``, ``y``, ``place``,
            ``unit``).
        cfg: Thresholds.
        hold: Window IDs to leave as they are.
        workers: Processes.

    Raises:
        ValueError: If ``out_dir`` is the source.
        FileExistsError: If ``out_dir`` holds labels made from other inputs.
        RuntimeError: If windows failed. Their messages are in the log.
    """
    from csdv_core.pairmodel.merge import _link

    label_dir, out_dir = Path(label_dir), Path(out_dir)
    if out_dir.resolve() == label_dir.resolve():
        raise ValueError("The repaired labels need a folder of their own")
    hold = sorted(set(hold))
    inputs = run_inputs(label_dir, Path(samples), cfg, hold)
    notes = out_dir / "repair_windows"
    _check_inputs(out_dir, inputs)
    if (out_dir / "chips" / "chips.parquet").exists():
        logger.info("%s is complete, made from the same inputs", out_dir)
        return RepairSummary(**json.loads((out_dir / "repair.json").read_text()))
    table = read_table(label_dir)
    todo, held = jobs(table, cfg, hold)
    notes.mkdir(parents=True, exist_ok=True)
    (out_dir / "chips").mkdir(exist_ok=True)
    open_jobs = [j for j in todo if not (notes / f"{j.window_id}.json").is_file()]
    # The longest first, so that no worker is left with a large window at the end.
    open_jobs.sort(key=lambda j: -len(j.intervals) * len(j.chips))
    logger.info("%d windows, %d to do, %d held", len(todo), len(open_jobs), held)
    failed = []
    if open_jobs:
        start = (label_dir, out_dir, Path(store), load_wide(samples), cfg)
        # Not forked: a process forked after OpenMP has run can hang.
        with ProcessPoolExecutor(
            workers, get_context("spawn"), initializer=_start, initargs=start
        ) as pool:
            for k, note in enumerate(pool.map(_work, open_jobs, chunksize=1), 1):
                if note:
                    logger.warning("%s", note)
                    failed.append(note)
                if k % 50 == 0:
                    logger.info("%d of %d windows", k, len(open_jobs))
    if failed:
        raise RuntimeError(f"{len(failed)} windows failed, the first: {failed[0]}")

    rows, counts = [], {}
    for job in todo:
        note = json.loads((notes / f"{job.window_id}.json").read_text())
        rows += note["rows"]
        counts.update(note["chips"])
    linked = 0
    for chip in table.chip_id:
        own = PARTS if chip not in counts else ("naip", "aux")
        for part in own:
            source = label_dir / "chips" / f"{chip}_{part}.tif"
            if source.is_file():
                _link(source, out_dir / "chips" / source.name)
        linked += chip not in counts
    for name in TABLES:
        if (label_dir / name).is_file():
            shutil.copy2(label_dir / name, out_dir / name)
    data = pd.DataFrame(rows)
    data.to_csv(out_dir / "repair.csv", index=False)
    plain = pd.read_parquet(label_dir / "chips" / "chips.parquet")
    index = plain.set_index("chip_id").index
    for name in ("background", "partial", "full", "ignore_share"):
        fresh = {chip: values[name] for chip, values in counts.items()}
        plain[name] = [fresh.get(c, v) for c, v in zip(index, plain[name], strict=True)]
    names = [c for c in data.columns if c.endswith("_ha")]
    summary = RepairSummary(
        source=str(label_dir),
        windows=len(todo),
        held=held,
        intervals=len(data),
        status=data.status.value_counts().to_dict() if len(data) else {},
        chips_changed=len(counts),
        chips_linked=linked,
        hectares={c: round(float(data[c].sum()), 1) for c in names},
        settings=cfg.repair.model_dump(),
        inputs=inputs,
    )
    (out_dir / "repair.json").write_text(json.dumps(asdict(summary), indent=1))
    # Written last: a label run with this table is complete.
    plain.to_parquet(out_dir / "chips" / "chips.parquet", index=False)
    return summary
