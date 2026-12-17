"""csdv_core.dating.run: the steps that date the patches of a block.

Three steps, so that only one of them needs the internet:

  fetch     reads the public scenes of a unit and keeps one number per place,
            date and index (``<store>/<layer>/<unit>/``, about 10 MB a unit)
  compute   dates the unit's patches from those numbers
            (``<runs>/<run id>/parts/<unit>.parquet``)
  collect   joins the units to one table beside the patch layer,
            ``dates.parquet``, with a summary

Dates of other settings need ``compute`` only. The patch layer itself is never
changed: a reader joins the table on ``patch_id``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from csdv_core.config import load_dating

logger = logging.getLogger(__name__)

__all__ = [
    "DatingSpec",
    "collect_step",
    "compute_step",
    "fetch_step",
    "pending_units",
    "run_id_of",
    "sensor_of",
]

#: Modules whose text decides what is fetched, and what the dates are.
FETCH_SOURCES = ("dating/places.py", "dating/scenes.py")
MODEL_SOURCES = ("dating/model.py", "dating/run.py")
EPOCH = np.datetime64("1970-01-01", "D")
#: The two windows that are kept for every patch, dated or not.
_WINDOWS = {
    "sign_lo": "first_sign_lo",
    "sign_hi": "first_sign_hi",
    "lo": "main_lo",
    "hi": "main_hi",
}
SOURCE_NAMES = {"s2": "sentinel-2", "landsat": "landsat"}


@dataclass(frozen=True)
class DatingSpec:
    """A block's patch layer and where its dates are made.

    Attributes:
        layer_path: The block's ``patches.gpkg``.
        store: Folder of the numbers per place and date.
        runs_root: Folder of the run folders.
        forest: Path of a unit's ``forest.tif``, with ``{unit}`` in it.
    """

    layer_path: Path
    store: Path
    runs_root: Path
    forest: str = ""

    @cached_property
    def layer(self) -> str:
        """Name of the layer, ``<block>__<model>``, as in the recovery tables."""
        import pyogrio

        first = pyogrio.read_dataframe(
            self.layer_path, read_geometry=False, columns=["model"], max_features=1
        )
        block = self.layer_path.parent.name.split("__")[0]
        return f"{block}__{first['model'].iloc[0]}"

    def unit_dir(self, unit: str) -> Path:
        """Folder of a unit in the store."""
        return self.store / self.layer / unit

    def forest_path(self, unit: str) -> Path:
        """The unit's forest raster."""
        if "{unit}" not in self.forest:
            raise ValueError("The forest path needs {unit} in it")
        return Path(self.forest.format(unit=unit))


def _digest(*parts: Any) -> str:
    """Eight characters that name settings and the text of modules."""
    return hashlib.sha1(
        json.dumps(parts, sort_keys=True, default=str).encode()
    ).hexdigest()[:8]


def _source_text(files: tuple[str, ...]) -> list[str]:
    from importlib import resources

    root = resources.files("csdv_core")
    return [root.joinpath(f).read_text() for f in files]


def fetch_key() -> str:
    """Key of what is fetched: settings and code of places and scenes."""
    cfg = load_dating().model_dump(mode="json")
    used = {k: cfg[k] for k in ("sensors", "s2_from", "places", "scene")}
    years = {k: cfg["fetch"][k] for k in ("years_before", "years_after", "min_clear")}
    return _digest(used, years, _source_text(FETCH_SOURCES))


def run_id_of(spec: DatingSpec, sensor: str | None = None) -> str:
    """Name of a run: the layer and the key of the settings and the code."""
    cfg = load_dating().model_dump(mode="json")
    key = _digest(fetch_key(), cfg["model"], sensor, _source_text(MODEL_SOURCES))
    return f"{spec.layer}__{key}"


def sensor_of(date_a: str) -> str:
    """The sensor that dates an interval, by its first flight."""
    return "s2" if date.fromisoformat(date_a) >= load_dating().s2_from else "landsat"


def _units(spec: DatingSpec) -> Any:
    """Units of the layer with their number of patches."""
    import pyogrio

    frame = pyogrio.read_dataframe(
        spec.layer_path, read_geometry=False, columns=["unit"]
    )
    return frame.groupby("unit").size().rename("patches").reset_index()


def pending_units(spec: DatingSpec, run_id: str) -> Any:
    """Units of the layer, with whether they are fetched and dated."""
    frame, key = _units(spec), fetch_key()
    frame["fetched"] = [_is_fetched(spec, u, key) for u in frame["unit"]]
    status = spec.runs_root / run_id / "status"
    frame["done"] = [(status / f"{u}.json").is_file() for u in frame["unit"]]
    return frame


def _is_fetched(spec: DatingSpec, unit: str, key: str) -> bool:
    path = spec.unit_dir(unit) / "fetch.json"
    return path.is_file() and json.loads(path.read_text())["key"] == key


def _write_json(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(record, indent=1, default=str))
    part.replace(path)


def _spans(
    places: Any, sensors: tuple[str, ...] | None
) -> dict[str, tuple[date, date]]:
    """First and last day that each sensor has to cover."""
    cfg, spans = load_dating().fetch, {}
    before = timedelta(days=365.25 * cfg.years_before)
    after = timedelta(days=365.25 * cfg.years_after)
    wanted = places["date_a"].map(sensor_of)
    for sensor in sensors or sorted(set(wanted)):
        rows = places if sensors else places[wanted == sensor]
        first = date.fromisoformat(rows["date_a"].min()) - before
        last = date.fromisoformat(rows["date_b"].max()) + after
        spans[sensor] = (first, min(last, date.today()))
    return spans


def fetch_step(
    spec: DatingSpec,
    unit: str,
    *,
    sensors: tuple[str, ...] | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """Read the scenes of a unit and keep one number per place and date.

    A year that is on disk is not read again, so a step that broke off goes on
    where it stopped.

    Args:
        spec: The block.
        unit: Unit ID.
        sensors: Read these for every interval. Default: the sensor that each
            interval needs (:func:`sensor_of`).
        workers: Files read at once.

    Returns:
        The record written to ``fetch.json``.
    """
    import pandas as pd

    from csdv_core.dating import places as pl
    from csdv_core.dating.scenes import scene_table, search_days

    start, key, home = time.perf_counter(), fetch_key(), spec.unit_dir(unit)
    home.mkdir(parents=True, exist_ok=True)
    marker = home / "key.txt"
    if marker.is_file() and marker.read_text() != key:
        for old in (*home.glob("values_*.parquet"), *home.glob("days_*.parquet")):
            old.unlink()  # made with other places or settings
        (home / "fetch.json").unlink(missing_ok=True)
    marker.write_text(key)
    grid = pl.make_grid(spec.forest_path(unit))
    every = pl.load_patches(spec.layer_path, grid)
    own = every[every["unit"] == unit]
    if own.empty:
        raise ValueError(f"No patch of {unit} in {spec.layer_path}")
    forest = pl.stable_forest(spec.forest_path(unit), every, grid)
    places = pd.concat([own, pl.control_places(own, forest, grid)], ignore_index=True)
    matrices = pl.place_matrices(places.geometry, forest, grid)
    places.drop(columns="geometry").to_parquet(home / "places.parquet", index=False)
    spans, days_read, unreadable = _spans(places, sensors), 0, 0
    for sensor, (first, last) in spans.items():
        for year in range(first.year, last.year + 1):
            path = home / f"values_{sensor}_{year}.parquet"
            notes_path = home / f"days_{sensor}_{year}.parquet"
            if path.is_file() and notes_path.is_file():
                continue
            lo, hi = max(first, date(year, 1, 1)), min(last, date(year, 12, 31))
            if hi < load_dating().sensors[sensor].first:
                continue
            days = search_days(sensor, grid.lonlat(), lo, hi)
            values, notes = scene_table(days, grid, matrices, forest, workers)
            notes.to_parquet(notes_path, index=False)
            part = path.with_suffix(".part")
            values.to_parquet(part, index=False)
            part.replace(path)
            days_read += len(days)
            unreadable += int(notes["unreadable"].sum())
            logger.info(
                "%s %s %d: %d days, %d values",
                unit,
                sensor,
                year,
                len(days),
                len(values),
            )
    record = {
        "key": key,
        "unit": unit,
        "patches": len(own),
        "controls": len(places) - len(own),
        "spans": {k: [str(v) for v in s] for k, s in spans.items()},
        "days_read": days_read,
        "days_unreadable": unreadable,
        "seconds": round(time.perf_counter() - start, 1),
        "disk_mb": round(
            sum(p.stat().st_size for p in home.glob("*.parquet")) / 1e6, 1
        ),
    }
    _write_json(home / "fetch.json", record)
    return record


def _to_days(values: Any) -> np.ndarray:
    """Days since 1970."""
    return np.asarray(values, "datetime64[D]").astype("int64").astype(float)


def _to_dates(values: Any) -> np.ndarray:
    """Dates from days since 1970, NaT where none."""
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    out = np.full(len(v), np.datetime64("NaT"), "datetime64[D]")
    out[ok] = EPOCH + np.round(v[ok]).astype("int64").astype("timedelta64[D]")
    return out


def load_series(
    home: Path, sensor: str, n_places: int
) -> tuple[np.ndarray, dict, np.ndarray]:
    """Days, one array per index (places by dates) and the forest's NDVI."""
    import pandas as pd

    from csdv_core.dating.scenes import INDICES

    notes = [pd.read_parquet(p) for p in sorted(home.glob(f"days_{sensor}_*.parquet"))]
    if not notes:
        raise FileNotFoundError(
            f"No {sensor} scenes in {home}. Give the fetch step first"
        )
    notes = pd.concat(notes, ignore_index=True)
    notes = notes[notes["places"] > 0].sort_values("date")
    values = pd.concat(
        [pd.read_parquet(p) for p in sorted(home.glob(f"values_{sensor}_*.parquet"))],
        ignore_index=True,
    )
    t = _to_days(notes["date"])
    col = np.searchsorted(t, _to_days(values["date"]))
    out = {}
    for name in INDICES:
        wide = np.full((n_places, len(t)), np.nan, "float32")
        wide[values["place"].to_numpy(int), col] = values[name].to_numpy("float32")
        out[name] = wide
    return t, out, notes["forest_ndvi"].to_numpy(float)


def compute_step(
    spec: DatingSpec, unit: str, *, sensor: str | None = None, overwrite: bool = False
) -> dict[str, Any]:
    """Date the patches of a unit from the numbers on disk.

    Half of the controls tell how noisy each scene is. The other half are dated
    like patches, and the share of them that gets a date is in the record.

    Args:
        spec: The block.
        unit: Unit ID.
        sensor: Use this sensor for every interval. Default: :func:`sensor_of`.
        overwrite: Date again when the unit is done.

    Returns:
        The record written to ``status/<unit>.json``.
    """
    import pandas as pd

    from csdv_core.dating.model import date_patch, scene_noise, season_scale

    run_id = run_id_of(spec, sensor)
    run_dir, home = spec.runs_root / run_id, spec.unit_dir(unit)
    status_path = run_dir / "status" / f"{unit}.json"
    if status_path.is_file() and not overwrite:
        return json.loads(status_path.read_text())
    if not _is_fetched(spec, unit, fetch_key()):
        raise FileNotFoundError(f"{unit} is not fetched with these settings ({home})")
    start, model = time.perf_counter(), load_dating().model
    places = pd.read_parquet(home / "places.parquet")
    control = places["patch_id"].str.startswith("control_").to_numpy()
    learn = control & (np.cumsum(control) % 2 == 1)
    use = np.array([sensor or sensor_of(d) for d in places["date_a"]])
    a, b = _to_days(places["date_a"]), _to_days(places["date_b"])
    answers: dict[int, Any] = {}
    for name in sorted(set(use[~learn])):
        t, series, forest_ndvi = load_series(home, name, len(places))
        noise = {k: scene_noise(v[learn]) for k, v in series.items()}
        season = season_scale(forest_ndvi, t)
        for i in np.flatnonzero((use == name) & ~learn):
            mine = {k: v[i] for k, v in series.items()}
            answers[i] = date_patch(t, mine, noise, a[i], b[i], season, model)
    frame = _table(places, use, answers, a, b)
    frame["layer"], frame["run_id"] = spec.layer, run_id
    is_test = frame["patch_id"].str.startswith("control_")
    columns = [c.name for c in load_dating().columns]
    (run_dir / "parts").mkdir(parents=True, exist_ok=True)
    (run_dir / "controls").mkdir(exist_ok=True)
    frame.loc[~is_test, columns].to_parquet(
        run_dir / "parts" / f"{unit}.parquet", index=False
    )
    frame.loc[is_test, columns].to_parquet(
        run_dir / "controls" / f"{unit}.parquet", index=False
    )
    real = frame[~is_test]
    record = {
        "unit": unit,
        "run_id": run_id,
        "patches": len(real),
        "status": real["date_status"].value_counts().to_dict(),
        "controls": int(is_test.sum()),
        "controls_dated": int((frame.loc[is_test, "date_status"] == "dated").sum()),
        "seconds": round(time.perf_counter() - start, 1),
        "ended": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _write_json(status_path, record)
    return record


def _strength(answer: Any) -> str | None:
    """``strong`` or ``weak`` evidence for a date, None without a date."""
    model = load_dating().model
    if answer.status != "dated":
        return None
    strong = (
        answer.evidence >= model.strong_evidence
        and answer.peak_share >= model.strong_peak
    )
    return "strong" if strong else "weak"


def _table(
    places: Any, use: np.ndarray, answers: dict[int, Any], a: np.ndarray, b: np.ndarray
) -> Any:
    """The answers as rows of ``dates.parquet``."""
    import pandas as pd

    rows = sorted(answers)
    got = [answers[i] for i in rows]
    dated = np.array([g.status == "dated" for g in got], bool)

    def pick(name: str) -> np.ndarray:
        return np.array([getattr(g, name) for g in got], float)

    lo = np.where(dated, pick("lo"), a[rows])
    hi = np.where(dated, pick("hi"), b[rows])
    source = np.array([SOURCE_NAMES[use[i]] for i in rows], object)
    out = places.loc[rows, ["patch_id", "unit"]].reset_index(drop=True)
    for name, v in (
        ("date_a", a[rows]),
        ("date_b", b[rows]),
        ("date_lo", lo),
        ("date_hi", hi),
    ):
        out[name] = _to_dates(v)
    out["date_best"] = _to_dates(np.where(dated, pick("best"), np.nan))
    for name, column in _WINDOWS.items():
        out[column] = _to_dates(pick(name))
    out["date_status"] = [g.status for g in got]
    out["date_source"] = np.where(dated, source, "naip_interval")
    out["date_strength"] = [_strength(g) for g in got]
    out["window_days"] = np.round(hi - lo).astype("int32")
    for name in ("evidence", "peak_share", "later_diff", "slide"):
        out[name] = pick(name).astype("float32")
    for name in ("ndvi", "nbr"):
        out[f"drop_{name}"] = np.array(
            [g.drop.get(name, np.nan) for g in got], "float32"
        )
    for name in ("n_before", "n_inside", "n_after"):
        out[name] = np.array([getattr(g, name) for g in got], "int32")
    for name in (
        "date_a",
        "date_b",
        "date_lo",
        "date_hi",
        "date_best",
        *_WINDOWS.values(),
    ):
        out[name] = pd.to_datetime(out[name]).dt.date
    return out


def collect_step(
    spec: DatingSpec, run_id: str, *, partial: bool = False
) -> dict[str, Any]:
    """Join the units of a run to ``dates.parquet`` beside the patch layer.

    Args:
        spec: The block.
        run_id: The run.
        partial: Write the table although units are missing.

    Returns:
        The record written to ``dates.json``: counts, window widths, the share
        of controls with a date, hours, and the units that are missing.
    """
    import pandas as pd

    run_dir = spec.runs_root / run_id
    units = pending_units(spec, run_id)
    done = units.loc[units["done"], "unit"].tolist()
    missing = units.loc[~units["done"], "unit"].tolist()
    if not done:
        raise FileNotFoundError(f"No unit of {run_id} is dated in {run_dir}")
    dates = pd.concat(
        [pd.read_parquet(run_dir / "parts" / f"{u}.parquet") for u in done],
        ignore_index=True,
    )
    if dates["patch_id"].duplicated().any():
        raise ValueError("A patch was dated twice")
    notes = [json.loads((run_dir / "status" / f"{u}.json").read_text()) for u in done]
    fetched = [
        json.loads((spec.unit_dir(u) / "fetch.json").read_text())
        for u in done
        if (spec.unit_dir(u) / "fetch.json").is_file()
    ]
    dated = dates[dates["date_status"] == "dated"]
    record = {
        "run_id": run_id,
        "units": len(done),
        "units_missing": missing,
        "patches": len(dates),
        "status": dates["date_status"].value_counts().to_dict(),
        "source": dates["date_source"].value_counts().to_dict(),
        "strength": dates["date_strength"].value_counts().to_dict(),
        "median_window_days": (
            float(dated["window_days"].median()) if len(dated) else None
        ),
        "controls": sum(n["controls"] for n in notes),
        "controls_dated": sum(n["controls_dated"] for n in notes),
        "fetch_hours": round(sum(f["seconds"] for f in fetched) / 3600, 2),
        "compute_hours": round(sum(n["seconds"] for n in notes) / 3600, 2),
        "settings": load_dating().model_dump(mode="json", exclude={"columns"}),
        "made": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _write_json(run_dir / "dates.json", record)
    dates.to_parquet(run_dir / "dates.parquet", index=False)
    if not missing or partial:
        home = spec.layer_path.parent
        dates.to_parquet(home / "dates.parquet", index=False)
        _write_json(home / "dates.json", record)
    return record
