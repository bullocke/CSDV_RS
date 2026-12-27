"""A repair of a small made-up label run, without internet."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from affine import Affine

from csdv_core.config import load_label
from csdv_core.label import repair as r
from csdv_core.label import repair_run as rr
from csdv_core.label.rules import IGNORE, Reason

CFG = load_label()
PX = 128  # pixels per chip side, 76.8 m
SIDE = PX * 0.6
DATES = ["2012-07-01", "2015-07-01", "2018-07-01"]
CHIPS = {"c0": ("W1", 0, 0), "c1": ("W1", 1, 0), "c2": ("W2", 0, 5), "c3": ("W3", 0, 9)}


def _ground(seed: int) -> dict[str, np.ndarray]:
    """Two chips side by side: a clearing across both, labelled in the first."""
    rng = np.random.default_rng(seed)
    shape = (PX, 2 * PX)
    naip = np.empty((3, 4, *shape))
    naip[:] = np.array([60, 80, 60, 170])[None, :, None, None]
    lost = (slice(30, 110), slice(70, 190))
    naip[2][:, lost[0], lost[1]] = np.array([170, 150, 120, 180])[:, None, None]
    naip += rng.normal(0, 8, naip.shape)
    heights = np.full((3, *shape), 18.0) + rng.normal(0, 1, (3, *shape))
    heights[2][lost] = 0.5
    reason = np.full((2, *shape), Reason.STABLE_FOREST, "uint8")
    reason[1] = Reason.MARGIN
    reason[1, :, :50] = Reason.STABLE_FOREST
    reason[1, 30:110, 70:128] = Reason.ACCEPTED_PARTIAL
    agent = np.full((2, *shape), IGNORE, "uint8")
    agent[1, 30:110, 70:128] = 3
    change = np.full((2, *shape), IGNORE, "uint8")
    change[reason == Reason.STABLE_FOREST] = 0
    change[reason == Reason.ACCEPTED_PARTIAL] = 1
    naip = np.clip(naip, 1, 255).astype("uint8").reshape(12, *shape)
    aux = np.zeros((5, *shape), "uint8")
    return dict(
        naip=naip, change=change, agent=agent, reason=reason, aux=aux, heights=heights
    )


@pytest.fixture()
def run(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A label run with two windows of loss and one without, its heights and samples."""
    label, store = tmp_path / "old", tmp_path / "heights"
    (label / "chips").mkdir(parents=True)
    store.mkdir()
    ground = _ground(1)
    rows = []
    for chip, (window, ix, iy) in CHIPS.items():
        part = slice(0, PX) if chip != "c1" else slice(PX, 2 * PX)
        data = {k: v[..., part].copy() for k, v in ground.items()}
        if chip == "c3":
            data["change"][:] = 0
            data["reason"][:] = Reason.STABLE_FOREST
        w, s = ix * SIDE, iy * SIDE
        for name in rr.PARTS:
            with rasterio.open(
                label / "chips" / f"{chip}_{name}.tif",
                "w",
                driver="GTiff",
                height=PX,
                width=PX,
                count=len(data[name]),
                dtype="uint8",
                crs="EPSG:26917",
                transform=Affine(0.6, 0, w, 0, -0.6, s + SIDE),
            ) as dst:
                dst.write(data[name])
                dst.descriptions = tuple(f"{name}{i}" for i in range(len(data[name])))
        change = data["change"]
        rows.append(
            {
                "chip_id": chip,
                "window_id": window,
                "unit": "u" + window[-1],
                "epsg": 26917,
                "bounds": json.dumps([w, s, w + SIDE, s + SIDE]),
                "dates": json.dumps(DATES),
                "background": json.dumps((change == 0).sum(axis=(1, 2)).tolist()),
                "partial": json.dumps((change == 1).sum(axis=(1, 2)).tolist()),
                "full": json.dumps([0, 0]),
                "ignore_share": float((change == IGNORE).mean()),
            }
        )
        if window == "W1" and chip == "c0" or window == "W2":
            tall = ground["heights"][1:, :, : 2 * PX if window == "W1" else PX]
            cm = (np.clip(tall, 0, None) * 100).astype("uint16")
            np.savez(store / f"{window}.npz", cm=cm, dates=np.array(DATES[1:]))
    pd.DataFrame(rows).to_parquet(label / "chips" / "chips.parquet", index=False)
    (label / "sites.csv").write_text("unit,role\nu1,train\n")
    x, y, place = [], [], []
    for k in range(5):
        g = _ground(k)
        scene = r.build_scene(
            g["naip"].reshape(3, 4, PX, 2 * PX)[1:],
            g["heights"][1:],
            g["change"][1],
            g["reason"][1],
            CFG.repair,
        )
        a, b = r.sample_scene(scene, k)
        x.append(a)
        y.append(b)
        place += [f"p{k}"] * len(b)
    samples = tmp_path / "samples.npz"
    np.savez(
        samples,
        x=np.concatenate(x),
        y=np.concatenate(y),
        place=np.array(place),
        unit=np.array(place),
    )
    return label, store, samples


def _bytes(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted((folder / "chips").iterdir())}


def _band(folder: Path, chip: str, part: str, band: int = 2) -> np.ndarray:
    with rasterio.open(folder / "chips" / f"{chip}_{part}.tif") as src:
        return src.read(band)


def test_jobs_name_windows_with_loss(run: tuple[Path, Path, Path]) -> None:
    table = rr.read_table(run[0])
    todo, held = rr.jobs(table, CFG, hold=["W2"])
    assert held == 1
    (job,) = todo
    assert (job.window_id, job.intervals, job.chips) == ("W1", (1,), ("c0", "c1"))
    assert job.needed == DATES[1:]
    assert job.shape == (PX, 2 * PX)


def test_repair_writes_a_new_run(run: tuple[Path, Path, Path], tmp_path: Path) -> None:
    label, store, samples = run
    before = _bytes(label)
    out = tmp_path / "new"
    done = rr.repair_run(label, out, store, samples, CFG, hold=["W2"])
    assert _bytes(label) == before
    assert (done.windows, done.held, done.intervals) == (1, 1, 1)
    assert done.chips_changed == 2 and done.chips_linked == 2

    # The clearing goes on in the second chip, with the cause of the first.
    added = _band(out, "c1", "reason") == Reason.REPAIR_ADDED_PARTIAL
    assert added[40:100, 10:50].mean() > 0.9
    assert set(np.unique(_band(out, "c1", "agent")[added])) == {3}
    assert (_band(out, "c1", "change")[added] == 1).all()
    # The first interval and the held window are as they were.
    assert (_band(out, "c1", "reason", 1) == _band(label, "c1", "reason", 1)).all()
    after = _bytes(out)
    assert after["c2_reason.tif"] == before["c2_reason.tif"]
    assert after["c1_naip.tif"] == before["c1_naip.tif"]
    with rasterio.open(out / "chips" / "c1_change.tif") as src:
        assert src.descriptions == ("change0", "change1")

    table = pd.read_parquet(out / "chips" / "chips.parquet").set_index("chip_id")
    lost = int((_band(out, "c1", "change") == 1).sum())
    assert json.loads(table.partial["c1"])[1] == lost
    assert table.partial["c2"] == json.dumps([0, int(80 * 58)])
    notes = pd.read_csv(out / "repair.csv")
    assert notes.loss_after_ha[0] > 1.5 * notes.loss_before_ha[0]
    assert (out / "sites.csv").exists()
    # The same again changes nothing, other inputs are refused.
    again = rr.repair_run(label, out, store, samples, CFG, hold=["W2"])
    assert again == done and _bytes(out) == after
    with pytest.raises(FileExistsError, match="another hold"):
        rr.repair_run(label, out, store, samples, CFG)
    with pytest.raises(ValueError, match="folder of their own"):
        rr.repair_run(label, label, store, samples, CFG)


def test_stopped_run_does_not_go_on_with_other_inputs(
    run: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    label, _, samples = run
    known = rr.run_inputs(label, samples, CFG, ["b", "a"])
    assert known == rr.run_inputs(label, samples, CFG, ["a", "b", "a"])
    out = tmp_path / "new"
    rr._check_inputs(out, known)
    rr._check_inputs(out, known)
    other = CFG.model_copy(deep=True)
    other.repair.new_from = 0.9
    with pytest.raises(FileExistsError, match="another settings"):
        rr._check_inputs(out, rr.run_inputs(label, samples, other, ["a", "b"]))
    # A folder from before the inputs were written is not taken over.
    (out / "repair_inputs.json").unlink()
    (out / "repair_windows").mkdir()
    with pytest.raises(FileExistsError, match="unknown inputs"):
        rr._check_inputs(out, known)


def _corner(label: Path, store: Path) -> pd.DataFrame:
    """Chips c0, c1 and c3 in window W1, and c2 of W2 in the fourth corner."""
    path = label / "chips" / "chips.parquet"
    table = pd.read_parquet(path).set_index("chip_id", drop=False)
    for chip, (ix, iy) in {"c3": (0, 1), "c2": (1, 1)}.items():
        w, s = ix * SIDE, iy * SIDE
        table.loc[chip, "bounds"] = json.dumps([w, s, w + SIDE, s + SIDE])
    table.loc["c3", "window_id"] = "W1"
    table.to_parquet(path, index=False)
    with np.load(store / "W1.npz") as z:
        cm = np.concatenate([np.full_like(z["cm"], 1800), z["cm"]], axis=1)
        np.savez(store / "W1.npz", cm=cm, dates=z["dates"])
    return rr.read_table(label)


def test_chips_of_other_windows_are_not_read(
    run: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    label, store, _ = run
    table = _corner(label, store)
    todo, _ = rr.jobs(table, CFG, hold=["W2"])
    (job,) = todo
    assert job.shape == (2 * PX, 2 * PX) and "c2" not in job.chips
    reader = rr._Reader(label, table)
    opened, plain, scenes = set(), rr._Reader.raster, []

    def raster(self, chip, part, bands=None):
        opened.add(chip)
        return plain(self, chip, part, bands)

    def stop(scene, *_):
        scenes.append(scene)
        return scene.seed, scene.old_calm

    monkeypatch.setattr(rr._Reader, "raster", raster)
    monkeypatch.setattr(r, "repair_interval", stop)
    rr.repair_window(job, reader, store, None, CFG)
    assert opened == {"c0", "c1", "c3"}
    corner = (slice(0, PX // 4), slice(PX // 4, None))
    assert not scenes[0].valid[corner].any() and not scenes[0].calm[corner].any()


def test_ground_dropped_in_one_interval_does_not_return_in_another(
    run: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    label, store, _ = run
    table = rr.read_table(label)
    job = next(j for j in rr.jobs(table, CFG)[0] if j.window_id == "W2")
    path = label / "chips" / "c2_reason.tif"
    with rasterio.open(path) as src:
        data = src.read()
    data[0, 90:120, 70:110] = Reason.ACCEPTED_FULL
    rr._write_like(path, path, data)
    with np.load(store / "W2.npz") as z:
        cm = np.concatenate([z["cm"][:1], z["cm"]])
    np.savez(store / "W2.npz", cm=cm, dates=np.array(DATES))
    job = rr.Job(**{**job.__dict__, "intervals": (0, 1)})
    turn = iter([False, True])

    def answer(scene, *_):
        value = next(turn)
        return np.full(scene.seed.shape, value), np.zeros(scene.seed.shape, bool)

    monkeypatch.setattr(r, "repair_interval", answer)
    _, changed = rr.repair_window(job, rr._Reader(label, table), store, None, CFG)
    first, second = changed["c2"]["reason"]
    assert (first[95:115, 75:105] == Reason.REPAIR_LOSS_DROPPED).all()
    held = second[112:118, 75:105]
    assert not np.isin(held, r.LOSS_REASONS).any()
    assert (second[10:25, 60:100] == Reason.REPAIR_ADDED_PARTIAL).all()


def test_window_whose_canopy_is_back_keeps_its_label(
    run: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    label, store, _ = run
    table = rr.read_table(label)
    table["dates"] = [[*d, "2020-07-01"] for d in table.dates]
    job = next(j for j in rr.jobs(table, CFG)[0] if j.window_id == "W2")
    assert job.needed == [*DATES[1:], "2020-07-01"]
    with np.load(store / "W2.npz") as z:
        shape = z["cm"].shape[1:]
    cm = np.stack([np.full(shape, h, "uint16") for h in (1400, 200, 1300)])
    np.savez(store / "W2.npz", cm=cm, dates=np.array(job.needed))
    cfg = CFG.model_copy(deep=True)
    cfg.repair.back_window_m2 = 1000.0
    # The made-up rasters hold two intervals, the third is not read.
    plain = rr._Reader.raster

    def raster(self, chip, part, bands=None):
        data = plain(self, chip, part, bands)
        return data if bands else np.concatenate([data, data[:1]])

    monkeypatch.setattr(rr._Reader, "raster", raster)
    monkeypatch.setattr(r, "repair_interval", lambda *_: pytest.fail("redrawn"))
    rows, changed = rr.repair_window(job, rr._Reader(label, table), store, None, cfg)
    assert rows[0]["status"] == "canopy_back" and not changed
    assert rows[0]["loss_after_ha"] == rows[0]["loss_before_ha"] > 0


def test_only_missing_dates_of_a_window_are_read(
    run: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from csdv_core.download import naip_chm

    label, store, _ = run
    table = rr.read_table(label)
    table["dates"] = [[*d, "2020-07-01"] for d in table.dates]
    job = next(j for j in rr.jobs(table, CFG)[0] if j.window_id == "W2")
    with np.load(store / "W2.npz") as z:
        before = z["cm"]
    asked = []
    items = [SimpleNamespace(date=d, href=d) for d in (*DATES, "2020-07-01")]
    monkeypatch.setattr(naip_chm, "search_chm_items", lambda box: items)

    def read(hrefs, epsg, bounds):
        asked.extend(hrefs)
        return np.full(job.shape, 700, "uint16"), None

    monkeypatch.setattr(naip_chm, "read_chm_window", read)
    assert rr.fetch_heights([job], store)["read"] == ["W2"]
    assert asked == ["2020-07-01"]
    with np.load(store / "W2.npz") as z:
        assert z["dates"].tolist() == job.needed
        assert (z["cm"][:2] == before).all() and (z["cm"][2] == 700).all()
    assert rr.fetch_heights([job], store)["kept"] == ["W2"]


def test_missing_heights_stop_the_run_and_it_goes_on(
    run: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    label, store, samples = run
    away = store / "W2.npz"
    kept = away.read_bytes()
    away.unlink()
    out = tmp_path / "new"
    with pytest.raises(RuntimeError, match="1 windows failed"):
        rr.repair_run(label, out, store, samples, CFG)
    assert not (out / "chips" / "chips.parquet").exists()
    first = (out / "repair_windows" / "W1.json").stat().st_mtime_ns
    away.write_bytes(kept)
    assert rr.repair_run(label, out, store, samples, CFG).windows == 2
    assert (out / "repair_windows" / "W1.json").stat().st_mtime_ns == first


def test_flight_without_heights_keeps_its_label(
    run: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    label, store, samples = run
    with np.load(store / "W2.npz") as z:
        cm, dates = z["cm"].copy(), z["dates"]
    cm[1] = rr.NO_HEIGHT
    np.savez(store / "W2.npz", cm=cm, dates=dates)
    out = tmp_path / "new"
    done = rr.repair_run(label, out, store, samples, CFG, hold=["W1"])
    assert done.status == {"no_heights": 1} and done.chips_changed == 0
    assert _bytes(out)["c2_change.tif"] == _bytes(label)["c2_change.tif"]


def test_fetch_takes_the_flight_and_skips_what_is_there(
    run: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from csdv_core.download import naip_chm

    items = [
        naip_chm.ChmItem("a", 2015, "2015-06-01", "a"),
        naip_chm.ChmItem("b", 2015, "2015-07-01", "b"),
        naip_chm.ChmItem("c", 2018, "2018-09-01", "c"),
    ]
    asked = []

    def read(sources, epsg, bounds):
        asked.append(sources)
        shape = (PX, round((bounds[2] - bounds[0]) / 0.6))
        return np.full(shape, 1200, "uint16"), [1]

    monkeypatch.setattr(naip_chm, "search_chm_items", lambda box: items)
    monkeypatch.setattr(naip_chm, "read_chm_window", read)
    todo, _ = rr.jobs(rr.read_table(run[0]), CFG)
    store = tmp_path / "fresh"
    done = rr.fetch_heights(todo, store, threads=1)
    assert done["read"] == ["W1", "W2"] and not done["failed"]
    assert asked[:2] == [["b"], ["c"]]
    heights = rr.read_heights(store, todo[0], (DATES[1], DATES[2]))
    assert heights.shape == (2, PX, 2 * PX) and np.allclose(heights, 12)
    assert rr.fetch_heights(todo, store, threads=1)["kept"] == ["W1", "W2"]


def test_look_draws_the_changed_chip(
    run: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    from PIL import Image

    from csdv_core.label.repair_look import choose, write_look

    label, store, samples = run
    out = tmp_path / "new"
    rr.repair_run(label, out, store, samples, CFG)
    table = write_look(label, out, tmp_path / "look", n=6).set_index("window_id")
    assert sorted(table.index) == ["W1", "W2"]
    assert table.chip_id["W1"] == "c1"
    with Image.open(tmp_path / "look" / "W1_1.jpg") as image:
        assert image.size == (2 * PX + 6, PX)

    rows = pd.DataFrame(
        {
            "status": ["redrawn"] * 9 + ["no_heights"],
            "loss_before_ha": 1.0,
            "added_ha": np.arange(10.0),
            "dropped_ha": np.arange(10.0)[::-1] / 10,
        }
    )
    picked = choose(rows, 6)
    assert (
        picked.why.tolist()
        == ["most added"] * 2 + ["most dropped"] * 2 + ["random"] * 2
    )
    assert set(picked.index[:4]) == {7, 8, 0, 1} and 9 not in picked.index
