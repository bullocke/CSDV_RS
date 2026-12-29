"""Saved split validation uses synthetic tables only. No model or raster reads."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pandas as pd
import pytest
from click.testing import CliRunner

from csdv_core.pairmodel import train
from csdv_core.pairmodel.cli import pair
from csdv_core.pairmodel.saved_split import load_saved_split


def _bytes(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def _write(chips, split):
    payload = _bytes(split)
    path = chips / hashlib.sha256(payload).hexdigest() / "manifest.json"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(payload)
    return path


@pytest.fixture
def example(tmp_path):
    sites = tmp_path / "sites.csv"
    sites.write_text("unit,role,holdout_with\na,train,\nb,test,\nc,train,b\n")
    rows = []
    layout = {}
    sides = {"a1": "train", "a2": "val", "a3": "dropped", "b1": "test", "c1": "test"}
    for i, name in enumerate(sides):
        dates = ["2013-07-01", "2015-08-01", "2017-09-01"]
        bounds = [i * 120, 0, i * 120 + 60, 60]
        info = dict(
            window="run:" + name, unit=name[0], epsg=26910, bounds=bounds, dates=dates
        )
        layout[name] = info
        rows.append(
            dict(
                chip_id=name,
                window_id=info["window"],
                unit=name[0],
                run="run",
                epsg=26910,
                bounds=json.dumps(bounds),
                dates=json.dumps(dates),
                pixels=10000,
                native_m="[1,1,1]",
                partial="[0,1000]",
                full="[0,0]",
                background="[10000,9000]",
            )
        )
    pd.DataFrame(rows).to_parquet(tmp_path / "chips.parquet", index=False)
    split = dict(
        schema="csdv-saved-split-1",
        assignments=sides,
        test_units=["b", "c"],
        layout=hashlib.sha256(_bytes(layout)).hexdigest(),
        sites_sha256=hashlib.sha256(sites.read_bytes()).hexdigest(),
    )
    return (
        train.TrainConfig(
            tmp_path, tmp_path / "out", saved_split=_write(tmp_path, split)
        ),
        split,
    )


def test_replay_across_seed_and_label_change(example):
    cfg, _ = example
    first = train.plan(cfg)
    assert first.split.test == ("b", "c")
    assert train.split_chips(first) == {
        "train": ["a1"],
        "val": ["a2"],
        "dropped": ["a3"],
    }
    assert first.train_index.k.tolist() == [0, 1]
    assert first.val_index.chip_id.tolist() == ["a2", "a2"]
    assert first.saved_split_id == cfg.saved_split.parent.name
    assert str(cfg.saved_split) == cfg.to_json()["saved_split"]
    assert "saved_split" not in replace(cfg, saved_split=None).to_json()
    path = cfg.chips_dir / "chips.parquet"
    rows = pd.read_parquet(path)
    rows.loc[0, "background"] = "[0,9000]"
    rows.iloc[::-1].to_parquet(path, index=False)
    second = train.plan(replace(cfg, seed=14, split="blocks"))
    assert train.split_chips(first) == train.split_chips(second)
    assert second.train_index.k.tolist() == [1]


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "foreign",
        "unknown",
        "reserved_train",
        "reserved_val",
        "site",
        "tie",
        "empty",
        "role",
        "test",
    ],
)
def test_bad_assignments(example, change):
    cfg, spec = example
    sides = spec["assignments"]
    if change == "missing":
        del sides["a3"]
    elif change == "foreign":
        sides["x"] = "val"
    elif change == "unknown":
        sides["a3"] = "ignore"
    elif change.startswith("reserved_"):
        sides["b1"] = change.split("_")[1]
    elif change == "site":
        spec["test_units"].remove("b")
        sides["b1"] = "train"
    elif change == "tie":
        spec["test_units"].remove("c")
        sides["c1"] = "val"
    elif change == "role":
        cfg = replace(cfg, hold_roles=("train",))
    elif change == "empty":
        sides["a2"] = "dropped"
    else:
        sides["a1"] = "test"
    with pytest.raises(ValueError):
        train.plan(replace(cfg, saved_split=_write(cfg.chips_dir, spec)))


@pytest.mark.parametrize(
    "column,value",
    [
        ("window_id", "run:other"),
        ("run", "other"),
        ("pixels", 2500),
        ("dates", '["2013-07-02","2015-08-01","2017-09-01"]'),
        ("epsg", 26911),
    ],
)
def test_wrong_layout(example, column, value):
    cfg, _ = example
    path = cfg.chips_dir / "chips.parquet"
    df = pd.read_parquet(path)
    df.loc[0, column] = value
    df.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="grid|layout"):
        train.plan(cfg)


def test_changed_sites_and_digest(example):
    cfg, _ = example
    (cfg.chips_dir / "sites.csv").write_text("unit,role\na,test\n")
    with pytest.raises(ValueError, match="Site definitions"):
        train.plan(cfg)
    cfg.saved_split.write_bytes(cfg.saved_split.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        load_saved_split(cfg.saved_split, cfg.chips_dir)
    cfg.saved_split.write_text('{"assignments":{"a1":"train","a1":"val"}}')
    with pytest.raises(ValueError, match="Duplicate"):
        load_saved_split(cfg.saved_split, cfg.chips_dir)


def test_conflicting_options(example):
    cfg, _ = example
    for options in (dict(val_units=("a",)), dict(fold=0), dict(holdout_units=("a",))):
        with pytest.raises(ValueError):
            train.plan(replace(cfg, **options))


def test_cli_preserves_file_checks(example):
    cfg, _ = example
    result = CliRunner().invoke(
        pair,
        [
            "train",
            "--dry-run",
            "--saved-split",
            str(cfg.saved_split),
            "--chips-dir",
            str(cfg.chips_dir),
        ],
    )
    assert cfg.saved_split.parent.name in result.output
    assert result.exit_code != 0 and "chip files are missing" in result.output
    assert not cfg.out_dir.exists()


def test_writer_reproduces_split_and_never_overwrites(example):
    from csdv_core.pairmodel.saved_split import save_block_split

    cfg, split = example
    planned = train.plan(cfg)
    directory = cfg.chips_dir / "splits"

    def save(sides):
        return save_block_split(directory, cfg.chips_dir, sides, planned.split.test)

    sides = planned.sides
    for invalid in [
        sides.iloc[:-1],
        pd.concat([sides, sides]),
        pd.concat([sides, pd.Series({"b1": "train"})]),
    ]:
        with pytest.raises(ValueError):
            save(invalid)
    assert not directory.exists()
    path = save(sides)
    assert path.read_bytes() == cfg.saved_split.read_bytes() == _bytes(split)
    assert save(sides.iloc[::-1]) == path
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Existing split"):
        save(sides)
    assert path.read_bytes() == b"changed"


def test_writer_rejects_conflicting_modes(example):
    cfg, _ = example
    export = replace(cfg, save_split=cfg.chips_dir / "splits")
    for mode in [replace(export, split="blocks"), replace(export, saved_split=None)]:
        with pytest.raises(ValueError, match="--save-split"):
            train.plan(mode)
    assert not export.save_split.exists()


def test_resume_requires_same_manifest_and_table(example):
    cfg, _ = example
    digest = cfg.saved_split.parent.name
    table = cfg.chips_dir / "chips.parquet"
    state = dict(
        saved_split_id=digest, chips_sha1=hashlib.sha1(table.read_bytes()).hexdigest()
    )
    train._check_saved_resume({}, None, cfg.chips_dir)
    train._check_saved_resume(state, digest, cfg.chips_dir)
    for other in [None, "different"]:
        with pytest.raises(ValueError, match="Saved split"):
            train._check_saved_resume(state, other, cfg.chips_dir)
    with pytest.raises(ValueError, match="Saved split"):
        train._check_saved_resume({}, digest, cfg.chips_dir)
    frame = pd.read_parquet(table)
    frame.loc[0, "background"] = "[0,9000]"
    frame.to_parquet(table, index=False)
    with pytest.raises(ValueError, match="Chip table"):
        train._check_saved_resume(state, digest, cfg.chips_dir)


@pytest.mark.parametrize("change", ["window", "touch"])
def test_spatial_conflicts_rejected_before_save(example, change):
    from csdv_core.pairmodel.saved_split import save_block_split

    cfg, _ = example
    plan = train.plan(cfg)
    path = cfg.chips_dir / "chips.parquet"
    rows = pd.read_parquet(path)
    if change == "window":
        rows.loc[1, "window_id"] = rows.loc[0, "window_id"]
    else:
        rows.loc[1, "bounds"] = "[60,60,120,120]"
    rows.to_parquet(path, index=False)
    target = cfg.chips_dir / "output"
    with pytest.raises(ValueError, match=change):
        save_block_split(target, cfg.chips_dir, plan.sides, plan.split.test)
    assert not target.exists()
