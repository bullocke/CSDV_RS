"""Redrawing of loss outlines, on made-up places."""

from __future__ import annotations

import numpy as np
import pytest

from csdv_core.config._models import LabelRepair
from csdv_core.label import repair as r
from csdv_core.label.rules import IGNORE, REASON_GROUPS, Reason, to_change

CFG = LabelRepair(threads=1)
SIDE = 256  # 0.6 m pixels, 64 working pixels


def _place(
    lost: tuple[slice, slice], labelled: tuple[slice, slice], side: int = SIDE
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Forest with a clearing, and a label that holds part of it."""
    rng = np.random.default_rng(0)
    photos = np.empty((2, 4, side, side))
    photos[:] = np.array([60, 80, 60, 170])[None, :, None, None]
    photos[1][:, lost[0], lost[1]] = np.array([170, 150, 120, 180])[:, None, None]
    photos += rng.normal(0, 8, photos.shape)
    heights = np.full((2, side, side), 18.0) + rng.normal(0, 1, (2, side, side))
    heights[1][lost] = 0.5
    reason = np.full((side, side), Reason.MARGIN, "uint8")
    reason[:, : side // 4] = Reason.STABLE_FOREST
    reason[labelled] = Reason.ACCEPTED_FULL
    change = np.full((side, side), IGNORE, "uint8")
    change[reason == Reason.STABLE_FOREST] = 0
    change[labelled] = 1
    return np.clip(photos, 1, 255).astype("uint8"), heights, change, reason


LOST = (slice(80, 208), slice(96, 224))
PART = (slice(80, 144), slice(96, 160))


@pytest.fixture(scope="module")
def wide() -> r.WideModel:
    """Wide classifiers from five made-up units."""
    x, y, unit = [], [], []
    for k in range(5):
        scene = r.build_scene(*_place(LOST, PART), CFG)
        a, b = r.sample_scene(scene, k)
        x.append(a)
        y.append(b)
        unit += [f"u{k}"] * len(b)
    unit = np.array(unit)
    return r.fit_wide(np.concatenate(x), np.concatenate(y), unit, unit)


def test_label_grows_to_the_whole_clearing(wide: r.WideModel) -> None:
    scene = r.build_scene(*_place(LOST, PART), CFG)
    loss, calm = r.repair_interval(scene, wide, "u0", CFG)
    truth = np.zeros((64, 64), bool)
    truth[20:52, 24:56] = True
    assert scene.seed.sum() == 256
    # A quarter of the clearing is labelled. Its rim needs more than the core.
    assert (loss & truth).sum() / truth.sum() > 0.9
    assert (loss & ~truth).sum() < 40
    assert not (calm & truth).any()
    assert calm.mean() > 0.5


def test_wide_model_leaves_the_own_unit_out(wide: r.WideModel) -> None:
    scene = r.build_scene(*_place(LOST, PART), CFG)
    own = wide.models[wide.group["u3"]]
    flat = scene.features.reshape(len(scene.features), -1).T
    assert np.allclose(
        wide.probability(scene, "u3").ravel(), own.predict_proba(flat)[:, 1]
    )
    assert wide.probability(scene, "elsewhere").shape == (64, 64)
    with pytest.raises(ValueError, match="cannot fill"):
        r.fit_wide(np.zeros((4, 2)), np.zeros(4), np.zeros(4), np.array(["a"] * 4))


def test_filled_chip_keeps_its_loss() -> None:
    """Without unchanged ground no labelled loss is dropped."""
    everything = (slice(0, SIDE), slice(0, SIDE))
    photos, heights, change, reason = _place(everything, everything)
    scene = r.build_scene(photos, heights, change, reason, CFG)
    assert not scene.calm.any()
    assert r.near_probability(scene, CFG) is None
    loss, calm = r.redraw(np.zeros((64, 64)), scene, CFG)
    assert loss.mean() > 0.99
    assert not calm.any()


def test_standing_trees_are_not_added() -> None:
    scene = r.build_scene(*_place(PART, PART), CFG)
    loss, _ = r.redraw(np.ones((64, 64)), scene, CFG)
    # The clearing and its rim, where the mean over nine pixels is mixed.
    assert loss.sum() < 2 * scene.seed.sum()


def _masks(new: tuple[slice, slice]) -> tuple[np.ndarray, np.ndarray]:
    loss = np.zeros((64, 64), bool)
    loss[new] = True
    calm = np.zeros((64, 64), bool)
    calm[:, :10] = True
    return loss, calm


def test_relabel_writes_reasons_and_causes() -> None:
    photos, heights, change, reason = _place(LOST, PART)
    reason[0:20, 0:20] = Reason.NO_DATA
    reason[200:, 0:40] = Reason.CANOPY_STRESSED
    agent = np.full(reason.shape, IGNORE, "uint8")
    agent[PART] = 7
    scene = r.build_scene(photos, heights, change, reason, CFG)
    loss, calm = _masks((slice(28, 52), slice(24, 56)))
    taken = np.zeros(reason.shape, bool)
    taken[190:, :] = True
    new, who = r.relabel(reason, agent, scene, loss, calm, CFG, taken=taken)
    assert new[150, 200] == Reason.REPAIR_ADDED_FULL and who[150, 200] == 7
    assert new[195, 200] == Reason.MARGIN  # loss of another interval
    assert new[84, 120] == Reason.REPAIR_LOSS_DROPPED and who[84, 120] == IGNORE
    assert new[110, 120] == Reason.ACCEPTED_FULL
    assert new[10, 10] == Reason.NO_DATA
    assert new[230, 10] == Reason.CANOPY_STRESSED
    assert new[100, 10] == Reason.STABLE_FOREST
    assert new[100, 50] == Reason.REPAIR_BACKGROUND_DROPPED
    assert reason[150, 200] == Reason.MARGIN  # the input is left alone


def test_ground_without_heights_stays() -> None:
    photos, heights, change, reason = _place(LOST, PART)
    heights[1, :, 100:] = np.nan
    scene = r.build_scene(photos, heights, change, reason, CFG)
    loss, calm = _masks((slice(20, 52), slice(24, 56)))
    agent = np.full(reason.shape, IGNORE, "uint8")
    new, _ = r.relabel(reason, agent, scene, loss, calm, CFG)
    assert (new[:, 100:] == reason[:, 100:]).all()


def test_new_reasons_have_a_label_and_a_group() -> None:
    from csdv_core.config import load_label

    cfg = load_label()
    codes = np.array(
        [
            Reason.REPAIR_ADDED_FULL,
            Reason.REPAIR_ADDED_PARTIAL,
            Reason.REPAIR_BACKGROUND,
            Reason.REPAIR_LOSS_DROPPED,
            Reason.REPAIR_BACKGROUND_DROPPED,
        ]
    )
    assert to_change(codes, cfg.policy).tolist() == [1, 1, 0, IGNORE, IGNORE]
    grouped = {code for group in REASON_GROUPS.values() for code in group}
    assert set(codes.tolist()) <= {int(code) for code in grouped}


def test_thresholds_must_be_ordered() -> None:
    with pytest.raises(ValueError, match="keep_from"):
        LabelRepair(keep_from=0.7)
