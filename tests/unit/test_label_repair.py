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


def _bare_scene(seed: np.ndarray, *, calm: bool) -> r.Scene:
    """Tall trees on both dates, with or without ground to compare with."""
    none = np.zeros_like(seed)
    heights = np.stack([np.full(seed.shape, 15.0), np.full(seed.shape, 3.0)])
    ground = ~seed if calm else none
    return r.Scene(np.empty(0), heights, seed, none, ground, none, ~none)


def test_small_labelled_loss_is_kept_at_its_size() -> None:
    """The smallest size is for new patches, 576 m2 is under it."""
    seed = np.zeros((64, 64), bool)
    seed[20:30, 20:30] = True
    unlikely, likely = np.zeros(seed.shape), np.where(seed, 0.5, 0.0)
    loss, _ = r.redraw(unlikely, _bare_scene(seed, calm=False), CFG)
    assert (loss == seed).all()
    loss, _ = r.redraw(likely, _bare_scene(seed, calm=True), CFG)
    assert (loss & seed).sum() > 0.9 * seed.sum()
    loss, _ = r.redraw(unlikely, _bare_scene(seed, calm=True), CFG)
    assert not loss.any()
    # A new patch of that size beside it is not added.
    beside = np.zeros_like(seed)
    beside[20:30, 33:43] = True
    likely = np.where(seed | beside, 0.9, 0.0)
    cfg = CFG.model_copy(update={"close_m": 0.0})
    loss, _ = r.redraw(likely, _bare_scene(seed, calm=True), cfg)
    assert loss[seed].any() and not loss[beside].any()


def test_window_without_reference_drops_no_pixel() -> None:
    reason = np.full((SIDE, SIDE), Reason.MARGIN, "uint8")
    reason[80:120, 80:120] = Reason.ACCEPTED_FULL
    reason[10, 10:40] = Reason.ACCEPTED_FULL  # a sliver under half a pixel
    seed = np.zeros((64, 64), bool)
    seed[20:30, 20:30] = True
    agent = np.full(reason.shape, 2, "uint8")
    calm = np.zeros_like(seed)
    for known, kept in ((False, True), (True, False)):
        scene = _bare_scene(seed, calm=known)
        new, _ = r.relabel(reason, agent, scene, seed, calm, CFG)
        assert (new[10, 10:40] == Reason.ACCEPTED_FULL).all() == kept


def test_window_without_unchanged_forest_adds_with_care() -> None:
    """Forest is not loss because the only unchanged ground is a clearing."""
    seed = np.zeros((64, 64), bool)
    seed[20:36, 20:36] = True
    heights = np.full((2, 64, 64), 15.0)
    heights[1, :, ::2] = 11.0  # not the same height, so not standing trees
    heights[1, 20:36, 36:60] = 2.0
    clearing = np.zeros_like(seed)
    clearing[44:, :] = True
    heights[:, clearing] = 1.0
    drawn = np.zeros_like(seed)
    drawn[4:20, 20:36] = True
    none = np.zeros_like(seed)
    scene = r.Scene(np.empty(0), heights, seed, none, clearing, drawn, ~none)
    likely = np.where(clearing, 0.0, 0.95)
    assert scene.calm.sum() * 5.76 > CFG.min_forest_m2 and scene.blind(CFG)
    loss, calm = r.redraw(likely, scene, CFG)
    assert loss[seed].all() and not calm.any()
    assert loss[drawn].mean() > 0.9 and loss[22:34, 38:58].all()
    assert not loss[:, :16].any()
    # With unchanged forest in the window the classifiers are followed.
    scene.calm = clearing | (np.arange(64) > 50)
    assert not scene.blind(CFG)
    loss, _ = r.redraw(likely, scene, CFG)
    assert loss[:40, :16].mean() > 0.9


def test_canopy_that_is_back_is_no_loss() -> None:
    """14 m, 2 m and 14 m again: the model of the flight between is wrong."""
    heights = np.full((3, SIDE, SIDE), 14.0)
    left, right = (slice(60, 200), slice(20, 110)), (slice(60, 200), slice(140, 230))
    heights[1][left] = heights[1][right] = 2.0
    heights[2][right] = 4.0  # grew 2 m, as trees do
    back, whole = r.canopy_back(heights, 2.0, CFG)
    pooled = [tuple(slice(s.start // 4, s.stop // 4) for s in x) for x in (left, right)]
    assert back[pooled[0]].mean() > 0.95 and not back[pooled[1]].any()
    # Half of the fallen canopy is back, but under 1 ha of it fell.
    assert not whole
    wide = CFG.model_copy(update={"back_window_m2": 5000.0})
    assert r.canopy_back(heights, 2.0, wide)[1]
    # After ten years the same rise can be growth.
    assert not r.canopy_back(heights, 10.0, CFG)[0].any()
    # Ground without heights on one flight says nothing.
    heights[2] = np.nan
    assert not r.canopy_back(heights, 2.0, CFG)[0].any()


def test_ground_whose_canopy_is_back_is_not_added() -> None:
    seed = np.zeros((64, 64), bool)
    seed[20:36, 10:26] = True
    scene = _bare_scene(seed, calm=True)
    scene.heights[1] = 5.0
    likely = np.zeros(seed.shape)
    likely[20:36, 10:50] = 0.95
    loss, _ = r.redraw(likely, scene, CFG)
    assert loss[24:32, 30:46].all()
    scene.back = np.zeros_like(seed)
    scene.back[:, 20:] = True
    loss, _ = r.redraw(likely, scene, CFG)
    assert not loss[:, 26:].any() and loss[24:32, 12:26].all()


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


def _two_causes(gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Loss of cause 1 on the left and of cause 2 on the right."""
    reason = np.full((SIDE, SIDE), Reason.MARGIN, "uint8")
    agent = np.full((SIDE, SIDE), IGNORE, "uint8")
    left, right = slice(40, 80), slice(80 + gap, 120 + gap)
    reason[80:160, left], agent[80:160, left] = Reason.ACCEPTED_FULL, 1
    reason[80:160, right], agent[80:160, right] = Reason.ACCEPTED_PARTIAL, 2
    return reason, agent


def test_added_loss_between_two_causes_gets_none() -> None:
    reason, agent = _two_causes(gap=40)
    scene = _bare_scene(np.zeros((64, 64), bool), calm=True)
    loss = np.zeros((64, 64), bool)
    loss[20:40, 10:40] = True  # joins both
    calm = np.zeros_like(loss)
    new, who = r.relabel(reason, agent, scene, loss, calm, CFG)
    between = (slice(80, 160), slice(80, 120))
    assert (new[between] == Reason.REPAIR_ADDED_PARTIAL).all()
    assert (who[between] == IGNORE).all()
    assert (who[80:160, 40:80] == 1).all() and (who[80:160, 120:160] == 2).all()
    # The same ground joined to one of them takes its cause.
    loss[:, 25:] = False
    new, who = r.relabel(reason, agent, scene, loss, calm, CFG)
    assert (new[80:160, 80:100] == Reason.REPAIR_ADDED_FULL).all()
    assert (who[80:160, 80:100] == 1).all()


def test_contested_ground_is_not_added() -> None:
    reason = np.full((SIDE, SIDE), Reason.MARGIN, "uint8")
    reason[80:120, 80:120] = Reason.ACCEPTED_FULL
    reason[80:120, 120:140] = Reason.DISAGREE
    reason[80:120, 140:160] = Reason.UNJUDGED
    agent = np.full(reason.shape, 1, "uint8")
    loss = np.zeros((64, 64), bool)
    loss[20:30, 20:40] = True
    scene = _bare_scene(np.zeros((64, 64), bool), calm=True)
    new, _ = r.relabel(reason, agent, scene, loss, np.zeros_like(loss), CFG)
    assert (new[80:120, 120:140] == Reason.DISAGREE).all()
    assert (new[80:120, 140:160] == Reason.REPAIR_ADDED_FULL).all()


def test_wide_model_is_the_same_every_time() -> None:
    """Above 10,000 samples the classifier draws its own check set."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(15000, 4)).astype("float32")
    y = (x[:, 0] + rng.normal(size=15000) > 0).astype("int8")
    unit = np.array([f"u{k}" for k in range(5)]).repeat(3000)
    a, b = (r.fit_wide(x, y, unit, unit) for _ in range(2))
    for one, two in zip(a.models, b.models, strict=True):
        assert (one.predict_proba(x) == two.predict_proba(x)).all()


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
