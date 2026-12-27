"""csdv_core.label.repair: redraw the loss of a label from photos and heights.

Labels hold loss where a candidate was found, and candidates are often smaller
than the event. This module takes the two photos and the two height models of
an interval and the label as it is, and answers for every 2.4 m pixel: loss,
background, or unlabelled.

Two classifiers give the probability of loss. The *near* one is trained in the
place itself, labelled loss against ground that did not change. The *wide* one
is trained on the labels of many other places. Their mean is evened out over
superpixels that follow edges in the photos. The label then decides how much
evidence is needed: accepted loss stays unless the photos speak against it, the
area a vision model drew around the candidate needs more, and other ground needs
the most. Trees that both flights see at the same height are added only inside the
drawn area, where burnt or thinned stands keep their height, or as gaps too small
to count as an undisturbed chunk. Dropped loss becomes unlabelled, never
background.

Inputs are arrays on the 0.6 m lattice, outputs are masks and label arrays.
Reading and writing is in :mod:`csdv_core.label.repair_run`. Thresholds are in
the ``repair`` section of ``label.yaml``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from csdv_core.config._models import LabelRepair
from csdv_core.label.lattice import GSD
from csdv_core.label.rules import IGNORE, REASON_GROUPS, Reason

__all__ = [
    "Scene",
    "WideModel",
    "build_scene",
    "canopy_back",
    "canopy_fell",
    "evened",
    "fit_wide",
    "near_probability",
    "redraw",
    "relabel",
    "repair_interval",
    "sample_scene",
    "standing_trees",
    "superpixels",
]

LOSS_REASONS = (
    Reason.ACCEPTED_FULL,
    Reason.ACCEPTED_PARTIAL,
    Reason.ACCEPTED_SEVERITY_DISPUTED,
    Reason.EXTENSION_FULL,
    Reason.EXTENSION_PARTIAL,
    Reason.REPAIR_ADDED_FULL,
    Reason.REPAIR_ADDED_PARTIAL,
)
FULL_REASONS = (
    Reason.ACCEPTED_FULL,
    Reason.EXTENSION_FULL,
    Reason.REPAIR_ADDED_FULL,
)
DRAWN_REASONS = (
    Reason.EXTENSION_IGNORED,
    Reason.EXTENSION_FULL,
    Reason.EXTENSION_PARTIAL,
)
BACKGROUND_REASONS = (
    Reason.STRESSED_RECOVERED,
    Reason.JUDGED_INTACT,
    Reason.POST_EVENT_OPEN,
    Reason.NONFOREST,
    Reason.STABLE_FOREST,
    Reason.REPAIR_BACKGROUND,
)
#: Verdicts that speak against a loss in this interval. Ground they left
#: unlabelled is not turned into loss. `unjudged` and `verdict_failed` say nothing.
CONTESTED = (
    Reason.DISAGREE,
    Reason.DATE_DISPUTED,
    Reason.REJECTED_FLAGGED,
    Reason.REJECTED_WEAK,
    Reason.FLAGGED_UNCONFIRMED,
    Reason.LOSS_REPEATED,
    Reason.CANOPY_STRESSED,
)
EIGHT = np.ones((3, 3), bool)
FOREST_M = 3.0  # mean height from which a working pixel counts as wooded
MIN_SAMPLES = 60  # of each class, to train the near classifier
FEW_REFERENCE = 400  # working pixels of reference ground


@dataclass
class Scene:
    """What the classifiers see of one place in one interval, 2.4 m pixels.

    Attributes:
        features: ``(n, rows, cols)`` float32, scaled against unchanged ground.
        heights: ``(2, rows, cols)`` mean canopy height (m), the later flight
            scaled to the earlier one.
        seed: Labelled loss.
        old_calm: Labelled background.
        calm: Ground that serves as unchanged when the near classifier is
            trained: background that looks unchanged, and trees that both
            flights see alike.
        drawn: The area a vision model drew around the candidate.
        valid: Photos and heights exist on both dates.
        back: Canopy that fell and stands again at the next flight, see
            :func:`canopy_back`. None without a later flight.
    """

    features: np.ndarray
    heights: np.ndarray
    seed: np.ndarray
    old_calm: np.ndarray
    calm: np.ndarray
    drawn: np.ndarray
    valid: np.ndarray
    back: np.ndarray | None = None

    def blind(self, cfg: LabelRepair) -> bool:
        """Too little unchanged forest to hold the loss against."""
        forest = self.calm & (self.heights[0] > FOREST_M)
        return bool(forest.sum() * (cfg.pool_px * GSD) ** 2 < cfg.min_forest_m2)


def _pool(a: np.ndarray, n: int) -> np.ndarray:
    """Block means over ``n`` pixels, NaN where a block has no value."""
    r, k = a.shape[-2] // n, a.shape[-1] // n
    blocks = a[..., : r * n, : k * n].reshape(*a.shape[:-2], r, n, k, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(blocks, axis=(-3, -1)).astype("float32")


def _share(mask: np.ndarray, n: int) -> np.ndarray:
    return _pool(mask.astype("float32"), n)


def _scaled(a: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Values against the median and spread of the reference ground."""
    values = a[ref & np.isfinite(a)]
    if values.size < 50:
        values = a[np.isfinite(a)]
    if not values.size:
        return np.zeros_like(a)
    middle = np.median(values)
    spread = 1.4826 * np.median(np.abs(values - middle)) + 1e-3
    return np.clip((a - middle) / spread, -12, 12)


def _texture(gray: np.ndarray, size: int) -> np.ndarray:
    mean = ndi.uniform_filter(gray, size)
    var = ndi.uniform_filter(gray * gray, size) - mean * mean
    return np.sqrt(np.maximum(var, 0)) / (mean + 5)


def _photo_layers(photo: np.ndarray, n: int) -> np.ndarray:
    """Bands, greenness and two textures of one photo, on working pixels."""
    red, green, blue, nir = photo
    ndvi = (nir - red) / (nir + red + 1)
    gray = photo[:3].mean(axis=0)
    parts = [red, green, blue, nir, ndvi, _texture(gray, 5), _texture(gray, 15)]
    return np.stack([_pool(p, n) for p in parts])


def build_scene(
    photos: np.ndarray,
    heights: np.ndarray,
    change: np.ndarray,
    reason: np.ndarray,
    cfg: LabelRepair,
) -> Scene:
    """Features and label masks of one place in one interval.

    Args:
        photos: ``(2, 4, rows, cols)`` uint8, red, green, blue, near infrared.
            0 in every band is no imagery.
        heights: ``(2, rows, cols)`` canopy height (m), NaN unknown.
        change: Label, 0 background, 1 or 2 loss, any other value unlabelled.
        reason: :class:`~csdv_core.label.rules.Reason` codes of the label.
        cfg: Thresholds.
    """
    n = cfg.pool_px
    photos = photos.astype("float32")
    seen = photos.any(axis=1).all(axis=0)
    seed = _share((change == 1) | (change == 2), n) > 0.5
    back = _share(change == 0, n) > 0.5
    drawn = _share(np.isin(reason, DRAWN_REASONS), n) > 0.5
    h = _pool(heights, n)
    valid = (_share(seen, n) > 0.95) & np.isfinite(h).all(axis=0)
    h = np.nan_to_num(h)

    # Flights read the same trees higher or lower. Forest that both flights see
    # as tall, away from the seed, gives the scale of the later one.
    away = ~ndi.binary_dilation(seed, iterations=8)
    tall = away & valid & (h[0] > 5) & (h[1] > 3) & (h[1] > 0.6 * h[0])
    if tall.sum() > FEW_REFERENCE:
        ratio = np.median(h[0][tall]) / np.median(h[1][tall])
        h[1] *= np.clip(ratio, 0.7, 1.4)

    # The reference ground is labelled background with trees on it, and any
    # background where there is too little of that.
    forest = back & valid & (h[0] > FOREST_M)
    ref = forest if forest.sum() > FEW_REFERENCE else back & valid
    if ref.sum() < FEW_REFERENCE:
        ref = away & valid
    early, late = (
        np.stack([_scaled(layer, ref) for layer in _photo_layers(p, n)]) for p in photos
    )
    drop = h[0] - h[1]
    layers = [*early, *late, *(late - early)]
    layers += [h[0], h[1], drop, drop / np.maximum(h[0], 2)]
    layers = [np.nan_to_num(layer) for layer in layers]
    smooth = [ndi.gaussian_filter(layer, 2.0) for layer in layers]
    features = np.stack(layers + smooth).astype("float32")

    # Labels leave most ground near an event unlabelled. Trees that both flights
    # see at the same height, still as green as before, serve as calm ground too.
    calm = back & valid & (ndi.uniform_filter(drop, 5) < 3)
    green = ndi.gaussian_filter(np.nan_to_num(late[4] - early[4]), 1.5) > -1.5
    steady = _same_height(h[0], drop) & green
    still = ndi.uniform_filter(steady.astype("float32"), 5) > 0.7
    calm |= valid & away & still
    return Scene(features, h, seed & valid, back, calm, drawn, valid)


def _same_height(before: np.ndarray, drop: np.ndarray) -> np.ndarray:
    return (before > 4) & (np.abs(drop) < np.maximum(2, 0.2 * before))


def standing_trees(scene: Scene) -> np.ndarray:
    """Ground where both flights see trees of about the same height."""
    before, after = scene.heights
    same = _same_height(before, before - after)
    return ndi.uniform_filter(same.astype("float32"), 9) > 0.6


def _fell(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    return (before >= FOREST_M) & (before - after >= np.maximum(3, 0.5 * before))


def canopy_fell(scene: Scene) -> np.ndarray:
    """Ground whose canopy dropped by 3 m and by half."""
    return _fell(*(ndi.uniform_filter(h, 3) for h in scene.heights))


def canopy_back(
    heights: np.ndarray, years: float, cfg: LabelRepair
) -> tuple[np.ndarray, bool]:
    """Canopy that fell and stands again sooner than trees can grow.

    The public height models fail on some flights and then show a forest at 2 m
    that is at 14 m two years before and after. Bare or defoliated trees look the
    same. Neither is a loss.

    Args:
        heights: ``(3, rows, cols)`` heights (m) in 0.6 m pixels before, after and
            at the next flight, NaN unknown.
        years: From the flight after to the next one.
        cfg: Thresholds.

    Returns:
        Working pixels where most of the fallen canopy around is back, and whether
        the same holds for the whole window, so that its heights are of no use.
    """
    pooled = np.stack([_pool(h.astype("float32"), cfg.pool_px) for h in heights])
    known = np.isfinite(pooled).all(axis=0)
    before, after, later = (
        ndi.uniform_filter(np.where(known, h, 0), 3) for h in pooled
    )
    fell = known & _fell(before, after)
    back = fell & (later >= cfg.back_height * before)
    back &= later - after >= 3 + cfg.back_growth_m * years
    near = ndi.uniform_filter(fell.astype("float32"), 13)
    share = ndi.uniform_filter(back.astype("float32"), 13) / np.maximum(near, 1e-3)
    enough = fell.sum() * (cfg.pool_px * GSD) ** 2 >= cfg.back_window_m2
    whole = enough and back.sum() > cfg.back_window_share * fell.sum()
    return (share > cfg.back_share) & (near > 0.1), bool(whole)


def superpixels(scene: Scene, cfg: LabelRepair) -> np.ndarray:
    """Pieces of the ground that follow edges on either photo."""
    from skimage.segmentation import slic

    layers = scene.features[[0, 3, 4, 7, 10, 11]].transpose(1, 2, 0)
    area = scene.seed.size * (cfg.pool_px * GSD) ** 2
    return slic(
        np.clip(layers, -6, 6),
        n_segments=max(round(area / cfg.superpixel_m2), 1),
        compactness=1.5,
        start_label=0,
        channel_axis=-1,
    )


def _forest(seed: int, threads: int) -> Any:
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(
        50,
        min_samples_leaf=20,
        max_features=0.3,
        n_jobs=threads,
        random_state=seed,
        class_weight="balanced_subsample",
    )


def near_probability(scene: Scene, cfg: LabelRepair) -> np.ndarray | None:
    """Probability of loss from a classifier trained in the place itself.

    Trained twice. The second time the samples that the first round finds
    unlikely (trees left standing inside a block, loss taught as background)
    are left out. The place is split in squares, so no pixel votes for itself.

    Returns:
        Probability on working pixels, or None with too few samples.
    """
    from sklearn.model_selection import GroupKFold

    rows, cols = scene.seed.shape
    x = scene.features.reshape(len(scene.features), -1).T
    fold = (np.arange(rows)[:, None] // 16 * 16 + np.arange(cols) // 16).ravel()
    y = np.where(scene.seed, 1, np.where(scene.calm, 0, -1)).ravel()
    if min((y == 1).sum(), (y == 0).sum()) < MIN_SAMPLES:
        return None
    rng = np.random.default_rng(1)
    use = np.concatenate(
        [rng.permutation(np.flatnonzero(y == v))[:n] for v, n in ((1, 2000), (0, 3000))]
    )
    for turn in range(2):
        if len(np.unique(fold[use])) < 3:
            break
        guess = np.full(y.size, np.nan, "float32")
        for train, test in GroupKFold(3).split(use, groups=fold[use]):
            if len(np.unique(y[use[train]])) < 2:
                continue
            model = _forest(turn, cfg.threads).fit(x[use[train]], y[use[train]])
            guess[use[test]] = model.predict_proba(x[use[test]])[:, 1]
        odd = np.where(y[use] == 1, guess[use] < 0.35, guess[use] > 0.65)
        kept = use[~odd]
        if min((y[kept] == 1).sum(), (y[kept] == 0).sum()) < 40:
            break
        use = kept
    model = _forest(9, cfg.threads).fit(x[use], y[use])
    return model.predict_proba(x)[:, 1].astype("float32").reshape(rows, cols)


def sample_scene(
    scene: Scene, seed: int, per_class: int = 2500
) -> tuple[np.ndarray, np.ndarray]:
    """Labelled pixels of a scene, to train the wide classifier on.

    Returns:
        ``(n, features)`` float16 and the classes, 1 loss and 0 unchanged.
    """
    y = np.where(scene.seed, 1, np.where(scene.calm, 0, -1)).ravel()
    rng = np.random.default_rng(seed)
    pick = np.concatenate(
        [rng.permutation(np.flatnonzero(y == v))[:per_class] for v in (0, 1)]
    )
    flat = scene.features.reshape(len(scene.features), -1)
    return flat[:, pick].T.astype("float16"), y[pick].astype("int8")


@dataclass
class WideModel:
    """Classifiers trained on the labels of many places, in groups of units.

    Attributes:
        models: One classifier per group, trained without that group.
        group: Group of each unit that gave samples.
    """

    models: list[Any]
    group: dict[str, int]

    def probability(self, scene: Scene, unit: str) -> np.ndarray:
        """Probability of loss, from the classifiers that never saw the unit."""
        flat = scene.features.reshape(len(scene.features), -1).T
        known = self.group.get(unit)
        models = self.models if known is None else [self.models[known]]
        p = np.mean([m.predict_proba(flat)[:, 1] for m in models], axis=0)
        return p.astype("float32").reshape(scene.seed.shape)


def fit_wide(
    x: np.ndarray, y: np.ndarray, place: np.ndarray, unit: np.ndarray, groups: int = 5
) -> WideModel:
    """Train the wide classifiers.

    Args:
        x: ``(n, features)`` samples from :func:`sample_scene`.
        y: Their classes.
        place: Place of each sample. Every place counts the same, and so do its
            two classes.
        unit: Unit of each sample. A unit is never split between groups.
        groups: Number of groups.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    names = sorted(set(unit.tolist()))
    if len(names) < groups:
        raise ValueError(f"{len(names)} units cannot fill {groups} groups")
    group = {name: k % groups for k, name in enumerate(names)}
    side = np.array([group[u] for u in unit.tolist()])
    _, index = np.unique(place, return_inverse=True)
    count = np.zeros((index.max() + 1, 2))
    np.add.at(count, (index, y.astype(int)), 1)
    weight = 1.0 / np.maximum(count, 200)[index, y.astype(int)]
    x = x.astype("float32")
    models = []
    for k in range(groups):
        use = side != k
        model = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=24,
            min_samples_leaf=200,
            random_state=0,
        )
        w = weight[use]
        models.append(model.fit(x[use], y[use], sample_weight=w / w.mean()))
    return WideModel(models, group)


def _tidy(loss: np.ndarray, scene: Scene, cfg: LabelRepair) -> np.ndarray:
    """A loss mask as a label would hold it: whole, without specks or slivers.

    The smallest size applies to new patches. A patch that holds labelled loss is
    kept at any size, since it can be the edge of an event that leaves the window.
    """
    if not loss.any():
        return loss
    step = cfg.pool_px * GSD
    r = round(cfg.close_m / step / 2)
    disk = np.hypot(*np.mgrid[-r : r + 1, -r : r + 1]) <= r + 0.3
    pad = np.pad(loss & scene.valid, r + 1)
    shut = ndi.binary_closing(pad, disk)[r + 1 : -r - 1, r + 1 : -r - 1]
    shut = ndi.binary_opening(shut, EIGHT)
    holes, _ = ndi.label(~shut)
    small = np.bincount(holes.ravel()) * step**2 < cfg.min_chunk_m2
    small[0] = False
    shut |= small[holes]
    parts, n = ndi.label(shut, structure=EIGHT)
    keep = np.bincount(parts.ravel(), minlength=n + 1) * step**2 >= cfg.min_loss_m2
    keep[np.unique(parts[scene.seed])] = True
    keep[0] = False
    if n:
        reach = ndi.binary_dilation(
            scene.seed, EIGHT, iterations=max(round(cfg.reach_m / step), 1)
        )
        touched = np.zeros(n + 1, bool)
        touched[np.unique(parts[reach])] = True
        keep &= touched
    return keep[parts] & scene.valid


def redraw(
    p: np.ndarray, scene: Scene, cfg: LabelRepair
) -> tuple[np.ndarray, np.ndarray]:
    """Loss and background from the probability of loss and the label.

    Args:
        p: Evened probability of loss.
        scene: The place.
        cfg: Thresholds.

    Returns:
        ``loss`` and ``calm`` on working pixels. What is in neither is
        unlabelled. Loss that is dropped is in neither.
    """
    seed, drawn = scene.seed, scene.drawn
    blind = scene.blind(cfg)
    keep_from = 0.0 if blind else cfg.keep_from
    needed = np.where(seed, keep_from, np.where(drawn, cfg.drawn_from, cfg.new_from))
    never = standing_trees(scene)
    if blind:
        never |= ~canopy_fell(scene)
    needed = np.where(never & ~seed & ~drawn, 2.0, needed)
    back = np.zeros_like(seed) if scene.back is None else scene.back & ~seed
    loss = _tidy((p >= needed) & ~back, scene, cfg) & ~back
    if blind:
        # The cleanup may not take what the threshold was told to keep.
        loss |= seed
    free = ~loss & ~seed & scene.valid
    calm = scene.old_calm & (p <= cfg.calm_old)
    if not blind:
        calm |= ~drawn & (p <= cfg.calm_new)
    return loss, free & calm


def evened(p: np.ndarray, pieces: np.ndarray, weight: float) -> np.ndarray:
    """A probability drawn towards the mean of its superpixel."""
    means = ndi.mean(p, pieces, np.arange(pieces.max() + 1))
    return weight * means[pieces] + (1 - weight) * p


def repair_interval(
    scene: Scene, wide: WideModel, unit: str, cfg: LabelRepair
) -> tuple[np.ndarray, np.ndarray]:
    """``loss`` and ``calm`` of one place in one interval, see :func:`redraw`."""
    p = wide.probability(scene, unit)
    near = near_probability(scene, cfg)
    if near is not None:
        p = (near + p) / 2
    p = evened(p, superpixels(scene, cfg), cfg.superpixel_weight)
    return redraw(p, scene, cfg)


def _of_joined(
    values: np.ndarray, old: np.ndarray, added: np.ndarray, mixed: int
) -> np.ndarray:
    """A value for every added pixel, from the labelled loss it is joined to.

    A patch that joins loss of different values gives ``mixed``. A patch that
    touches no labelled loss takes the value of the nearest.

    Args:
        values: Value of each labelled pixel.
        old: Labelled loss that stays.
        added: Loss to give a value.
        mixed: Value of a patch that joins several.
    """
    parts, n = ndi.label(old | added, structure=EIGHT)
    index = np.arange(n + 1)
    low = np.full(n + 1, mixed, dtype=int)
    held = np.zeros(n + 1, bool)
    held[np.unique(parts[old])] = True
    held[0] = False
    first = ndi.minimum(values, np.where(old, parts, 0), index[held])
    last = ndi.maximum(values, np.where(old, parts, 0), index[held])
    low[held] = np.where(first == last, first, mixed)
    out = low[parts[added]]
    loose = ~held[parts[added]]
    if loose.any():
        _, (rows, cols) = ndi.distance_transform_edt(~old, return_indices=True)
        at = tuple(i[loose] for i in np.nonzero(added))
        out[loose] = values[rows[at], cols[at]]
    return out


def relabel(
    reason: np.ndarray,
    agent: np.ndarray,
    scene: Scene,
    loss: np.ndarray,
    calm: np.ndarray,
    cfg: LabelRepair,
    *,
    taken: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Write the redrawn masks into the label of one interval, 0.6 m pixels.

    Added loss takes its cause from the labelled loss it is joined to, and none
    where it joins loss of different causes. It counts as full loss only where all
    of the loss it joins does. Ground without photos or heights, loss within one
    working pixel of the new outline, and ground whose verdicts speak against a
    loss (``CONTESTED``) stay as they are.

    Args:
        reason: Reason codes of the label.
        agent: Agent codes of the label.
        scene: The place the masks were drawn from.
        loss: Redrawn loss, working pixels.
        calm: Redrawn background, working pixels.
        cfg: Thresholds.
        taken: Ground that holds loss in another interval. It gets no new loss.

    Returns:
        New ``reason`` and ``agent``. The change label follows from the reason
        (:func:`csdv_core.label.rules.to_change`).
    """

    def fine(mask: np.ndarray) -> np.ndarray:
        return mask.repeat(cfg.pool_px, 0).repeat(cfg.pool_px, 1)

    reason, agent = reason.copy(), agent.copy()
    open_ = fine(scene.valid) & (reason != Reason.NO_DATA) & (reason != Reason.UNSET)
    old = np.isin(reason, LOSS_REASONS)
    was_calm = np.isin(reason, BACKGROUND_REASONS)
    new, still = fine(loss), fine(calm)
    near = fine(ndi.binary_dilation(loss, EIGHT))

    dropped = open_ & old & ~near
    if scene.blind(cfg):
        dropped[:] = False
    unsure = open_ & was_calm & ~still & ~new
    added = open_ & new & ~old & ~np.isin(reason, CONTESTED)
    if taken is not None:
        unsure |= added & taken & was_calm
        added &= ~taken
    # A verdict that left ground unlabelled (stressed canopy, a disputed date)
    # says something that a photo pair does not, so it stays.
    judged = np.isin(reason, REASON_GROUPS["ignore_verdict"])
    quiet = open_ & still & ~old & ~was_calm & ~new & ~judged
    if added.any() and old.any():
        base = old & ~dropped if (old & ~dropped).any() else old
        full = np.isin(reason, FULL_REASONS)
        cause = _of_joined(agent, base, added, IGNORE)
        whole = _of_joined(full.astype("uint8"), base, added, 0)
        agent[added] = cause
        reason[added] = np.where(
            whole == 1, Reason.REPAIR_ADDED_FULL, Reason.REPAIR_ADDED_PARTIAL
        )
    reason[dropped] = Reason.REPAIR_LOSS_DROPPED
    agent[dropped] = IGNORE
    reason[unsure] = Reason.REPAIR_BACKGROUND_DROPPED
    reason[quiet] = Reason.REPAIR_BACKGROUND
    return reason, agent
