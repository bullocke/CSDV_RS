"""csdv_core.dating.model: the window of dates of one patch.

The input is one series per index: the mean of the patch minus the mean of
stable forest near it in the same scene. Two questions are asked of it.

1. Was there a loss? Before a loss the patch stays close to its own normal
   year, known from the scenes before the first flight. After it, it is lower.
   The odds of "a loss on some date" against "no loss" are the evidence. This
   test is sensitive, so the first faint departure decides it.
2. When was it? Every gap between two scenes is a candidate. The loss has to be
   large compared with what the patch wandered before it, so a faint dip months
   ahead of the cut does not take the date.

A patch gets no date when the evidence is weak, when it is back to normal
within about a year, when a slow slide explains it better than a step, or when
the two questions point to different times (``two dates``): then it was lost in
stages, or one of the two is not the loss. Both windows are kept.

Inputs: numpy arrays, days since 1970. No files are read here.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from csdv_core.config import DatingModel, load_dating

__all__ = [
    "STATUSES",
    "PatchDate",
    "date_patch",
    "normal_year",
    "scene_noise",
    "season_scale",
]

YEAR = 365.25
STATUSES = (
    "dated",
    "two dates",
    "no clear loss",
    "came back",
    "gradual",
    "too few scenes",
)
#: A season counts as seen when a scene lies within this many calendar days.
SEASON_DAYS = 30


@dataclass
class PatchDate:
    """The answer for one patch. Dates are days since 1970, NaN where none.

    Attributes:
        status: One of :data:`STATUSES`.
        lo, hi: The window that holds the loss.
        best: The most likely date in it.
        evidence: Log odds of a loss in the interval against none.
        peak_share: Probability of the gap between scenes that holds ``best``.
        drop: Mean change per index in the year after ``best``.
        later_diff: Difference from normal 6 to 18 months after the window.
        slide: Log ratio of the errors of a step and of a slow slide.
        sign_lo, sign_hi: Window of the first departure from normal.
        n_before, n_inside, n_after: Scenes before, between and after the flights.
    """

    status: str = "too few scenes"
    lo: float = np.nan
    hi: float = np.nan
    best: float = np.nan
    evidence: float = np.nan
    peak_share: float = np.nan
    drop: dict[str, float] = field(default_factory=dict)
    later_diff: float = np.nan
    slide: float = np.nan
    sign_lo: float = np.nan
    sign_hi: float = np.nan
    n_before: int = 0
    n_inside: int = 0
    n_after: int = 0


def scene_noise(controls: np.ndarray) -> np.ndarray:
    """Spread of each date over the control places, around each place's level.

    Args:
        controls: Places by dates, NaN where cloudy.
    """
    with warnings.catch_warnings():  # dates without one clear place
        warnings.simplefilter("ignore", RuntimeWarning)
        d = controls - np.nanmedian(controls, 1, keepdims=True)
        sd = 1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d, 0)), 0)
    few = np.isfinite(d).sum(0) < 15
    bad = few | ~np.isfinite(sd)
    if bad.all():
        return np.full(controls.shape[1], 0.03)
    sd[bad] = np.percentile(sd[~bad], 90)
    return np.maximum(sd, 0.008)


def season_scale(forest_ndvi: np.ndarray, t: np.ndarray) -> np.ndarray:
    """How much of a loss can be seen on each date, 0.35 to 1.

    Follows the greenness of the stable forest: cleared ground and leafless
    hardwoods look much alike, and cleared ground and pine do not.
    """
    ok = np.isfinite(forest_ndvi)
    if not ok.any():
        return np.ones(len(t))
    gap = np.abs(t[:, None] - t[ok][None]) % YEAR
    w = np.exp(-0.5 * (np.minimum(gap, YEAR - gap) / 12) ** 2) + 1e-9
    smooth = (w @ forest_ndvi[ok]) / w.sum(1)
    top = np.percentile(smooth, 95)
    if top <= 0.35:
        return np.ones(len(t))
    return np.clip((smooth - 0.3) / (top - 0.3), 0.35, 1)


def normal_year(
    t: np.ndarray, y: np.ndarray, noise: np.ndarray, until: float
) -> tuple[np.ndarray, np.ndarray]:
    """What the patch normally differs from the forest, for each date's season.

    Taken from the scenes before the first flight, when NAIP shows the patch
    intact: a local mean over about two weeks of the calendar, recent years
    first. A season that was never seen before counts as almost unknown.

    Returns:
        The normal value on each date and its uncertainty.
    """
    ok = np.isfinite(y) & (t <= until)
    if ok.sum() < 4:
        return np.zeros_like(t), np.full_like(t, 0.10)
    t0, y0, s0 = t[ok], y[ok].astype(float), noise[ok]
    level = np.median(y0)
    gap = np.abs(t[:, None] - t0[None]) % YEAR
    gap = np.minimum(gap, YEAR - gap)
    w = np.exp(-0.5 * (gap / 12) ** 2) * np.exp(-(until - t0) / (4 * YEAR))
    w = w / (s0**2 + 0.01**2)
    spread = np.where((gap <= SEASON_DAYS).any(1), 0.05, 0.15)
    total = w.sum(1) + 1 / spread**2
    return (w @ y0 + level / spread**2) / total, np.sqrt(1 / total)


@njit(cache=True)
def _filter(t, y, r, scale, mean, sd, tau, cap):  # noqa: ANN001, ANN202
    """Log likelihood of each scene given the ones before it.

    The signal is a value that wanders around ``mean`` with spread ``sd`` and
    memory ``tau`` days, seen through ``scale`` and scene noise ``r``. A scene
    more than ``cap`` spreads off (a missed cloud) counts as ``cap`` and does
    not move the level.
    """
    out = np.zeros(len(t))
    x, p = mean, sd * sd
    for i in range(len(t)):
        if i:
            f = np.exp(-abs(t[i] - t[i - 1]) / tau)
            x, p = mean + f * (x - mean), f * f * p + (1 - f * f) * sd * sd
        h, v = scale[i], scale[i] ** 2 * p + r[i] ** 2
        e = y[i] - h * x
        z = abs(e) / np.sqrt(v)
        out[i] = -0.5 * (min(z, cap) ** 2 + np.log(v))
        if z <= cap:
            g = p * h / v
            x, p = x + g * e, (1 - g * h) * p
    return out


@dataclass(frozen=True)
class _Index:
    """One index of a patch on the dates that are used, NaN-free."""

    name: str
    t: np.ndarray
    e: np.ndarray  # difference from the normal year
    r: np.ndarray  # its error, one factor for the whole year
    r_season: np.ndarray  # its error, with a factor of its own in the leafless months
    h: np.ndarray  # season scale
    at: np.ndarray  # scenes of this index before each candidate
    later: tuple[np.ndarray, np.ndarray, np.ndarray]  # in leaf: t, e, error


def _own_factor(resid: np.ndarray, mask: np.ndarray) -> float:
    """How much noisier than a control place the patch itself is."""
    if mask.sum() < 8:
        return 1.3
    return float(np.clip(1.4826 * np.median(np.abs(resid[mask])), 0.5, 3))


def _window(
    log_p: np.ndarray, early: np.ndarray, late: np.ndarray, share: float
) -> tuple[float, float, float, float]:
    """lo, hi, best and the share of the best gap, from log probabilities."""
    p = np.exp(log_p - np.logaddexp.reduce(log_p))
    c, i = np.cumsum(p), int(np.argmax(p))
    lo = min(np.searchsorted(c, (1 - share) / 2), len(p) - 1)
    hi = min(np.searchsorted(c, 1 - (1 - share) / 2), len(p) - 1)
    return float(early[lo]), float(late[hi]), float(early[i] + late[i]) / 2, float(p[i])


def date_patch(
    t: np.ndarray,
    series: Mapping[str, np.ndarray],
    noise: Mapping[str, np.ndarray],
    a: float,
    b: float,
    season: np.ndarray | None = None,
    settings: DatingModel | None = None,
) -> PatchDate:
    """Date one patch between its flights ``a`` and ``b``.

    Args:
        t: Days since 1970 of the scenes, in order.
        series: Patch minus stable forest per index, NaN where cloudy.
        noise: :func:`scene_noise` per index.
        a: First flight, days since 1970.
        b: Second flight.
        season: :func:`season_scale`. Ones when left out.
        settings: The ``model`` part of ``dating.yaml``.

    Returns:
        The window, or a status that says why there is none.
    """
    cfg = settings or load_dating().model
    season = np.ones_like(t) if season is None else season
    seen = np.any([np.isfinite(y) for y in series.values()], 0)
    out = PatchDate(
        n_before=int((seen & (t <= a)).sum()),
        n_inside=int((seen & (t > a) & (t < b)).sum()),
        n_after=int((seen & (t >= b)).sum()),
    )
    keep = seen & (t >= a - YEAR) & (t <= b + YEAR)
    s = t[keep]
    k = np.arange(1, len(s))  # candidate k: the loss lies between scenes k-1 and k
    k = k[(s[k] > a) & (s[k - 1] < b)]
    if keep.sum() < 8 or not len(k) or (s >= a).sum() < 3:
        return out
    parts = [
        _prepare(n, t, y, noise[n], season, keep, k, a, b) for n, y in series.items()
    ]
    early, late = np.maximum(s[k - 1], a), np.minimum(s[k], b)
    gap = np.maximum(late - early, 1)
    prior = np.log(gap / gap.sum())
    drops = {}
    for x in parts:
        total = np.append(0, np.cumsum(x.e))
        end = np.searchsorted(x.t, s[k] + YEAR)
        drops[x.name] = (total[end] - total[x.at]) / np.maximum(end - x.at, 1)
    down = np.mean(list(drops.values()), 0) < 0
    if not down.any():
        out.status, out.evidence = "no clear loss", -np.inf
        return out

    out.evidence, first = _was_there_a_loss(parts, down, prior, cfg)
    out.sign_lo, out.sign_hi, _, _ = _window(first, early, late, cfg.window_share)
    where = np.where(down, _when(parts, len(k), cfg) + prior, -np.inf)
    out.lo, out.hi, out.best, out.peak_share = _window(
        where, early, late, cfg.window_share
    )
    i = int(np.argmax(where))
    out.drop = {n: float(d[i]) for n, d in drops.items()}
    out.later_diff, out.slide = _kind(parts, a, b, out.lo, out.hi)
    out.status = _status(out, cfg)
    return out


def _prepare(
    name: str,
    t: np.ndarray,
    y: np.ndarray,
    noise: np.ndarray,
    season: np.ndarray,
    keep: np.ndarray,
    k: np.ndarray,
    a: float,
    b: float,
) -> _Index:
    """Difference from the normal year and its error, for one index."""
    normal, unsure = normal_year(t, y, noise, a)
    e = (y - normal).astype(float)
    own, leaf = np.isfinite(y) & (t <= a), season > 0.7
    resid = e / noise
    one = _own_factor(resid, own)
    two = np.where(
        leaf, _own_factor(resid, own & leaf), _own_factor(resid, own & ~leaf)
    )
    ok = np.isfinite(e[keep])
    use = np.flatnonzero(keep)[ok]
    late = np.isfinite(e) & (season > 0.8) & (t >= a - 2 * YEAR) & (t <= b + 1.5 * YEAR)
    return _Index(
        name,
        t[use],
        e[use],
        np.hypot(noise * one, unsure)[use],
        np.hypot(noise * two, unsure)[use],
        season[use],
        np.searchsorted(np.flatnonzero(ok), k),
        (t[late], e[late], np.hypot(np.hypot(noise, unsure), 0.015)[late]),
    )


def _score(
    x: _Index, r: np.ndarray, before: tuple, after: tuple, cap: float
) -> tuple[np.ndarray, float]:
    """Log likelihood of each candidate, and of no loss at all."""
    ones = np.ones_like(x.h)
    pre = np.append(0, np.cumsum(_filter(x.t, x.e, r, ones, 0.0, *before, cap)))
    back = _filter(x.t[::-1], x.e[::-1], r[::-1], x.h[::-1], *after, cap)
    post = np.append(np.cumsum(back)[::-1], 0)
    return pre[x.at] + post[x.at], float(pre[-1])


def _was_there_a_loss(
    parts: Sequence[_Index], down: np.ndarray, prior: np.ndarray, cfg: DatingModel
) -> tuple[float, np.ndarray]:
    """Evidence for a loss, and log probabilities of the first departure."""
    share = cfg.index_weight if len(parts) > 1 else 1.0
    score, flat = prior.copy(), 0.0
    for x in parts:
        one, none = _score(x, x.r, tuple(cfg.normal), tuple(cfg.after), cfg.outlier_sd)
        score, flat = score + share * one, flat + share * none
    top = np.logaddexp.reduce(score[down])
    # A loss competes with "nothing happened" and with "it became greener".
    rival = (
        np.logaddexp(flat, np.logaddexp.reduce(score[~down])) if (~down).any() else flat
    )
    return float(top - rival), np.where(down, score, -np.inf)


def _when(parts: Sequence[_Index], n: int, cfg: DatingModel) -> np.ndarray:
    """Log likelihood of each candidate, over losses of several sizes."""
    share = cfg.index_weight if len(parts) > 1 else 1.0
    score = np.zeros((len(cfg.sizes), n))
    for x in parts:
        for i, size in enumerate(cfg.sizes):
            z = size * cfg.relative_size.get(x.name, 1.0)
            before = (max(cfg.normal[0], cfg.wander * z), cfg.wander_days)
            after = (-z, cfg.after_spread * z, cfg.after[2])
            score[i] += share * _score(x, x.r_season, before, after, cfg.outlier_sd)[0]
    return np.logaddexp.reduce(score, 0)


def _kind(
    parts: Sequence[_Index], a: float, b: float, lo: float, hi: float
) -> tuple[float, float]:
    """Does the change last, and is it a step or a slow slide?

    Lost trees stay lost for years. Flooded or browned ground is back to normal
    within a year, and ground that turns wet slides for years and has no date.
    Only scenes with the forest in leaf are used. A slide takes 18 months or
    more, and a step may grow back.
    """
    later, step_err, slide_err = np.nan, 0.0, 0.0
    for x in parts:
        t, e, r = x.later
        after = (t >= hi + YEAR / 2) & (t <= hi + 1.5 * YEAR)
        if after.sum() >= 4:
            later = float(np.fmin(later, np.median(e[after])))
        if (t > hi).sum() < 6:
            continue

        def error(shape: np.ndarray, e: np.ndarray = e, r: np.ndarray = r) -> float:
            """Squared error of a drop of this shape, clipped at 3 spreads."""
            u, v = np.maximum(shape, 0) / r, e / r
            size = min((u @ v) / max(u @ u, 1e-9), 0)
            rest = np.clip(np.abs(v - size * u), 0, 3)
            return float(rest @ rest)

        step_err += min(
            error(np.where(t >= d, 1 - g * np.clip((t - d) / (3 * YEAR), 0, 1), 0))
            for d in np.linspace(lo, hi, 7)
            for g in (0, 0.5, 1)
        )
        slide_err += min(
            error(np.clip((t - d) / long, 0, 1))
            for d in np.arange(a - YEAR, b, 60)
            for long in (1.5 * YEAR, 2.5 * YEAR, 4 * YEAR)
        )
    return later, float(np.log(step_err / slide_err)) if slide_err > 0 else np.nan


def _status(d: PatchDate, cfg: DatingModel) -> str:
    """dated, or the reason why the patch keeps its NAIP dates."""
    if not d.evidence > cfg.min_evidence:
        return "no clear loss"
    if d.later_diff > cfg.came_back:
        return "came back"
    if d.slide > cfg.gradual:
        return "gradual"
    apart = d.sign_hi < d.lo or d.hi < d.sign_lo
    return "two dates" if apart else "dated"
