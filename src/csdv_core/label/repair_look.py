"""csdv_core.label.repair_look: before and after pictures of a repaired label run.

Inputs: a label run and its repaired version (:mod:`csdv_core.label.repair_run`).
Outputs: per chosen interval one JPEG with the earlier photo beside the later one,
the old label outlined in yellow and the new one in cyan and tinted, and
``look.csv``.

A third of the intervals are those that gained most, a third those that lost the
largest share of their label, and the rest are drawn at random.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

logger = logging.getLogger(__name__)

__all__ = ["choose", "write_look"]

YELLOW, CYAN = (255, 235, 0), (0, 230, 255)


def choose(rows: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Intervals to look at, with the column ``why``."""
    done = rows[rows.status.str.startswith("redrawn")].copy()
    done["dropped_share"] = done.dropped_ha / done.loss_before_ha.clip(lower=1e-3)
    most = done.nlargest(n // 3, "added_ha").assign(why="most added")
    rest = done.drop(most.index)
    less = rest.nlargest(n // 3, "dropped_share").assign(why="most dropped")
    rest = rest.drop(less.index)
    some = rest.sample(min(n - len(most) - len(less), len(rest)), random_state=seed)
    return pd.concat([most, less, some.assign(why="random")])


def _stretch(photo: np.ndarray) -> np.ndarray:
    rgb = photo[:3].astype("float32")
    seen = photo.any(axis=0)
    low, high = np.percentile(rgb[:, seen], [0.5, 99.7]) if seen.any() else (0, 1)
    rgb = np.clip((rgb - low) / max(high - low, 1), 0, 1) ** 0.85 * 255
    return rgb.astype("uint8").transpose(1, 2, 0)


def _outline(picture: np.ndarray, mask: np.ndarray, colour: tuple) -> None:
    edge = ndi.binary_dilation(mask, iterations=2) & ~mask
    picture[edge] = colour


def write_look(
    label_dir: Path, repaired: Path, out_dir: Path, *, n: int = 45, seed: int = 0
) -> pd.DataFrame:
    """Draw the chosen intervals of a repaired run.

    Each is shown on the chip whose loss changed most.

    Returns:
        The table written to ``look.csv``.
    """
    import rasterio
    from PIL import Image

    label_dir, repaired, out_dir = Path(label_dir), Path(repaired), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chips = pd.read_parquet(repaired / "chips" / "chips.parquet")
    picked = choose(pd.read_csv(repaired / "repair.csv"), n, seed)

    def band(folder: Path, chip: str, part: str, bands: list[int]) -> np.ndarray:
        with rasterio.open(folder / "chips" / f"{chip}_{part}.tif") as src:
            return src.read(bands)

    names = []
    for row in picked.itertuples():
        k = int(row.interval)
        best, masks = "", (np.zeros((1, 1), bool),) * 2
        for chip in chips.chip_id[chips.window_id == row.window_id]:
            pair = tuple(
                np.isin(band(folder, chip, "change", [k + 1])[0], (1, 2))
                for folder in (label_dir, repaired)
            )
            moved = (pair[0] != pair[1]).sum()
            if not best or moved > (masks[0] != masks[1]).sum():
                best, masks = chip, pair
        bands = [4 * k + b for b in range(1, 9)]
        photos = band(label_dir, best, "naip", bands)
        photos = photos.reshape(2, 4, *photos.shape[1:])
        sides = []
        for photo in photos:
            picture = _stretch(photo)
            tint = 0.8 * picture[masks[1]] + 0.2 * np.array(CYAN)
            picture[masks[1]] = tint.astype("uint8")
            _outline(picture, masks[1], CYAN)
            _outline(picture, masks[0], YELLOW)
            sides.append(picture)
        gap = np.full((sides[0].shape[0], 6, 3), 255, "uint8")
        name = f"{row.window_id}_{k}.jpg"
        Image.fromarray(np.hstack([sides[0], gap, sides[1]])).save(
            out_dir / name, quality=85
        )
        names.append((name, best))
    picked[["picture", "chip_id"]] = names
    picked.to_csv(out_dir / "look.csv", index=False)
    return picked
