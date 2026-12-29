"""Read chip masks and cross-tabulate codes for the historical owner.

Inputs are aligned change, reason, agent and auxiliary TIFFs. Outputs are
counts per sample for observed code combinations only.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import rasterio

logger = logging.getLogger(__name__)


def components(
    paths: dict[str, Path],
    chip: str,
    days: list[str],
    samples: list[tuple[int, tuple[int, ...]]],
) -> Iterator[tuple[int, ...]]:
    """Check grid, band dates and counts before returning disjoint pixel totals.

    Args:
        paths: Input inventory keyed by mask kind and native chip ID.
        chip: Native chip ID.
        days: Acquisition dates in stack order.
        samples: Sample IDs and expected background, partial, full and ignore totals.
    Yields:
        Sample, change, reason, agent, forest before, forest after, pixels.
    Raises:
        ValueError: Unaligned rasters, unexpected codes or inconsistent counts.
    """
    labels = tuple(f"{a}_{b}" for a, b in zip(days[:-1], days[1:], strict=True))
    masks = []
    grid = None
    for kind in ("change", "reason", "agent", "aux"):
        with rasterio.open(paths[f"{kind}/{chip}"]) as ds:
            current = (ds.transform, ds.crs, ds.shape)
            bands = labels
            if kind == "aux":
                bands = tuple("prob_" + i for i in labels) + tuple(
                    "forest_" + d for d in days
                )
            if (
                (grid is not None and current != grid)
                or ds.descriptions != bands
                or set(ds.dtypes) != {"uint8"}
            ):
                raise ValueError(f"{chip} {kind} grid, dtype or dates differ")
            grid = current
            masks.append(ds.read())
    change, reason, agent, aux = masks
    forests = aux[len(labels) :]
    for k, (sample, expected) in enumerate(samples):
        # Encode each channel without collapsing unknown codes. Factorize each
        # channel first to avoid a sparse 40-bit histogram.
        arrays = [change[k], reason[k], agent[k], forests[k], forests[k + 1]]
        codes = np.zeros(change[k].size, dtype=np.int32)
        lookups = []
        for band in arrays:
            values = np.flatnonzero(np.bincount(band.ravel(), minlength=256))
            lookup = np.zeros(256, dtype=np.int32)
            lookup[values] = np.arange(len(values))
            codes *= len(values)
            codes += lookup[band.ravel()]
            lookups.append(values)
        counts = np.bincount(codes)
        totals = dict.fromkeys((0, 1, 2, 255), 0)
        for i in np.flatnonzero(counts):
            index = int(i)
            result = []
            for values in reversed(lookups):
                index, offset = divmod(index, len(values))
                result.append(int(values[offset]))
            if result[-1] not in totals:
                raise ValueError(f"{chip} unknown change code")
            totals[result[-1]] += int(counts[i])
            yield sample, *reversed(result), int(counts[i])
        if tuple(totals.values()) != expected:
            raise ValueError(f"{chip} {labels[k]} chip totals differ from masks")
