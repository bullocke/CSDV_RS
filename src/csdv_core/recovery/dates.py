"""csdv_core.recovery.dates: the dates of ``csdv dating`` in a release.

The records of a run carry the NAIP interval of each patch. A patch that was
dated later (:mod:`csdv_core.dating`) gets its window when a release is built,
so no record has to be made again: ``date_lo``, ``date_hi``, ``date_best`` and
``date_source`` of ``patches``, and ``years_since_loss`` of ``patch_years``.
A patch without a date keeps what it had.
"""

from __future__ import annotations

from typing import Any

__all__ = ["add_dates"]

KEY = ["layer", "patch_id"]
COLUMNS = ["date_lo", "date_hi", "date_best", "date_source"]


def add_dates(patches: Any, years: Any, dates: Any) -> tuple[Any, Any]:
    """Patches and patch years with the windows of the dated patches.

    Args:
        patches: The ``patches`` table of a release.
        years: The ``patch_years`` table.
        dates: ``dates.parquet``.

    Returns:
        Both tables, changed copies with the same columns and types.

    Raises:
        ValueError: If no patch of ``dates`` is in ``patches`` (another layer).
    """
    import numpy as np
    import pandas as pd

    known = pd.MultiIndex.from_frame(patches[KEY])
    if not pd.MultiIndex.from_frame(dates[KEY]).isin(known).any():
        raise ValueError("The dates belong to another patch layer")
    dated = dates.loc[dates["date_status"] == "dated", KEY + COLUMNS].set_index(KEY)
    patches, years = patches.copy(), years.copy()
    hit = known.isin(dated.index)
    rows = dated.reindex(known[hit])
    for name in COLUMNS:
        old = patches[name]
        new = old.astype(object).to_numpy().copy()
        values = rows[name]
        if name != "date_source":
            values = pd.to_datetime(values)
            values = values.dt.date if old.dtype == object else values
        new[hit] = values.to_numpy()
        patches[name] = pd.Series(new, index=old.index).astype(old.dtype)
    if len(years):
        at = pd.MultiIndex.from_frame(years[KEY])
        best = pd.to_datetime(dated["date_best"]).reindex(at).to_numpy()
        image = pd.to_datetime(years["image_date"], errors="coerce").to_numpy()
        since = (image - best) / np.timedelta64(1, "D") / 365.25
        kept = years["years_since_loss"]
        years["years_since_loss"] = kept.where(np.isnan(since), since).astype(
            kept.dtype
        )
    return patches, years
