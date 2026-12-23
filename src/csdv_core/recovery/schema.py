"""csdv_core.recovery.schema: the columns of the recovery tables.

The columns of ``patches``, ``patch_years``, ``runs``, ``sites`` and ``patch_shots`` are
listed once, in
``csdv_core/config/recovery_columns.yaml``. This module reads that file and
brings a DataFrame into the form of a table: every column of the list, in
order and with its type, and no other. Columns that a run does not fill (the
stage and trajectory fields of version 1) are written empty.

Inputs: a DataFrame and a table name. Outputs: the conformed frame, a
pyarrow schema, and the column list as a table for the guide and the page.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "TABLES",
    "Column",
    "arrow_schema",
    "column_names",
    "columns",
    "columns_frame",
    "conform",
    "schema_version",
]

TABLES = ("patches", "patch_years", "runs", "sites", "patch_shots")
_PANDAS = {
    "string": "string",
    "bool": "boolean",
    "int32": "Int32",
    "int64": "Int64",
    "float32": "float32",
    "float64": "float64",
}


@dataclass(frozen=True)
class Column:
    """One column of a recovery table.

    Attributes:
        name: Column name.
        type: ``string``, ``bool``, ``int32``, ``int64``, ``float32``,
            ``float64``, ``date``, ``timestamp`` or ``geometry``.
        unit: Unit of the values, empty when there is none.
        group: Heading the column is listed under.
        form: Field of the per-polygon form it fills, as ``Tab: name``.
        definition: What the value is.
    """

    name: str
    type: str
    unit: str
    group: str
    form: str
    definition: str


@lru_cache(maxsize=1)
def _spec() -> dict[str, Any]:
    from csdv_core.config import load_yaml

    spec = load_yaml("recovery_columns")
    for table in TABLES:
        names = [c["name"] for c in spec["tables"][table]["columns"]]
        repeated = {n for n in names if names.count(n) > 1}
        if repeated:
            raise ValueError(f"Table {table} lists columns twice: {sorted(repeated)}")
    return spec


def schema_version() -> tuple[int, int]:
    """``(columns version, protocol version)`` of the column file."""
    spec = _spec()
    return int(spec["version"]), int(spec["protocol_version"])


def columns(table: str) -> list[Column]:
    """The columns of a table, in order.

    Raises:
        KeyError: If ``table`` is not one of :data:`TABLES`.
    """
    if table not in TABLES:
        raise KeyError(f"No recovery table {table!r}")
    return [
        Column(
            name=str(c["name"]),
            type=str(c["type"]),
            unit=str(c.get("unit") or ""),
            group=str(c.get("group") or ""),
            form=str(c.get("form") or ""),
            definition=str(c.get("definition") or ""),
        )
        for c in _spec()["tables"][table]["columns"]
    ]


def column_names(table: str) -> list[str]:
    """Column names of a table, in order."""
    return [c.name for c in columns(table)]


def columns_frame() -> Any:
    """Every column of every table as a DataFrame, for the guide and the page."""
    import pandas as pd

    rows = [
        {"table": table, **column.__dict__}
        for table in TABLES
        for column in columns(table)
    ]
    return pd.DataFrame(rows)


def arrow_schema(table: str) -> Any:
    """The pyarrow schema of a table. Geometry is WKB bytes."""
    import pyarrow as pa

    kinds = {
        "string": pa.string(),
        "bool": pa.bool_(),
        "int32": pa.int32(),
        "int64": pa.int64(),
        "float32": pa.float32(),
        "float64": pa.float64(),
        "date": pa.date32(),
        "timestamp": pa.timestamp("us", tz="UTC"),
        "geometry": pa.binary(),
    }
    return pa.schema([pa.field(c.name, kinds[c.type]) for c in columns(table)])


def conform(frame: Any, table: str) -> Any:
    """Bring a frame into the form of a table.

    Columns of the list that the frame lacks are added empty. Values are cast
    to the listed types. A ``geometry`` column is left as it is.

    Args:
        frame: DataFrame or GeoDataFrame with some or all columns of the table.
        table: One of :data:`TABLES`.

    Returns:
        A frame with exactly the table's columns, in order.

    Raises:
        ValueError: If the frame holds a column the list does not know.
    """
    import pandas as pd

    listed = columns(table)
    unknown = [c for c in frame.columns if c not in {col.name for col in listed}]
    if unknown:
        raise ValueError(
            f"Columns not in recovery_columns.yaml for {table}: {sorted(unknown)}"
        )
    out = {}
    for column in listed:
        if column.name in frame.columns:
            values = frame[column.name]
        else:
            values = pd.Series([None] * len(frame), index=frame.index, dtype="object")
        if column.type == "geometry":
            out[column.name] = values
        elif column.type == "date":
            out[column.name] = pd.to_datetime(values, errors="coerce").dt.date
        elif column.type == "timestamp":
            out[column.name] = pd.to_datetime(values, errors="coerce", utc=True)
        elif column.type in ("int32", "int64"):
            numbers = pd.to_numeric(values, errors="coerce")
            out[column.name] = numbers.round().astype(_PANDAS[column.type])
        elif column.type in ("float32", "float64"):
            out[column.name] = pd.to_numeric(values, errors="coerce").astype(
                _PANDAS[column.type]
            )
        else:
            out[column.name] = values.astype(_PANDAS[column.type])
    result = pd.DataFrame(out, index=frame.index)
    if "geometry" in result.columns and hasattr(frame, "crs"):
        import geopandas as gpd

        return gpd.GeoDataFrame(result, geometry="geometry", crs=frame.crs)
    return result
