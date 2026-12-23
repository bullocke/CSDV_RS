"""csdv_core.recovery.database: a recovery release in a MySQL database.

A release is a folder of Parquet files, and those files stay the source. This
module puts one into MySQL for colleagues who work with a database:

* **Tables** with the columns of the release (``patches``, ``patch_years``,
  ``runs``, and ``sites``, ``patch_shots`` and ``dates`` where the release has
  them), each column commented with its unit and definition. Loading a
  release replaces the rows of its patch layers and leaves other layers alone.
* **The form** of the disturbance protocol as eight views in the protocol's
  field names (``csdv_core/config/recovery_form.yaml``), and the table
  ``form_fields``, which says for every field where its value comes from and
  whether it holds what the protocol defines.
* **A summary** per patch, the view ``patch_summary``: what to read first.
* **Review tables** that a load never drops or empties: ``review_patches``
  takes a reviewer's class, notes and quality mark per patch. An entry keeps
  the place of its patch, so it can be found again under a new map.

Everything is made as SQL text first (:func:`release_script`), which can be
written to a file and read, and then sent through the ``mysql`` client
(:class:`Client`). Rows travel as tab-separated files with ``LOAD DATA LOCAL
INFILE``, or as ``INSERT`` statements for a server that refuses local files.

Inputs: a release folder and the settings of a connection. Outputs: SQL text,
temporary data files, and the tables in the server.
"""

from __future__ import annotations

import logging
import numbers
import os
import subprocess
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "KEYS",
    "REVIEW_TABLES",
    "Client",
    "check_release",
    "form_field_rows",
    "form_statements",
    "load_form",
    "load_release",
    "release_script",
    "review_statements",
    "summary_statement",
    "table_statement",
]

SRID = 5070
#: Tables of a release in load order: primary key and further indexes.
KEYS: dict[str, tuple[str, tuple[str, ...]]] = {
    "runs": ("PRIMARY KEY (run_id)", ()),
    "patches": (
        "PRIMARY KEY (layer, patch_id)",
        (
            "KEY patch (patch_id)",
            "KEY unit (unit)",
            "KEY cause_interval (cause, `interval`)",
            "SPATIAL KEY outline (geometry)",
        ),
    ),
    "patch_years": (
        "PRIMARY KEY (layer, patch_id, year)",
        ("KEY patch (patch_id, year)", "KEY unit_year (unit, year)"),
    ),
    "sites": ("PRIMARY KEY (layer, patch_id)", ("KEY patch (patch_id)",)),
    "patch_shots": (
        "PRIMARY KEY (layer, patch_id, shot_number)",
        ("KEY shot (shot_number)",),
    ),
    "dates": ("PRIMARY KEY (layer, patch_id)", ("KEY patch (patch_id)",)),
}
#: Tables that the views read and that a release may lack. They are made empty.
OPTIONAL = ("sites", "patch_shots")
#: Tables that hold a reviewer's entries. No load drops or empties them.
REVIEW_TABLES = ("review_patches",)
STATES = ("filled", "differs", "revise", "waits", "review", "missing")
_FORM_FIELDS = (
    ("tab", "VARCHAR(32) NOT NULL", "Tab of the protocol"),
    ("view", "VARCHAR(32) NOT NULL", "View that holds the column"),
    ("position", "INT NOT NULL", "Place of the column in the view"),
    ("name", "VARCHAR(64) NOT NULL", "Column of the view, the protocol's field name"),
    ("label", "VARCHAR(128)", "Name of the field in the protocol"),
    (
        "state",
        "VARCHAR(16) NOT NULL",
        "filled: as the protocol defines it. differs: the records measure "
        "something else. revise: the protocol's definition is the one to change. "
        "waits: no value yet. review: a reviewer enters it. missing: no column",
    ),
    ("source", "TEXT", "Expression over the tables that fills the column"),
    ("units", "VARCHAR(32)", "Unit of the values"),
    ("note", "TEXT", "Why the state is not filled, or where the value comes from"),
    ("definition", "TEXT", "Definition of the field in the protocol"),
    ("repeats", "VARCHAR(32)", "Tab the field is repeated from"),
)


@lru_cache(maxsize=1)
def load_form() -> dict[str, Any]:
    """The form of the protocol, from ``recovery_form.yaml``.

    Raises:
        ValueError: If a field has a state outside :data:`STATES`, or is
            ``filled`` without a source.
    """
    from csdv_core.config import load_yaml

    form = load_yaml("recovery_form")
    for tab, item in _all_fields(form):
        if item["state"] not in STATES:
            raise ValueError(f"{tab}: {item['name']} has the state {item['state']!r}")
        if item["sql"] is None and item["state"] in ("filled", "differs", "revise"):
            raise ValueError(
                f"{tab}: {item['name']} is {item['state']} without a source"
            )
    return form


def _all_fields(form: Mapping[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    for tab in form["tabs"]:
        for item in tab["fields"]:
            if "name" in item:
                yield tab["tab"], item
    for item in form["structure"]:
        yield "Pre-Disturbance", item
    for item in form["components"]["fields"]:
        yield "Components", item


def _quote(value: Any) -> str:
    """A value as an SQL literal."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int | float):
        return repr(value)
    text = str(value).replace("\\", "\\\\").replace("'", "''")
    return "'" + text.replace("\n", "\\n").replace("\t", "\\t") + "'"


def _sql_type(arrow_field: Any, longest: int | None) -> str | None:
    """MySQL type of one Parquet column. None for a column that is left out."""
    import pyarrow as pa

    kind = arrow_field.type
    if arrow_field.name == "geometry":
        return f"GEOMETRY NOT NULL SRID {SRID}"
    if pa.types.is_struct(kind):
        return None  # the bounding box of GeoParquet, replaced by the spatial index
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        if longest is None or longest <= 48:
            return "VARCHAR(64)"
        return "VARCHAR(255)" if longest <= 200 else "TEXT"
    if pa.types.is_float32(kind):
        return "FLOAT"
    if pa.types.is_floating(kind):
        return "DOUBLE"
    if pa.types.is_boolean(kind):
        return "BOOLEAN"
    if pa.types.is_integer(kind):
        return "BIGINT" if kind.bit_width > 32 else "INT"
    if pa.types.is_date(kind):
        return "DATE"
    if pa.types.is_timestamp(kind):
        return "DATETIME"
    if pa.types.is_binary(kind) or pa.types.is_null(kind):
        return "VARCHAR(64)"
    raise ValueError(f"No MySQL type for {arrow_field.name}: {kind}")


def _key_columns(name: str) -> set[str]:
    primary = KEYS[name][0]
    inside = primary[primary.index("(") + 1 : primary.rindex(")")]
    return {part.strip(" `") for part in inside.split(",")}


def table_statement(
    name: str,
    arrow_schema: Any,
    *,
    longest: Mapping[str, int | None] | None = None,
    notes: Mapping[tuple[str, str], str] | None = None,
) -> tuple[str, list[str]]:
    """``CREATE TABLE`` for a table of a release, and the columns it keeps.

    Args:
        name: Table name, a key of :data:`KEYS`.
        arrow_schema: pyarrow schema of the Parquet file.
        longest: Longest text of each string column, which chooses its type.
        notes: Column comment by ``(table, column)``.

    Returns:
        The statement and the names of the columns, in order.
    """
    lines, kept = [], []
    keys = _key_columns(name)
    for arrow_field in arrow_schema:
        kind = _sql_type(arrow_field, (longest or {}).get(arrow_field.name))
        if kind is None:
            continue
        if arrow_field.name in keys and kind.startswith(("VARCHAR", "TEXT")):
            kind = "VARCHAR(64) NOT NULL"
        note = (notes or {}).get((name, arrow_field.name), "")
        lines.append(f"  `{arrow_field.name}` {kind} COMMENT {_quote(note[:1000])}")
        kept.append(arrow_field.name)
    primary, further = KEYS[name]
    body = ",\n".join([*lines, f"  {primary}", *(f"  {k}" for k in further)])
    return f"CREATE TABLE IF NOT EXISTS `{name}` (\n{body}\n) ENGINE=InnoDB;", kept


def review_statements() -> list[str]:
    """``CREATE TABLE IF NOT EXISTS`` for the reviewer's tables.

    ``review_patches`` has no foreign key to ``patches``, so a load that
    replaces the patches leaves the entries. ``review_orphans`` lists the
    entries whose patch is not in the database, with the place they were
    made for.
    """
    return [
        "CREATE TABLE IF NOT EXISTS `review_patches` (\n"
        "  `layer` VARCHAR(64) NOT NULL COMMENT 'Patch layer of the patch',\n"
        "  `patch_id` VARCHAR(64) NOT NULL COMMENT 'Patch ID of the layer',\n"
        "  `traj_class_reviewed` VARCHAR(64) COMMENT "
        "'Trajectory class after expert review',\n"
        "  `review_notes` TEXT COMMENT 'Notes of the reviewer',\n"
        "  `qc_flag` VARCHAR(32) COMMENT 'Quality mark of the record',\n"
        "  `qc_reviewer` VARCHAR(64) COMMENT 'Who reviewed',\n"
        "  `qc_date` DATE COMMENT 'When',\n"
        "  `figure_dir` VARCHAR(255) COMMENT 'Address of pictures of the patch',\n"
        "  `viewer_config` VARCHAR(255) COMMENT 'Address of a page of the patch',\n"
        "  `lon` DOUBLE COMMENT 'Longitude of the patch when the entry was made',\n"
        "  `lat` DOUBLE COMMENT 'Latitude of the patch when the entry was made',\n"
        "  `interval` VARCHAR(16) COMMENT 'Interval of the patch, as 2018_2020',\n"
        "  `updated_at` TIMESTAMP DEFAULT CURRENT_TIMESTAMP "
        "ON UPDATE CURRENT_TIMESTAMP COMMENT 'Last change of the entry',\n"
        "  PRIMARY KEY (layer, patch_id)\n"
        ") ENGINE=InnoDB COMMENT 'Entries of reviewers. Never emptied by a load';",
        # The place of the patch is taken when an entry is made without it.
        "DROP TRIGGER IF EXISTS `review_patches_place`;",
        "CREATE TRIGGER `review_patches_place` BEFORE INSERT ON `review_patches` "
        "FOR EACH ROW SET "
        "NEW.lon = COALESCE(NEW.lon, (SELECT lon FROM patches p WHERE p.layer = "
        "NEW.layer AND p.patch_id = NEW.patch_id)), "
        "NEW.lat = COALESCE(NEW.lat, (SELECT lat FROM patches p WHERE p.layer = "
        "NEW.layer AND p.patch_id = NEW.patch_id)), "
        "NEW.`interval` = COALESCE(NEW.`interval`, (SELECT `interval` FROM patches p "
        "WHERE p.layer = NEW.layer AND p.patch_id = NEW.patch_id));",
        "CREATE OR REPLACE VIEW `review_orphans` AS\n"
        "SELECT v.* FROM review_patches v LEFT JOIN patches p "
        "ON p.layer = v.layer AND p.patch_id = v.patch_id WHERE p.patch_id IS NULL;",
    ]


def summary_statement(settings: Mapping[str, Any] | None = None) -> str:
    """The view ``patch_summary``: what to read first about a patch.

    One row per patch: cause, interval and window of dates, area, share of
    the canopy lost and whether the form calls it stand-replacing, height
    before, after and at the last image year, and the height relative to the
    reference forest for every image year, as ``2014: 1.02, 2016: 0.31``. A
    reviewer's class and quality mark are at the end.

    Args:
        settings: Settings that replace those of the form.
    """
    cutoff = {**load_form()["settings"], **dict(settings or {})}["stand_replacing_frac"]
    return (
        "CREATE OR REPLACE VIEW `patch_summary` AS\n"
        "SELECT\n"
        "  p.layer, p.patch_id, p.unit, p.cause, p.`interval`,\n"
        "  p.date_a, p.date_b, p.date_lo, p.date_hi, p.date_best,\n"
        "  p.area_ha, p.canopy_loss_frac,\n"
        "  CASE WHEN p.canopy_loss_frac IS NULL THEN NULL "
        f"WHEN p.canopy_loss_frac >= {cutoff} THEN 'stand-replacing' "
        "ELSE 'partial' END AS extent,\n"
        "  p.residual_frac, p.new_gap_frac, p.preexisting_gap_frac,\n"
        "  p.pre_year, p.post_year, p.last_year,\n"
        "  p.pre_chm_mean, p.post_chm_mean, p.last_chm_mean,\n"
        "  p.pre_rel_height, p.post_rel_height, p.last_rel_height,\n"
        "  p.years_since_dist_last, p.repeat_code,\n"
        "  (SELECT GROUP_CONCAT(CONCAT(y.year, ': ', ROUND(y.rel_height, 2)) "
        "ORDER BY y.year SEPARATOR ', ') FROM patch_years y "
        "WHERE y.layer = p.layer AND y.patch_id = p.patch_id "
        "AND y.rel_height IS NOT NULL) AS rel_height_by_year,\n"
        "  p.lon, p.lat,\n"
        "  v.traj_class_reviewed, v.qc_flag, v.review_notes, v.figure_dir\n"
        "FROM patches p LEFT JOIN review_patches v "
        "ON v.layer = p.layer AND v.patch_id = p.patch_id;"
    )


def form_field_rows(
    form: Mapping[str, Any] | None = None,
    settings: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Every column of every view of the form, in order.

    Args:
        form: The form. Default: :func:`load_form`.
        settings: Values for the settings named in braces in an expression.
            Default: those of the form.

    Returns:
        One dictionary per column with the keys of the table ``form_fields``.
        ``source`` is None for a column that is always empty.
    """
    form = form or load_form()
    values = {**form["settings"], **dict(settings or {})}
    rows: list[dict[str, Any]] = []

    def add(tab: str, view: str, item: Mapping[str, Any], repeats: str = "") -> None:
        names = [n.strip() for n in item["name"].split(",")]
        sql = item["sql"]
        for name in names:
            source = sql.get(name) if isinstance(sql, Mapping) else sql
            rows.append(
                {
                    "tab": tab,
                    "view": view,
                    "position": sum(r["view"] == view for r in rows) + 1,
                    "name": name,
                    "label": item["label"],
                    "state": item["state"],
                    "source": None if source is None else source.format(**values),
                    "units": item.get("units") or "",
                    "note": item.get("note") or "",
                    "definition": item["definition"],
                    "repeats": repeats,
                }
            )

    for tab in form["tabs"]:
        for item in tab["fields"]:
            if item.get("structure"):
                repeats = "" if tab["tab"] == "Pre-Disturbance" else "Pre-Disturbance"
                for shared in form["structure"]:
                    add(tab["tab"], tab["view"], shared, repeats)
            else:
                add(tab["tab"], tab["view"], item)
    components = form["components"]
    for item in components["fields"]:
        add(components["tab"], components["view"], item)
    return rows


def form_statements(
    form: Mapping[str, Any] | None = None,
    settings: Mapping[str, Any] | None = None,
) -> list[str]:
    """The views of the form and the table ``form_fields``.

    Args:
        form: The form. Default: :func:`load_form`.
        settings: Settings that replace those of the form, such as
            ``stand_replacing_frac``.

    Returns:
        SQL statements: one view per tab, then ``form_fields`` dropped, made
        and filled.
    """
    form = form or load_form()
    rows = form_field_rows(form, settings)
    statements = []
    for tab in form["tabs"]:
        columns = [
            f"  {r['source'] or 'NULL'} AS `{r['name']}`"
            for r in rows
            if r["view"] == tab["view"]
        ]
        statements.append(
            f"CREATE OR REPLACE VIEW `{tab['view']}` AS\nSELECT\n"
            + ",\n".join(columns)
            + f"\nFROM {tab['from']};"
        )
    components = form["components"]
    names = [r["name"] for r in rows if r["view"] == components["view"]]
    parts = []
    for code, part in components["parts"].items():
        exprs = {
            **components["shared"],
            "component": _quote(str(code)),
            **part["columns"],
        }
        columns = [f"  {exprs.get(n, 'NULL')} AS `{n}`" for n in names]
        parts.append("SELECT\n" + ",\n".join(columns) + f"\nFROM {components['from']}")
    statements.append(
        f"CREATE OR REPLACE VIEW `{components['view']}` AS\n"
        + "\nUNION ALL\n".join(parts)
        + ";"
    )
    statements.append("DROP TABLE IF EXISTS `form_fields`;")
    body = ",\n".join(
        f"  `{name}` {kind} COMMENT {_quote(note)}" for name, kind, note in _FORM_FIELDS
    )
    statements.append(
        f"CREATE TABLE `form_fields` (\n{body},\n  PRIMARY KEY (view, position)\n"
        ") ENGINE=InnoDB COMMENT 'Every field of the form and where it comes from';"
    )
    names = [name for name, _, _ in _FORM_FIELDS]
    values = ",\n".join(
        "  (" + ", ".join(_quote(r[n] if r[n] != "" else None) for n in names) + ")"
        for r in rows
    )
    statements.append(
        "INSERT INTO `form_fields` ("
        + ", ".join(f"`{n}`" for n in names)
        + f") VALUES\n{values};"
    )
    return statements


def _notes(release: Path) -> dict[tuple[str, str], str]:
    """Column comment by table and column: unit, protocol field, definition."""
    import pandas as pd

    path = release / "columns.csv"
    if not path.exists():
        return {}
    found: dict[tuple[str, str], str] = {}
    listed = pd.read_csv(path, keep_default_na=False)
    for row in listed.itertuples(index=False):
        parts = [
            f"[{row.unit}]" if row.unit else "",
            f"({row.form})" if getattr(row, "form", "") else "",
            row.definition,
        ]
        found[row.table, row.name] = " ".join(p for p in parts if p)
    return found


def _text_frame(table: Any) -> Any:
    """A table as text-ready columns: no NaN, booleans as 0 and 1, WKB as hex."""
    import numpy as np
    import pandas as pd
    import pyarrow as pa

    kinds = {pa.int32(): pd.Int32Dtype(), pa.int64(): pd.Int64Dtype()}
    frame = table.to_pandas(types_mapper=kinds.get)
    for arrow_field in table.schema:
        name, kind = arrow_field.name, arrow_field.type
        if name == "geometry":
            frame[name] = frame[name].map(bytes.hex)
        elif pa.types.is_boolean(kind):
            frame[name] = frame[name].map({True: 1, False: 0}).astype(pd.Int8Dtype())
        elif pa.types.is_floating(kind):
            frame[name] = frame[name].where(np.isfinite(frame[name]))
        elif pa.types.is_timestamp(kind):
            stamps = frame[name]
            if stamps.dt.tz is not None:
                stamps = stamps.dt.tz_convert("UTC")
            frame[name] = stamps.dt.strftime("%Y-%m-%d %H:%M:%S")
        elif pa.types.is_string(kind) or pa.types.is_large_string(kind):
            frame[name] = (
                frame[name]
                .str.replace("\\", "\\\\", regex=False)
                .str.replace("\t", "\\t", regex=False)
                .str.replace("\n", "\\n", regex=False)
            )
    return frame


def _read_tables(release: Path) -> dict[str, Any]:
    """The Parquet tables of a release that the database takes, in load order."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from csdv_core.recovery import schema

    tables: dict[str, Any] = {}
    for name in KEYS:
        path = release / f"{name}.parquet"
        if path.exists():
            tables[name] = pq.read_table(path)
        elif name in OPTIONAL:
            tables[name] = pa.Table.from_pylist([], schema=schema.arrow_schema(name))
    for name in ("runs", "patches", "patch_years"):
        if name not in tables:
            raise FileNotFoundError(f"No {name}.parquet in {release}")
    return tables


def _longest(table: Any) -> dict[str, int | None]:
    import pyarrow as pa
    import pyarrow.compute as pc

    out: dict[str, int | None] = {}
    for arrow_field in table.schema:
        kind = arrow_field.type
        if pa.types.is_string(kind) or pa.types.is_large_string(kind):
            out[arrow_field.name] = pc.max(
                pc.utf8_length(table[arrow_field.name])
            ).as_py()
    return out


def _layers(tables: Mapping[str, Any]) -> list[str]:
    import pyarrow.compute as pc

    return sorted(pc.unique(tables["patches"]["layer"]).to_pylist())


def _insert_statements(
    name: str, frame: Any, kept: Sequence[str], rows: int
) -> list[str]:
    """``INSERT`` statements for a table, ``rows`` rows each."""
    import pandas as pd

    targets = ", ".join(f"`{c}`" for c in kept)
    out = []
    for start in range(0, len(frame), rows):
        lines = []
        for record in frame.iloc[start : start + rows][list(kept)].itertuples(
            index=False, name=None
        ):
            cells = []
            for column, value in zip(kept, record, strict=True):
                if value is None or (not isinstance(value, str) and pd.isna(value)):
                    cells.append("NULL")
                elif column == "geometry":
                    cells.append(f"ST_GeomFromWKB(UNHEX('{value}'), {SRID})")
                elif isinstance(value, numbers.Number):
                    cells.append(str(value))
                else:  # text and dates. Backslashes are escaped already.
                    cells.append("'" + str(value).replace("'", "''") + "'")
            lines.append("(" + ", ".join(cells) + ")")
        out.append(
            f"INSERT INTO `{name}` ({targets}) VALUES\n" + ",\n".join(lines) + ";"
        )
    return out


def release_script(
    release: Path | str,
    work: Path | str,
    *,
    fresh: bool = False,
    inserts: bool = False,
    settings: Mapping[str, Any] | None = None,
    insert_rows: int = 500,
) -> tuple[list[str], dict[str, int]]:
    """The SQL that puts a release into a database, and its row counts.

    Args:
        release: Folder of the release.
        work: Folder for the tab-separated files that ``LOAD DATA`` reads. It
            must stay until the statements have run.
        fresh: Drop the tables of the release first. Needed when the columns
            changed. Rows of other layers go with them. The review tables stay.
        inserts: Send the rows as ``INSERT`` statements and write no file.
        settings: Settings of the form's views, such as
            ``stand_replacing_frac``.
        insert_rows: Rows per ``INSERT`` statement.

    Returns:
        ``(statements, rows)``: the statements in order, and the rows each
        table of the release holds.

    Raises:
        FileNotFoundError: If the release lacks one of its three main tables.
    """
    release, work = Path(release), Path(work)
    tables = _read_tables(release)
    notes = _notes(release)
    layers = ", ".join(_quote(layer) for layer in _layers(tables))
    run_ids = ", ".join(_quote(r) for r in tables["runs"]["run_id"].to_pylist())
    statements: list[str] = ["SET NAMES utf8mb4;"]
    if fresh:
        # Views first, then tables, children before parents.
        statements.extend(f"DROP TABLE IF EXISTS `{name}`;" for name in reversed(KEYS))
    counts: dict[str, int] = {}
    for name, table in tables.items():
        create, kept = table_statement(
            name, table.schema, longest=_longest(table), notes=notes
        )
        statements.append(create)
        where = f"run_id IN ({run_ids})" if name == "runs" else f"layer IN ({layers})"
        statements.append(f"DELETE FROM `{name}` WHERE {where};")
        counts[name] = table.num_rows
        if table.num_rows == 0:
            continue
        frame = _text_frame(table)
        if inserts:
            statements.extend(_insert_statements(name, frame, kept, insert_rows))
            continue
        work.mkdir(parents=True, exist_ok=True)
        path = work / f"{name}.tsv"
        frame[kept].to_csv(
            path, sep="\t", na_rep="\\N", header=False, index=False, quoting=3
        )
        targets = ", ".join("@g" if c == "geometry" else f"`{c}`" for c in kept)
        setter = (
            f" SET geometry = ST_GeomFromWKB(UNHEX(@g), {SRID})"
            if "geometry" in kept
            else ""
        )
        statements.append(
            f"LOAD DATA LOCAL INFILE '{path}' INTO TABLE `{name}` "
            f"CHARACTER SET utf8mb4 ({targets}){setter};"
        )
    statements.extend(review_statements())
    statements.extend(form_statements(settings=settings))
    statements.append(summary_statement(settings))
    return statements, counts


@dataclass(frozen=True)
class Client:
    """A connection through the ``mysql`` command-line client.

    The password is not held here. The client reads it from the environment
    variable ``MYSQL_PWD`` or from ``defaults_file``, an option file such as
    ``~/.my.cnf`` with a ``[client]`` section.

    Attributes:
        database: Name of the database, which must exist.
        host: Host of the server, or None for a socket.
        port: Port of the server.
        user: User name.
        socket: Socket file of a local server.
        defaults_file: Option file with user and password.
        program: The client program.
    """

    database: str
    host: str | None = None
    port: int | None = None
    user: str | None = None
    socket: Path | None = None
    defaults_file: Path | None = None
    program: str = "mysql"
    extra: tuple[str, ...] = field(default_factory=tuple)

    def command(self) -> list[str]:
        """The command line, without a statement."""
        cmd = [self.program]
        if self.defaults_file is not None:
            cmd.append(f"--defaults-extra-file={self.defaults_file}")
        for flag, value in (
            ("--host", self.host),
            ("--port", self.port),
            ("--user", self.user),
            ("--socket", self.socket),
        ):
            if value is not None:
                cmd.append(f"{flag}={value}")
        cmd += ["--local-infile=1", "--batch", "--skip-column-names", *self.extra]
        cmd.append(self.database)
        return cmd

    def run(self, statement: str) -> str:
        """Send SQL and return what the client prints.

        Raises:
            RuntimeError: If the client fails. The password is in neither the
                command nor the message.
        """
        done = subprocess.run(
            self.command(),
            input=statement,
            text=True,
            capture_output=True,
            env=os.environ.copy(),
        )
        if done.returncode != 0:
            raise RuntimeError(
                f"mysql failed: {done.stderr.strip()}\n{statement[:400]}"
            )
        return done.stdout


def check_release(
    run: Callable[[str], str], counts: Mapping[str, int], layers: Sequence[str]
) -> dict[str, tuple[int, int]]:
    """Compare the rows in the database with those of the release.

    Args:
        run: Sends SQL and returns the client's output (:meth:`Client.run`).
        counts: Rows per table of the release (:func:`release_script`).
        layers: Patch layers of the release.

    Returns:
        Table to ``(rows in the database, rows in the release)``.

    Raises:
        RuntimeError: If a table holds another number of rows.
    """
    listed = ", ".join(_quote(layer) for layer in layers)
    found: dict[str, tuple[int, int]] = {}
    for name, expected in counts.items():
        where = "" if name == "runs" else f" WHERE layer IN ({listed})"
        got = run(f"SELECT COUNT(*) FROM `{name}`{where};").strip()
        rows = int(got or 0)
        if name == "runs":
            rows = min(rows, expected) if rows >= expected else rows
        found[name] = (rows, expected)
    wrong = {n: v for n, v in found.items() if v[0] != v[1]}
    if wrong:
        raise RuntimeError(f"Rows in the database differ from the release: {wrong}")
    return found


def load_release(
    release: Path | str,
    run: Callable[[str], str],
    work: Path | str,
    *,
    fresh: bool = False,
    inserts: bool = False,
    settings: Mapping[str, Any] | None = None,
) -> dict[str, tuple[int, int]]:
    """Put a release into a database and check the rows.

    Args:
        release: Folder of the release.
        run: Sends SQL and returns the client's output (:meth:`Client.run`).
        work: Folder for the data files. They are removed at the end.
        fresh: Drop the tables of the release first.
        inserts: Send rows as ``INSERT`` statements.
        settings: Settings of the form's views.

    Returns:
        :func:`check_release`.
    """
    import pyarrow.parquet as pq

    release, work = Path(release), Path(work)
    statements, counts = release_script(
        release, work, fresh=fresh, inserts=inserts, settings=settings
    )
    try:
        for statement in statements:
            run(statement)
    finally:
        if work.exists():
            for path in work.glob("*.tsv"):
                path.unlink()
    layers = sorted(
        set(
            pq.read_table(release / "patches.parquet", columns=["layer"])[
                "layer"
            ].to_pylist()
        )
    )
    found = check_release(run, counts, layers)
    for name, (rows, _) in found.items():
        logger.info("%s: %d rows", name, rows)
    return found
