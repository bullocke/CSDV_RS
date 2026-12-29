"""Append source snapshots transactionally and back up accepted batches.

Inputs are a local path, named source files and importer settings. Outputs
are SQLite rows and verified snapshot copies. No source is opened for writing.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import uuid
from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .schema import SCHEMA

logger = logging.getLogger(__name__)
NAMESPACE = uuid.UUID("c2707a3c-7216-4b02-9fa1-7a84e80f10e7")
VERSION = 1


def canonical(value: object) -> str:
    """Encode an ordered value for storage and hashing. Reject nonfinite numbers."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def connect(path: Path) -> sqlite3.Connection:
    """Open a catalog with foreign keys enabled, initializing only empty databases.

    Args:
        path: Local SQLite file.
    Returns:
        Connection owned by the caller.
    Raises:
        ValueError: An existing database has an unknown schema or namespace.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    try:
        db.execute("PRAGMA foreign_keys=ON")
        if not db.execute("SELECT 1 FROM sqlite_master").fetchone():
            db.executescript("BEGIN;\n" + SCHEMA)
            db.execute("INSERT INTO metadata VALUES (?,?)", (VERSION, str(NAMESPACE)))
            db.commit()
        if db.execute("SELECT * FROM metadata").fetchall() != [
            (VERSION, str(NAMESPACE))
        ]:
            raise ValueError("Unsupported catalog, migrate a copy first")
        return db
    except BaseException:
        db.close()
        raise


def alias(db: sqlite3.Connection, family: str, kind: str, *key: str) -> int:
    """Resolve a legacy identity by family, kind and native key within a transaction."""
    native = canonical(key)
    uid = str(uuid.uuid5(NAMESPACE, canonical([family, kind, key])))
    db.execute(
        "INSERT INTO alias(public_id,family,kind,native) VALUES (?,?,?,?) "
        "ON CONFLICT(family,kind,native) DO NOTHING",
        (uid, family, kind, native),
    )
    return db.execute("SELECT id FROM alias WHERE public_id=?", (uid,)).fetchone()[0]


@dataclass(frozen=True)
class Batch:
    """An immutable source snapshot and whether this invocation added it."""

    id: int
    digest: str
    added: bool


def _inventory(root: Path, paths: Mapping[str, Path]) -> list[tuple]:
    entries = []
    for role, path in sorted(paths.items()):
        digest = size = None
        if path.is_file():
            sha = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    sha.update(block)
            digest, size = sha.hexdigest(), path.stat().st_size
        entries.append((role, path.relative_to(root).as_posix(), digest, size))
    return entries


def ingest(
    db: sqlite3.Connection,
    root: Path,
    name: str,
    paths: Mapping[str, Path],
    settings: dict,
    revision: str,
    load: Callable[[sqlite3.Connection, int], None],
) -> Batch:
    """Record a source snapshot and its rows atomically. Skip exact replays.

    Args:
        db: Catalog outside a transaction.
        root: Base for portable replica paths.
        name: Source or analysis name.
        paths: Role to path, including missing evidence.
        settings: Importer version, selection, dependency digests and policy.
        revision: Code revision at capture.
        load: Insert rows for the supplied batch ID, without committing.
    Returns:
        Snapshot key and replay status.
    Raises:
        ValueError: Inputs changed during import or the transaction is unsafe.
    """
    if db.in_transaction or not db.execute("PRAGMA foreign_keys").fetchone()[0]:
        raise ValueError("Need a fresh transaction with foreign keys")
    files = _inventory(root, paths)
    digest = hashlib.sha256(
        canonical([VERSION, name, settings, files]).encode()
    ).hexdigest()
    with db:
        db.execute("BEGIN IMMEDIATE")
        existing = db.execute(
            "SELECT id FROM batch WHERE digest=?", (digest,)
        ).fetchone()
        if existing:
            return Batch(existing[0], digest, False)
        previous = db.execute(
            "SELECT max(id) FROM batch WHERE name=?", (name,)
        ).fetchone()[0]
        key = db.execute(
            "INSERT INTO batch(name,digest,settings,revision,previous) VALUES (?,?,?,?,?)",
            (name, digest, canonical(settings), revision, previous),
        ).lastrowid
        db.executemany(
            "INSERT INTO asset VALUES (?,?) ON CONFLICT DO NOTHING",
            [(sha, size) for _, _, sha, size in files if sha],
        )
        db.executemany(
            "INSERT INTO evidence VALUES (?,?,?,?)",
            [(key, role, path, sha) for role, path, sha, _ in files],
        )
        db.executemany(
            "INSERT INTO issue VALUES (?,?,?)",
            [(key, role, "missing file") for role, _, sha, _ in files if not sha],
        )
        if previous:
            db.execute(
                "INSERT INTO issue VALUES (?,?,?)",
                (key, name, "alternative snapshot, reconcile before release"),
            )
        start = db.total_changes
        load(db, key)
        count = db.total_changes - start
        if _inventory(root, paths) != files:
            raise ValueError(f"{name} changed during import")
        db.execute("UPDATE batch SET rows_added=? WHERE id=?", (count, key))
    logger.info("%s added %d records", name, count)
    return Batch(key, digest, True)


def backup(db: sqlite3.Connection, directory: Path) -> Path:
    """Back up the committed catalog and verify integrity and batch membership.

    Args:
        db: Local catalog with no pending writes.
        directory: Destination for content-named backups.
    Returns:
        Path to the verified copy.
    Raises:
        ValueError: The backup is inconsistent or writes are pending.
    """
    if db.in_transaction:
        raise ValueError("Commit before backing up")
    query = "SELECT digest FROM batch ORDER BY id"
    batches = db.execute(query).fetchall()
    target = directory / (
        hashlib.sha256(canonical(batches).encode()).hexdigest() + ".sqlite"
    )
    directory.mkdir(parents=True, exist_ok=True)
    temp = directory / (uuid.uuid4().hex + ".tmp")
    with closing(sqlite3.connect(temp)) as copy:
        db.backup(copy)
        if (
            copy.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
            or copy.execute("PRAGMA foreign_key_check").fetchone()
            or copy.execute(query).fetchall() != batches
        ):
            raise ValueError(f"Invalid backup {temp}")
    temp.replace(target)
    return target
