"""Offline tests of idempotent imports, identities, failures and backups."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest

from csdv_core.training_database.catalog import alias, backup, connect, ingest


def test_version_and_replay(tmp_path):
    source = tmp_path / "input"
    source.write_text("one")
    paths = {"data": source, "missing": tmp_path / "absent"}

    def load(conn, key):
        identity = alias(conn, "family", "place", "unit")
        conn.execute(
            "INSERT INTO place VALUES(?,?,?,'test',NULL,NULL,NULL)",
            (key, "unit", identity),
        )

    with closing(connect(tmp_path / "catalog")) as db:

        def run():
            return ingest(
                db, tmp_path, "source", paths, {"version": 1}, "revision", load
            )

        first = run()
        before = db.total_changes
        replay = run()
        assert replay.id == first.id and not replay.added
        assert db.total_changes == before
        source.write_text("two")
        second = run()
        assert first.digest != second.digest
        assert db.execute(
            "SELECT previous FROM batch WHERE id=?", (second.id,)
        ).fetchone() == (first.id,)
        assert db.execute("SELECT count(*) FROM alias").fetchone() == (1,)
        assert db.execute("SELECT count(*) FROM asset").fetchone() == (2,)
        assert db.execute("SELECT count(*) FROM place").fetchone() == (2,)
        assert db.execute(
            "SELECT count(*) FROM issue WHERE reason='missing file'"
        ).fetchone() == (2,)
        path = backup(db, tmp_path / "backups")
    with closing(connect(path)) as copy:
        assert copy.execute("PRAGMA foreign_keys").fetchone() == (1,)
        assert copy.execute("SELECT count(*) FROM place").fetchone() == (2,)
        assert not copy.execute("PRAGMA foreign_key_check").fetchall()


def test_reject_partial_import_and_changed_input(tmp_path):
    path = tmp_path / "input"
    path.write_text("initial")
    with closing(connect(tmp_path / "catalog")) as db:

        def fail(conn, key):
            conn.execute(
                "INSERT INTO place VALUES(?,?,?,'test',NULL,NULL,NULL)",
                (key, "unit", 1234),
            )

        with pytest.raises(sqlite3.IntegrityError):
            ingest(db, tmp_path, "source", {}, {}, "r", fail)
        with pytest.raises(ValueError, match="changed during"):
            ingest(
                db,
                tmp_path,
                "source",
                {"data": path},
                {},
                "r",
                lambda *_: path.write_text("changed"),
            )
        assert db.execute("SELECT count(*) FROM batch").fetchone() == (0,)
        assert not db.execute("SELECT * FROM asset").fetchall()
        with db:
            db.execute("UPDATE metadata SET version=999")
    with pytest.raises(ValueError, match="Unsupported"):
        connect(tmp_path / "catalog")
