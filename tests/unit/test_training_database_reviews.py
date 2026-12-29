"""Synthetic review records, blind packet isolation, resume and replay."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from csdv_core.training_database.catalog import alias, backup, connect, ingest
from csdv_core.training_database.review_queue import (
    Reader,
    create_queue,
    export_next,
    import_replies,
    reveal,
    save_reply,
)
from csdv_core.training_database.reviews import (
    Read,
    add_read,
    add_subject,
    init_reviews,
)


@pytest.fixture
def catalog(tmp_path):
    files = {}
    frames = []
    for i in range(3):
        role = f"secret-{i}"
        path = tmp_path / f"wind-{i}.png"
        metadata = PngInfo()
        metadata.add_text("GPS", "secret")
        Image.new("RGB", (9, 7), (i, 0, 0)).save(path, pnginfo=metadata)
        files[role] = path
        frames.append((f"202{i}-01-01", role, path))
    files["labels"] = tmp_path / "label_2.png"
    files["labels"].write_text("secret answers")
    source = tmp_path / "answers.jsonl"
    source.write_text("secret vote")
    files["answers"] = source

    def load(db, batch):
        init_reviews(db)
        place = alias(db, "test", "place", "held")
        db.execute(
            "INSERT INTO place VALUES(?, 'held', ?, 'test', NULL,NULL,NULL)",
            (batch, place),
        )
        db.execute("INSERT INTO window VALUES(1,?,'held','secret','{}')", (batch,))
        for i, (day, _, _) in enumerate(frames):
            db.execute(
                "INSERT INTO acquisition(window,position,day) VALUES(1,?,?)", (i, day)
            )
        for candidate in ("secret", None):
            add_subject(
                db,
                batch,
                family="test",
                window=1,
                candidate=candidate,
                item=candidate or "whole",
                frames=frames,
            )
        read = Read(
            "vote",
            "old",
            "same",
            None,
            "secret",
            "2020",
            "secret",
            "original",
            "loss",
            [2],
            3,
            {},
        )
        add_read(db, batch, 1, read, family="test", key="1", role="answers", line=1)

    with closing(connect(tmp_path / "db")) as db:
        ingest(db, tmp_path, "history", files, {}, "rev", load)
        yield db, tmp_path, frames


def test_reviews_preserve_versions(catalog):
    db, root, frames = catalog
    for command in [
        "UPDATE review_read SET finding='none'",
        "DELETE FROM review_frame",
        "DELETE FROM review_subject",
    ]:
        with pytest.raises(sqlite3.IntegrityError, match="append"), db:
            db.execute(command)
    for bad in [
        frames[:-1],
        frames[::-1],
        frames[:2] + [(frames[2][0], *frames[0][1:])],
    ]:
        with pytest.raises(ValueError), db:
            add_subject(
                db, 1, family="test", window=1, candidate="2", item="2", frames=bad
            )
    with pytest.raises(ValueError), db:
        add_read(
            db,
            1,
            1,
            Read(
                "human",
                "eb",
                None,
                None,
                None,
                "2020",
                "x",
                "blind",
                "none",
                [2],
                None,
                {},
            ),
            family="test",
            key="2",
            role="answers",
            line=2,
        )
    assert db.execute("SELECT count(*) FROM review_subject").fetchone() == (2,)
    assert db.execute("SELECT role FROM place").fetchone() == ("test",)


def start(db, root):
    queue = root / "private"
    reader = Reader(kind="codex", name="test", model="same", effort="high")
    with pytest.raises(ValueError):
        create_queue(db, queue, reader, [1, 1])
    create_queue(db, queue, reader, [1, 2])
    return queue


def response(packet, **changes):
    token = json.loads((packet / "packet.json").read_bytes())["token"]
    data = dict(
        token=token,
        forest_before="yes",
        finding="unsure",
        loss_images=[],
        treatment="unknown",
        cause="unknown",
        extent="small",
        persistence="unclear",
        evidence="patch",
        alternative="season",
        confidence="low",
        uncertainty="shadow",
    )
    return json.dumps({**data, **changes})


def test_isolation_resume_and_replay(catalog):
    db, root, _ = catalog
    queue = start(db, root)
    first = root / "one"
    assert export_next(db, root, queue, first)
    assert {p.name for p in first.iterdir()} == {
        "001.png",
        "002.png",
        "003.png",
        "packet.json",
    }
    for p in first.iterdir():
        assert b"secret" not in p.read_bytes()
        if p.suffix == ".png":
            with Image.open(p) as im:
                assert not im.info and im.getpixel((0, 0))[0] == int(p.stem) - 1
    token = json.loads((first / "packet.json").read_bytes())["token"]
    with pytest.raises(ValueError, match="locked"):
        reveal(db, root, queue, token)
    with pytest.raises(FileExistsError):
        export_next(db, root, queue, first)
    # Reopen the controller after an interruption.
    with closing(connect(root / "db")) as resumed:
        assert export_next(resumed, root, queue, root / "again")
        assert (root / "again/packet.json").read_bytes() == (
            first / "packet.json"
        ).read_bytes()
    for invalid in [
        dict(token="other"),
        dict(loss_images=[2]),
        dict(finding="loss"),
        dict(finding="loss", loss_images=[1, 2]),
        dict(finding="loss", loss_images=[4]),
        dict(finding="loss", loss_images=[2, 2]),
        dict(uncertainty=" "),
    ]:
        with pytest.raises(ValueError):
            save_reply(queue, first, response(first, **invalid))
    save_reply(queue, first, response(first))
    assert reveal(db, root, queue, token)[0]["loss_images"] == [2]
    with pytest.raises(FileNotFoundError):
        import_replies(db, root, queue, "r")
    assert db.execute("SELECT count(*) FROM review_read").fetchone() == (1,)
    second = root / "two"
    assert export_next(db, root, queue, second)
    assert "whole scene" in (second / "packet.json").read_text()
    with pytest.raises(ValueError):
        save_reply(queue, second, response(first))
    save_reply(queue, second, response(second, finding="loss", loss_images=[2, 3]))
    with pytest.raises(ValueError):
        save_reply(queue, second, response(second))
    assert not export_next(db, root, queue, root / "done")
    assert import_replies(db, root, queue, "r").added
    assert not import_replies(db, root, queue, "r").added
    with closing(connect(backup(db, root / "backup"))) as copy:
        assert copy.execute(
            "SELECT finding,blind,loss_images FROM review_read ORDER BY id"
        ).fetchall() == [
            ("loss", "original", "[2]"),
            ("unsure", "unverified", "[]"),
            ("loss", "unverified", "[2,3]"),
        ]
        assert not copy.execute("PRAGMA foreign_key_check").fetchall()


def test_packet_changes_block_save(catalog):
    db, root, frames = catalog
    queue = start(db, root)
    packet = root / "one"
    with pytest.raises(ValueError):
        export_next(db, root, queue, queue / "inside")
    export_next(db, root, queue, packet)
    (packet / "001.png").write_bytes(b"altered")
    with pytest.raises(ValueError, match="Changed"):
        save_reply(queue, packet, response(packet))
    (packet / "other").write_bytes(b"answers")
    with pytest.raises(ValueError, match="Unexpected"):
        save_reply(queue, packet, response(packet))
    frames[0][2].write_bytes(b"altered")
    with pytest.raises(ValueError, match="Changed"):
        export_next(db, root, queue, root / "again")


@pytest.mark.parametrize("first", [0, 1])
def test_partial_sequence_requires_both_photos_and_original_numbers(catalog, first):
    db, root, frames = catalog
    subject = add_subject(
        db,
        1,
        family="test",
        window=1,
        candidate="some",
        item="some",
        frames=frames[first : first + 2],
        first_position=first,
    )
    assert db.execute(
        "SELECT position FROM review_frame WHERE subject=? ORDER BY position",
        (subject,),
    ).fetchall() == [(first,), (first + 1,)]

    def record(image):
        add_read(
            db,
            1,
            subject,
            Read(
                "human",
                "test",
                None,
                None,
                None,
                "2026",
                "slice",
                "unverified",
                "loss",
                [image],
                None,
                {},
            ),
            family="test",
            key="slice",
            role="answers",
            line=2,
        )

    with pytest.raises(ValueError, match="loss images"):
        record(3 - first)
    record(2 + first)
    assert db.execute(
        "SELECT loss_images FROM review_read WHERE subject=?", (subject,)
    ).fetchone() == (json.dumps([2 + first]),)
    with pytest.raises(ValueError, match="complete"):
        create_queue(
            db,
            root / "incomplete",
            Reader(kind="human", name="test", model="N/A", effort="N/A"),
            [subject],
        )
    assert not (root / "incomplete").exists()


def test_partial_sequence_rejects_gaps_and_wrong_offsets(catalog):
    db, _, frames = catalog
    for subset, first in [
        (frames[::2], 0),
        (frames[1:], 0),
        (frames[:1], 0),
        (frames[1:], -1),
        (frames[:2], False),
    ]:
        with pytest.raises(ValueError):
            add_subject(
                db,
                1,
                family="test",
                window=1,
                candidate="x",
                item="x",
                frames=subset,
                first_position=first,
            )


def test_separate_overlay_cannot_be_omitted_from_packet(catalog):
    db, root, frames = catalog
    db.commit()
    files = {role: path for _, role, path in frames}

    def load(conn, batch):
        add_subject(
            conn,
            batch,
            family="test",
            window=1,
            candidate="external",
            item="external",
            frames=frames,
        )

    receipt = ingest(
        db, root, "viewer", files, {"separate_overlay": True}, "test", load
    )
    (subject,) = db.execute(
        "SELECT id FROM review_subject WHERE batch=?", (receipt.id,)
    ).fetchone()
    with pytest.raises(ValueError, match="self-contained"):
        create_queue(
            db,
            root / "overlay",
            Reader(kind="human", name="test", model="N/A", effort="N/A"),
            [subject],
        )
