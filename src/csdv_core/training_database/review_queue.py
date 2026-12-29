"""Stage one reader's blind work privately and import a complete queue.

Inputs are catalog subjects, fixed reader settings and returned JSON. Outputs
are isolated packets, locked submissions and one replayable catalog batch.
Only the controller has access to this module, the queue and the catalog.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .catalog import Batch, canonical, ingest
from .packets import Finding, _check_sequence, packet_files
from .reviews import Read, add_read

logger = logging.getLogger(__name__)


class Reader(BaseModel):
    """Reader settings fixed by the controller before the first packet."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    kind: Literal["codex", "human"]
    name: str = Field(min_length=1)
    model: str = Field(min_length=1)
    effort: str = Field(min_length=1)


def _lock(path: Path, payload: dict) -> None:
    # Publish complete bytes without overwriting even if two controllers race.
    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(canonical(payload).encode())
        tmp.flush()
        path.hardlink_to(tmp.name)


def create_queue(
    db: sqlite3.Connection, folder: Path, reader: Reader, subjects: list[int]
) -> None:
    """Freeze a new queue of distinct subjects in the supplied order.

    Args:
        db: Controller's catalog.
        folder: New, private staging directory.
        reader: Identity and model settings, or explicit N/A for a human.
        subjects: Pinned item versions chosen by the controller.
    Raises:
        ValueError: Unknown, missing or duplicate subject.
    """
    tasks = []
    seen = set()
    for subject in subjects:
        row = db.execute(
            """SELECT b.digest,s.item,s.identity FROM review_subject s
               JOIN batch b ON s.batch=b.id WHERE s.id=?""",
            (subject,),
        ).fetchone()
        if not row or row[2] in seen:
            raise ValueError("Unknown or duplicate review subject")
        _check_sequence(db, subject)
        seen.add(row[2])
        tasks.append(dict(snapshot=row[0], item=row[1], token=uuid.uuid4().hex))
    if not tasks:
        raise ValueError("Empty queue")
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    _lock(folder / "queue.json", dict(reader=reader.model_dump(), tasks=tasks))


def _subject(db, task):
    row = db.execute(
        """SELECT s.id FROM review_subject s JOIN batch b ON s.batch=b.id
           WHERE b.digest=? AND s.item=?""",
        (task["snapshot"], task["item"]),
    ).fetchone()
    if not row:
        raise ValueError("Missing review snapshot or item")
    return row[0]


def _tasks(folder):
    return json.loads((folder / "queue.json").read_bytes())["tasks"]


def _reply(folder, task):
    return folder / (task["token"] + ".json")


def _pending(folder):
    return next((t for t in _tasks(folder) if not _reply(folder, t).exists()), None)


def _hashes(files):
    return {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}


def export_next(
    db: sqlite3.Connection, root: Path, folder: Path, destination: Path
) -> bool:
    """Write just the first unanswered packet into a fresh isolated directory.

    Args:
        db: Controller's catalog.
        root: Base for source image paths.
        folder: Private queue.
        destination: New directory outside the private queue.
    Returns:
        False when all reads are saved. Repeating before save keeps the same token.
    Raises:
        ValueError: Packet changed since issue, or destination is in the queue.
    """
    task = _pending(folder)
    if not task:
        return False
    if destination.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Keep the reader outside the private queue")
    files = packet_files(db, root, _subject(db, task), task["token"])
    issued = folder / (task["token"] + ".issued")
    if not issued.exists():
        _lock(issued, _hashes(files))
    if json.loads(issued.read_bytes()) != _hashes(files):
        raise ValueError("Issued packet changed")
    destination.mkdir(mode=0o700, exist_ok=False)
    for name, data in files.items():
        (destination / name).write_bytes(data)
    return True


def save_reply(folder: Path, packet: Path, response: str) -> None:
    """Validate a returned JSON string against the issued files, then lock it.

    Args:
        folder: Private queue.
        packet: Original isolated directory, containing only the issued files.
        response: JSON returned separately by the reader.
    Raises:
        ValueError: Packet, token, sequence, or response is inconsistent.
    """
    task = _pending(folder)
    if not task:
        raise ValueError("Queue already complete")
    token = task["token"]
    answer = Finding.model_validate_json(response)
    expected = json.loads((folder / (token + ".issued")).read_bytes())
    if {p.name for p in packet.iterdir()} != set(expected) or any(
        (packet / name).is_symlink() or not (packet / name).is_file()
        for name in expected
    ):
        raise ValueError("Unexpected packet contents")
    files = {name: (packet / name).read_bytes() for name in expected}
    if _hashes(files) != expected:
        raise ValueError("Changed packet")
    manifest = json.loads(files["packet.json"])
    answer.check(token, len(manifest["pictures"]))
    _lock(
        _reply(folder, task),
        dict(
            recorded=datetime.now(timezone.utc).isoformat(),
            packet=manifest,
            response=json.loads(response),
        ),
    )


def _checked(db, root, folder, task):
    record = json.loads(_reply(folder, task).read_bytes())
    token = task["token"]
    subject = _subject(db, task)
    files = packet_files(db, root, subject, token)
    if record["packet"] != json.loads(files["packet.json"]) or _hashes(
        files
    ) != json.loads((folder / (token + ".issued")).read_bytes()):
        raise ValueError("Packet no longer matches issue")
    answer = Finding.model_validate(record["response"])
    answer.check(token, len(record["packet"]["pictures"]))
    return subject, record, answer


def reveal(db: sqlite3.Connection, root: Path, folder: Path, token: str) -> list[dict]:
    """Return prior reads to the controller only after the matching read is saved."""
    task = next((t for t in _tasks(folder) if t["token"] == token), None)
    if not task or not _reply(folder, task).is_file():
        raise ValueError("No locked reply")
    subject, _, _ = _checked(db, root, folder, task)
    return [
        dict(kind=k, reviewer=r, finding=f, loss_images=json.loads(images))
        for k, r, f, images in db.execute(
            """SELECT kind,reviewer,finding,loss_images FROM review_read
                   WHERE subject=? ORDER BY id""",
            (subject,),
        )
    ]


def import_replies(
    db: sqlite3.Connection, root: Path, folder: Path, revision: str
) -> Batch:
    """Ingest a complete queue as one immutable batch. Exact replays are skipped.

    Args:
        db: Controller's catalog.
        root: Repository root, also containing the private queue.
        folder: Completed queue directory.
        revision: Revision at import.
    Returns:
        Batch identity and replay status.
    Raises:
        ValueError: Missing or mismatched item, packet or submission.
    """
    manifest = folder / "queue.json"
    data = json.loads(manifest.read_bytes())
    reader = Reader.model_validate(data["reader"])
    paths = {"queue": manifest}
    for t in data["tasks"]:
        token = t["token"]
        paths[token] = _reply(folder, t)
        paths[token + ".issued"] = folder / (token + ".issued")

    def load(conn, batch):
        if data != json.loads(manifest.read_bytes()):
            raise ValueError("Queue changed")
        for task in data["tasks"]:
            subject, record, answer = _checked(conn, root, folder, task)
            token = task["token"]
            read = Read(
                reader.kind,
                reader.name,
                reader.model,
                reader.effort,
                record["packet"]["prompt"],
                record["recorded"],
                "Neutral packet only intended. Reader access log not verified.",
                "unverified",
                answer.finding,
                answer.loss_images,
                answer.confidence,
                record,
            )
            add_read(
                conn,
                batch,
                subject,
                read,
                family="blind-1",
                key=token,
                role=token,
                line=1,
            )

    return ingest(
        db,
        root,
        "queue/" + data["tasks"][0]["token"],
        paths,
        {"importer": "blind-1"},
        revision,
        load,
    )
