"""Preserve historical and new reads without assigning any training targets.

Inputs are catalog windows, dated picture assets and individual submissions.
Outputs are append-only subject, frame and read records in an ingest transaction.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .catalog import alias, canonical

logger = logging.getLogger(__name__)


def init_reviews(db: sqlite3.Connection) -> None:
    """Add review tables atomically inside a catalog import."""
    # executescript would commit the enclosing catalog.ingest transaction.
    db.execute("""CREATE TABLE IF NOT EXISTS review_subject(
        id INTEGER PRIMARY KEY, batch INTEGER NOT NULL REFERENCES batch,
        identity INTEGER NOT NULL REFERENCES alias, item TEXT NOT NULL,
        window INTEGER NOT NULL REFERENCES window, candidate TEXT,
        occurrence INTEGER REFERENCES occurrence, UNIQUE(batch,item),
        UNIQUE(batch,identity), UNIQUE(id,window,batch))""")
    db.execute("""CREATE TABLE IF NOT EXISTS review_frame(
        subject INTEGER, window INTEGER, batch INTEGER, position INTEGER,
        role TEXT NOT NULL, width INTEGER NOT NULL CHECK(width>0),
        height INTEGER NOT NULL CHECK(height>0), PRIMARY KEY(subject,position),
        FOREIGN KEY(subject,window,batch) REFERENCES review_subject(id,window,batch),
        FOREIGN KEY(window,position) REFERENCES acquisition,
        FOREIGN KEY(batch,role) REFERENCES evidence)""")
    db.execute("""CREATE TABLE IF NOT EXISTS review_read(
        id INTEGER PRIMARY KEY, batch INTEGER NOT NULL REFERENCES batch,
        submission INTEGER NOT NULL REFERENCES alias,
        subject INTEGER NOT NULL REFERENCES review_subject,
        kind TEXT NOT NULL CHECK(kind IN ('vote','human','codex')),
        reviewer TEXT NOT NULL, model TEXT, effort TEXT, prompt TEXT,
        recorded TEXT NOT NULL, context TEXT NOT NULL,
        blind TEXT NOT NULL CHECK(blind IN
            ('original','blind','before_overlay','informed','unverified')),
        finding TEXT NOT NULL CHECK(finding IN ('loss','none','unsure')),
        loss_images TEXT NOT NULL, confidence TEXT, raw TEXT NOT NULL,
        source_role TEXT NOT NULL, source_line INTEGER NOT NULL CHECK(source_line>0),
        UNIQUE(batch,submission), UNIQUE(batch,source_role,source_line),
        FOREIGN KEY(batch,source_role) REFERENCES evidence)""")
    db.execute("CREATE INDEX IF NOT EXISTS reads_by_subject ON review_read(subject)")
    for table in ("review_subject", "review_frame", "review_read"):
        for action in ("UPDATE", "DELETE"):
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS keep_{table}_{action}
                BEFORE {action} ON {table}
                BEGIN SELECT RAISE(ABORT,'append a new review version'); END""")


def add_subject(
    db: sqlite3.Connection,
    batch: int,
    *,
    family: str,
    window: int,
    candidate: str | None,
    item: str,
    frames: list[tuple[str, str, Path]],
    first_position: int | None = None,
) -> int:
    """Link one item to a full sequence or an explicitly bounded contiguous slice.

    Args:
        db: Catalog within ingest.
        batch: Import containing frame evidence.
        family: Stable source family for the window.
        window: Window in a specific label snapshot.
        candidate: Native candidate key, or None for a whole window.
        item: Private key in the audit.
        frames: Ordered (ISO date, evidence role, picture path) triples.
        first_position: Zero-based acquisition index for a partial sequence.
            Omit to require every acquisition in the window.
    Returns:
        Local review subject ID.
    Raises:
        ValueError: Dates, asset evidence or event links are ambiguous.
    """
    import hashlib

    days = db.execute(
        "SELECT position,day FROM acquisition WHERE window=? ORDER BY position",
        (window,),
    ).fetchall()
    if len({role for _, role, _ in frames}) != len(frames):
        raise ValueError("Repeated picture role")
    start = 0 if first_position is None else first_position
    if type(start) is not int or start < 0 or len(frames) < 2:
        raise ValueError("Expected at least two consecutive acquisitions")
    expected = days if first_position is None else days[start : start + len(frames)]
    if expected != [(i, f[0]) for i, f in enumerate(frames, start)]:
        raise ValueError("Pictures do not match the requested dated sequence")
    unit, name = db.execute(
        "SELECT unit,name FROM window WHERE id=?", (window,)
    ).fetchone()
    matches = db.execute(
        "SELECT id FROM occurrence WHERE window=? AND candidate=?", (window, candidate)
    ).fetchall()
    if len(matches) > 1 or candidate == "":
        raise ValueError("Ambiguous candidate")
    identity = alias(db, family, "review_subject", unit, name, candidate or "")
    subject = db.execute(
        """INSERT INTO review_subject VALUES(NULL,?,?,?,?,?,?)""",
        (batch, identity, item, window, candidate, matches[0][0] if matches else None),
    ).lastrowid
    for pos, (_, role, path) in enumerate(frames, start):
        expected = db.execute(
            "SELECT sha256 FROM evidence WHERE batch=? AND role=?", (batch, role)
        ).fetchone()
        if expected != (hashlib.sha256(path.read_bytes()).hexdigest(),):
            raise ValueError("Picture differs from inventory")
        with Image.open(path) as image:
            image.verify()
            db.execute(
                "INSERT INTO review_frame VALUES(?,?,?,?,?,?,?)",
                (subject, window, batch, pos, role, *image.size),
            )
    return subject


@dataclass(frozen=True)
class Read:
    """One submission. Loss images are one-based in the full window sequence."""

    kind: str
    reviewer: str
    model: str | None
    effort: str | None
    prompt: str | None
    recorded: str
    context: str
    blind: str
    finding: str
    loss_images: list[int]
    confidence: str | int | None
    raw: dict


def add_read(
    db: sqlite3.Connection,
    batch: int,
    subject: int,
    read: Read,
    *,
    family: str,
    key: str,
    role: str,
    line: int,
) -> None:
    """Append a read with a stable submission key and the original response.

    Args:
        db: Catalog within ingest.
        batch: Import containing response evidence.
        subject: Pinned subject version.
        read: Findings, reader and context.
        family: Source family for the submission key.
        key: Unique native submission ID.
        role: Role of the source file in this batch.
        line: One-based source line.
    Raises:
        ValueError: Read is inconsistent with the subject or evidence.
    """
    positions = {
        row[0]
        for row in db.execute(
            "SELECT position FROM review_frame WHERE subject=?", (subject,)
        )
    }
    images = read.loss_images
    if (
        len(positions) < 2
        or (read.finding == "loss") != bool(images)
        or any(
            type(i) is not int or i - 2 not in positions or i - 1 not in positions
            for i in images
        )
        or images != sorted(set(images))
        or not all(s.strip() for s in (key, read.reviewer, read.context, read.recorded))
        or (read.kind != "human" and not read.model)
        or not db.execute(
            "SELECT 1 FROM evidence WHERE batch=? AND role=? AND sha256 IS NOT NULL",
            (batch, role),
        ).fetchone()
    ):
        raise ValueError("Invalid submission or loss images")
    submission = alias(db, family, "read", key)
    db.execute(
        "INSERT INTO review_read VALUES(NULL,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            batch,
            submission,
            subject,
            read.kind,
            read.reviewer,
            read.model,
            read.effort,
            read.prompt,
            read.recorded,
            read.context,
            read.blind,
            read.finding,
            canonical(images),
            read.confidence,
            canonical(read.raw),
            role,
            line,
        ),
    )
