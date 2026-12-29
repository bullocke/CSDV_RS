"""Record adjudication of one event across its window occurrences.

Inputs are a pinned source, read IDs and one explicit choice per window.
Outputs are immutable decisions and interval outcomes, never raster writes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from csdv_core.label.routing import DATE_DISPUTED, LOSS_OUTCOMES

from .catalog import Batch, canonical, ingest
from .reviews import init_reviews

logger = logging.getLogger(__name__)


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class Choice(_Record):
    """One exact interval edit or an explicit choice to retain a window."""

    window: str
    parent: str
    action: Literal["retain", "move", "exclude"]
    old: tuple[date, date] | None = None
    new: tuple[date, date] | None = None


class Decision(_Record):
    """Signed-off choices, or a deferral with no edits. Reads use batch digest and UUID."""

    id: UUID
    actor: str = Field(min_length=1)
    recorded: AwareDatetime
    rationale: str = Field(min_length=1)
    source: str
    unit: str
    candidate: str
    reads: tuple[tuple[str, UUID], ...] = Field(min_length=1)
    action: Literal["defer", "accept", "revise"]
    choices: tuple[Choice, ...] = Field(min_length=1)


@dataclass(frozen=True)
class Version:
    """A window's interpretation pinned to an occurrence and its ordered imagery."""

    occurrence: int
    window: str
    dates: tuple[str, ...]
    outcomes: tuple[str, ...]
    digest: str


def _schema(db):
    init_reviews(db)
    db.execute("""CREATE TABLE IF NOT EXISTS decision(
        id TEXT PRIMARY KEY NOT NULL, batch INTEGER NOT NULL UNIQUE REFERENCES batch,
        actor TEXT NOT NULL, recorded TEXT NOT NULL, rationale TEXT NOT NULL,
        action TEXT NOT NULL CHECK(action IN ('defer','accept','revise')))""")
    db.execute("""CREATE TABLE IF NOT EXISTS decision_read(
        decision TEXT NOT NULL REFERENCES decision, submission INTEGER NOT NULL REFERENCES review_read,
        PRIMARY KEY(decision,submission))""")
    db.execute("""CREATE TABLE IF NOT EXISTS label_version(
        id TEXT PRIMARY KEY NOT NULL, occurrence INTEGER NOT NULL REFERENCES occurrence,
        parent TEXT UNIQUE, decision TEXT REFERENCES decision,
        outcomes TEXT NOT NULL, UNIQUE(id,occurrence), UNIQUE(decision,occurrence),
        CHECK((parent IS NULL)=(decision IS NULL)),
        FOREIGN KEY(parent,occurrence) REFERENCES label_version(id,occurrence))""")
    db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS initial_version
        ON label_version(occurrence) WHERE parent IS NULL""")
    db.execute("""CREATE TABLE IF NOT EXISTS decision_target(
        decision TEXT NOT NULL REFERENCES decision, occurrence INTEGER NOT NULL,
        parent TEXT NOT NULL, choice TEXT NOT NULL, PRIMARY KEY(decision,occurrence),
        FOREIGN KEY(parent,occurrence) REFERENCES label_version(id,occurrence))""")
    db.execute("""CREATE VIEW IF NOT EXISTS version_interval AS
        SELECT v.id AS version,o.window,p.k,a.day AS start,z.day AS end,
               json_extract(v.outcomes,'$['||p.k||']') AS outcome
        FROM label_version v JOIN occurrence o ON o.id=v.occurrence
        JOIN pair p ON p.window=o.window JOIN acquisition a ON a.window=o.window AND a.position=p.k
        JOIN acquisition z ON z.window=o.window AND z.position=p.next_k""")
    for table in ("decision", "decision_read", "label_version", "decision_target"):
        for op in ("UPDATE", "DELETE"):
            db.execute(
                f"""CREATE TRIGGER IF NOT EXISTS keep_{table}_{op}
                BEFORE {op} ON {table} BEGIN SELECT RAISE(ABORT,'append a new version'); END"""
            )


def _digest(payload):
    return hashlib.sha256(canonical(payload).encode()).hexdigest()


def versions(
    db: sqlite3.Connection, source: str, unit: str, candidate: str
) -> list[Version]:
    """Return the current version of each exported occurrence without writing.

    Args:
        db: Coverage catalog.
        source: Label batch digest.
        unit: Native unit ID.
        candidate: Candidate ID within this unit.
    Returns:
        Ordered window versions, including previously unedited occurrences.
    Raises:
        ValueError: Missing, ambiguous or inconsistent source.
    """
    has_versions = db.execute(
        "SELECT 1 FROM sqlite_master WHERE name='label_version'"
    ).fetchone()
    rows = db.execute(
        """SELECT o.id,w.name,w.id,o.outcomes,o.intervals,o.event
        FROM occurrence o JOIN window w ON o.window=w.id JOIN batch b ON w.batch=b.id
        WHERE b.digest=? AND w.unit=? AND o.candidate=? ORDER BY w.name""",
        (source, unit, candidate),
    ).fetchall()
    if len({r[-1] for r in rows}) != 1:
        raise ValueError("Missing or ambiguous event")
    result = []
    for occurrence, name, window, raw, intervals, _ in rows:
        days = tuple(
            r[0]
            for r in db.execute(
                "SELECT day FROM acquisition WHERE window=? ORDER BY position",
                (window,),
            )
        )
        outcomes = tuple((raw or "").split("|"))
        if (
            len(days) != len(outcomes) + 1
            or sorted(set(days)) != list(days)
            or intervals
            != ",".join(
                f"{days[k]}_{days[k+1]}"
                for k, v in enumerate(outcomes)
                if v in LOSS_OUTCOMES
            )
        ):
            raise ValueError("Inconsistent source sequence")
        digest = _digest(["occurrence", source, unit, candidate, name, days, outcomes])
        if has_versions:
            tip = db.execute(
                """SELECT id,outcomes FROM label_version v WHERE occurrence=?
                AND NOT EXISTS(SELECT 1 FROM label_version c WHERE c.parent=v.id)""",
                (occurrence,),
            ).fetchone()
            if tip:
                digest = tip[0]
                outcomes = tuple(json.loads(tip[1]))
        result.append(Version(occurrence, name, days, outcomes, digest))
    return result


def revise(version: Version, choice: Choice) -> tuple[str, ...]:
    """Validate a full date pair and leave the vacated interval uncertain.

    Args:
        version: Pinned interpretation.
        choice: Change or explicit retention of this window.
    Returns:
        Full outcome sequence with all unrelated losses preserved.
    Raises:
        ValueError: Stale target, wrong dates, missing loss or occupied destination.
    """
    if choice.window != version.window or choice.parent != version.digest:
        raise ValueError("Stale window version")
    if (choice.old is not None) != (choice.action != "retain") or (
        choice.new is not None
    ) != (choice.action == "move"):
        raise ValueError("Inconsistent date choice")
    if choice.action == "retain":
        return version.outcomes
    days = [date.fromisoformat(d) for d in version.dates]
    pairs = list(zip(days[:-1], days[1:], strict=True))
    if choice.old not in pairs or (choice.new and choice.new not in pairs):
        raise ValueError("Expected consecutive acquisition dates")
    old = pairs.index(choice.old)
    values = list(version.outcomes)
    if values[old] not in LOSS_OUTCOMES:
        raise ValueError("No loss at source interval")
    if choice.new:
        new = pairs.index(choice.new)
        if values[new] != DATE_DISPUTED:
            raise ValueError("Destination is not a disputed date")
        values[new] = values[old]
    values[old] = DATE_DISPUTED
    return tuple(values)


def _load(db, batch, d):
    _schema(db)
    current = versions(db, d.source, d.unit, d.candidate)
    choices = {c.window: c for c in d.choices}
    if len(choices) != len(d.choices) or set(choices) != {v.window for v in current}:
        raise ValueError("Require one choice per affected window")
    if any(c.action != "retain" for c in d.choices) != (d.action == "revise"):
        raise ValueError("Decision and edits disagree")
    uid = str(d.id)
    db.execute(
        "INSERT INTO decision VALUES(?,?,?,?,?,?)",
        (uid, batch, d.actor, d.recorded.isoformat(), d.rationale, d.action),
    )
    for digest, submission in d.reads:
        match = db.execute(
            """SELECT r.id,s.occurrence FROM review_read r
            JOIN batch b ON b.id=r.batch JOIN alias a ON a.id=r.submission
            JOIN review_subject s ON s.id=r.subject WHERE b.digest=? AND a.public_id=?""",
            (digest, str(submission)),
        ).fetchone()
        if not match or match[1] not in {v.occurrence for v in current}:
            raise ValueError("Read does not belong to this event and snapshot")
        db.execute("INSERT INTO decision_read VALUES(?,?)", (uid, match[0]))
    for v in current:
        choice = choices[v.window]
        revised = revise(v, choice)
        db.execute(
            """INSERT INTO label_version VALUES(?,?,NULL,NULL,?)
            ON CONFLICT(id) DO NOTHING""",
            (v.digest, v.occurrence, canonical(v.outcomes)),
        )
        db.execute(
            "INSERT INTO decision_target VALUES(?,?,?,?)",
            (uid, v.occurrence, v.digest, canonical(choice.model_dump(mode="json"))),
        )
        if revised != v.outcomes:
            key = _digest([v.digest, d.model_dump(mode="json"), revised])
            db.execute(
                "INSERT INTO label_version VALUES(?,?,?,?,?)",
                (key, v.occurrence, v.digest, uid, canonical(revised)),
            )


def record_decision(db: sqlite3.Connection, decision: Decision, revision: str) -> Batch:
    """Append one adjudication atomically. A decision cannot apply masks.

    Args:
        db: Catalog outside a transaction.
        decision: Independently authorized record or a fixture in a test catalog.
        revision: Code revision at import.
    Returns:
        Batch identity. Back up the catalog after every new batch.
    Raises:
        ValueError: Invalid evidence, timing, scope or version.
        sqlite3.IntegrityError: Reused decision ID with changed content.
    """
    return ingest(
        db,
        Path("."),
        "decision/" + str(decision.id),
        {},
        dict(importer="date-1", record=decision.model_dump(mode="json")),
        revision,
        lambda conn, batch: _load(conn, batch, decision),
    )
