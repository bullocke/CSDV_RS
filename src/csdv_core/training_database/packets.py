"""Build neutral packets from catalog images and validate a reader's response.

Inputs are a private subject key and verified frame assets. Outputs are public
packet bytes and structured findings. No labels, answers or maps are queried.
"""

from __future__ import annotations

import hashlib
import io
import logging
import sqlite3
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from .catalog import canonical

logger = logging.getLogger(__name__)
PROMPT = """Read every date in order. Judge live forest canopy loss TARGET.
Consider season, shadows, haze, registration, prior openings and regrowth.
Describe the earlier forest, evidence, affected extent and persistence, and
a competing interpretation. Separate visible treatment from initiating cause.
Use unsure if necessary. Give every distinct loss interval by the one-based
number of the first picture showing that loss (2 or later). Use an empty list
for none or unsure. Return only JSON following the response schema. Copy the
token from this packet. Use only these pictures and instructions."""


class Finding(BaseModel):
    """Fields shared by a person and a model before any context is revealed."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    token: str
    forest_before: Literal["yes", "no", "unsure"]
    finding: Literal["loss", "none", "unsure"]
    loss_images: list[int] = Field(description="Sorted unique later image numbers")
    treatment: str = Field(min_length=1)
    cause: str = Field(min_length=1)
    extent: str = Field(min_length=1)
    persistence: str = Field(min_length=1)
    evidence: str = Field(min_length=1)
    alternative: str = Field(min_length=1)
    confidence: Literal["low", "medium", "high"]
    uncertainty: str = Field(min_length=1)
    proposal: str | None = None

    def check(self, token: str, count: int) -> None:
        """Reject a different packet or an impossible interval sequence."""
        if (
            self.token != token
            or bool(self.loss_images) != (self.finding == "loss")
            or self.loss_images != sorted(set(self.loss_images))
            or any(not 2 <= i <= count for i in self.loss_images)
        ):
            raise ValueError("Wrong token or inconsistent loss images")


def _check_sequence(db: sqlite3.Connection, subject: int) -> None:
    """Block incomplete sequences and targets rendered separately by a viewer."""
    row = db.execute(
        """SELECT json_extract(b.settings,'$.separate_overlay'),
           (SELECT count(*) FROM acquisition a WHERE a.window=s.window),
           (SELECT count(*) FROM review_frame f WHERE f.subject=s.id)
           FROM review_subject s JOIN batch b ON b.id=s.batch WHERE s.id=?""",
        (subject,),
    ).fetchone()
    if not row or row[0] or row[1] != row[2] or row[2] < 2:
        raise ValueError("Blind packets require a complete, self-contained sequence")


def packet_files(
    db: sqlite3.Connection, root: Path, subject: int, token: str
) -> dict[str, bytes]:
    """Render one neutral packet without carrying over image file metadata.

    Args:
        db: Controller's catalog.
        root: Base for catalog evidence paths.
        subject: Pinned subject, with curated RGB images free of label overlays.
        token: Random assignment identifier.
    Returns:
        Neutral filenames and their bytes.
    Raises:
        ValueError: Input sequence or file hash fails validation.
    """
    _check_sequence(db, subject)
    rows = db.execute(
        """SELECT f.position,a.day,e.path,e.sha256,f.width,f.height,
           s.candidate IS NOT NULL FROM review_frame f
           JOIN acquisition a USING(window,position)
           JOIN review_subject s ON s.id=f.subject
           JOIN evidence e ON e.batch=f.batch AND e.role=f.role
           WHERE f.subject=? ORDER BY f.position""",
        (subject,),
    ).fetchall()
    files = {}
    pictures = []
    for i, (pos, day, path, sha, width, height, _outlined) in enumerate(rows):
        data = (root / path).read_bytes()
        if pos != i or hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("Changed picture or sequence")
        with Image.open(io.BytesIO(data)) as source:
            if source.size != (width, height) or source.mode != "RGB":
                raise ValueError("Expected the registered RGB picture")
            clean = Image.frombytes("RGB", source.size, source.tobytes())
        buffer = io.BytesIO()
        clean.save(buffer, format="PNG")
        name = f"{i+1:03d}.png"
        files[name] = buffer.getvalue()
        pictures.append(
            dict(
                image=i + 1,
                file=name,
                date=day,
                width=width,
                height=height,
                sha256=hashlib.sha256(files[name]).hexdigest(),
            )
        )
    target = "inside the yellow outline" if rows[0][-1] else "across the whole scene"
    files["packet.json"] = canonical(
        dict(
            token=token,
            prompt=PROMPT.replace("TARGET", target),
            version="blind-1",
            pictures=pictures,
            response=Finding.model_json_schema(),
        )
    ).encode()
    return files
