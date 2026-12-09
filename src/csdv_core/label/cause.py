"""csdv_core.label.cause: a cause set after the verdicts, by candidate.

The two vision models give the cause of a loss from the images alone. Two
later sources know more: the same models asked again with an event stated
(:func:`csdv_core.label.requests.storm_context`), and a reader. Their causes
come in as a table, one row per candidate, and replace the cause of the
verdicts in the build. Unlike the fire rule (:mod:`csdv_core.label.fire`)
the table may replace a cause the two models agreed on: on six tornado
tracks they agreed on harvest or clearing for damage that a reader, and the
same models once told of the storm, called wind (2026-12-01).

The loss label, its date and its outline are never changed. A candidate
without an agreed loss keeps its outcome whatever the table says.

Columns of the table: ``cand_id``, ``agent`` (one of
:data:`csdv_core.label.verdicts.AGENT_CODES`, or empty for a loss whose
cause is not known), ``agent_source`` (what set it, for example
``storm_context`` or ``reader``). An optional column ``when_agent`` makes a
row conditional: it applies only where the verdicts gave that cause. A rule
can then be written before the verdicts exist, for example "wind far from the
surveyed track gets no cause" as rows with an empty ``agent`` and
``when_agent`` wind, which leave a harvest or a clearing as the models named
it. Two more columns are kept for the record and not used by the build:
``salvage`` (1 where a reader saw the damage salvaged before the image) and
``agent_plain`` (the cause without the event stated).
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, replace
from pathlib import Path

from csdv_core.label.routing import Routed
from csdv_core.label.verdicts import AGENT_CODES

logger = logging.getLogger(__name__)

__all__ = ["CauseOverride", "apply_cause_override", "read_cause_overrides"]


@dataclass(frozen=True)
class CauseOverride:
    """The cause of one candidate.

    Attributes:
        agent: Agent group, or None when the cause is not known.
        source: What set it.
        when: The cause of the verdicts that the row applies to, or None
            when it applies whatever they gave.
    """

    agent: str | None
    source: str
    when: str | None = None


def read_cause_overrides(path: Path | str) -> dict[str, CauseOverride]:
    """Read a table of causes, keyed by candidate ID.

    Raises:
        ValueError: If a column is missing, a candidate is listed twice, an
            agent or a ``when_agent`` is not a known group, or a row names
            no source.
    """
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as fh:
        lines = [line for line in fh if not line.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    missing = {"cand_id", "agent", "agent_source"} - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"{path} lacks the columns {sorted(missing)}")
    out: dict[str, CauseOverride] = {}
    for row in reader:
        cand_id = (row.get("cand_id") or "").strip()
        if not cand_id:
            continue
        if cand_id in out:
            raise ValueError(f"{path} lists {cand_id} twice")
        agent = (row.get("agent") or "").strip()
        if agent and agent not in AGENT_CODES:
            raise ValueError(f"{path}: {cand_id} has the unknown agent {agent!r}")
        source = (row.get("agent_source") or "").strip()
        if not source:
            raise ValueError(f"{path}: {cand_id} names no agent_source")
        when = (row.get("when_agent") or "").strip()
        if when and when not in AGENT_CODES:
            raise ValueError(f"{path}: {cand_id} has the unknown when_agent {when!r}")
        out[cand_id] = CauseOverride(agent or None, source, when or None)
    return out


def apply_cause_override(routed: Routed, override: CauseOverride) -> Routed:
    """``routed`` with the cause of the table, when it has an agreed loss.

    Returns:
        ``routed`` unchanged when the models agreed on no loss, when the
        table gives the cause the models already agreed on, or when the row
        is for another cause than theirs (``when``). Otherwise a copy with
        ``agent`` and ``agent_source`` set. The change type stays what the
        models gave.
    """
    if routed.first_loss is None:
        return routed
    if override.when is not None and routed.agent != override.when:
        return routed
    if routed.agent == override.agent and routed.agent is not None:
        return routed
    return replace(routed, agent=override.agent, agent_source=override.source)
