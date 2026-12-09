"""Tests for causes set after the verdicts."""

from __future__ import annotations

from pathlib import Path

import pytest

from csdv_core.config import load_label
from csdv_core.label.cause import (
    CauseOverride,
    apply_cause_override,
    read_cause_overrides,
)
from csdv_core.label.routing import Routed


def _routed(agent: str | None = "harvest", first: int | None = 1) -> Routed:
    return Routed(
        status="accepted" if first is not None else "rejected",
        outcomes=["intact", "loss_full"] if first is not None else ["intact"] * 2,
        first_loss=first,
        change_type="clearcut" if agent == "harvest" else None,
        agent=agent,
        change_types=("clearcut", "clearcut"),
    )


def test_the_table_is_read_by_candidate(tmp_path: Path) -> None:
    path = tmp_path / "cause_overrides.csv"
    path.write_text(
        "# causes asked again with the storm stated\n"
        "cand_id,agent,agent_source,salvage,agent_plain\n"
        "a-1,wind,storm_context,,harvest\n"
        "a-2,,reader,,conversion\n"
        ",wind,reader,,\n"
    )
    assert read_cause_overrides(path) == {
        "a-1": CauseOverride("wind", "storm_context"),
        "a-2": CauseOverride(None, "reader"),
    }


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("cand_id,agent\na-1,wind\n", "lacks the columns"),
        ("cand_id,agent,agent_source\na-1,wind,x\na-1,fire,x\n", "twice"),
        ("cand_id,agent,agent_source\na-1,tornado,x\n", "unknown agent"),
        ("cand_id,agent,agent_source\na-1,wind,\n", "no agent_source"),
        (
            "cand_id,agent,agent_source,when_agent\na-1,,x,tornado\n",
            "unknown when_agent",
        ),
    ],
)
def test_a_faulty_table_is_refused(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "cause_overrides.csv"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        read_cause_overrides(path)


def test_an_agreed_cause_is_replaced_and_the_loss_is_kept() -> None:
    routed = _routed()
    out = apply_cause_override(routed, CauseOverride("wind", "storm_context"))
    assert out.agent == "wind" and out.agent_source == "storm_context"
    assert out.outcomes == routed.outcomes and out.first_loss == routed.first_loss
    assert out.status == "accepted" and out.change_types == routed.change_types
    # The input is not changed.
    assert routed.agent == "harvest" and routed.agent_source is None


def test_cases_that_are_left_alone() -> None:
    same = _routed()
    assert apply_cause_override(same, CauseOverride("harvest", "reader")) is same
    no_loss = _routed(agent=None, first=None)
    assert apply_cause_override(no_loss, CauseOverride("wind", "reader")) is no_loss


def test_a_loss_can_be_left_without_a_cause() -> None:
    out = apply_cause_override(_routed(), CauseOverride(None, "reader"))
    assert out.agent is None and out.agent_source == "reader"


def test_a_row_can_be_for_one_cause_of_the_verdicts(tmp_path: Path) -> None:
    path = tmp_path / "cause_overrides.csv"
    path.write_text(
        "cand_id,agent,agent_source,salvage,agent_plain,when_agent\n"
        "a-1,,off_track_500m,,,wind\n"
        "a-2,wind,reader,,,\n"
    )
    table = read_cause_overrides(path)
    assert table["a-1"] == CauseOverride(None, "off_track_500m", "wind")
    assert table["a-2"] == CauseOverride("wind", "reader")
    # Wind far from the track loses its cause. A harvest there keeps it.
    wind = apply_cause_override(_routed(agent="wind"), table["a-1"])
    assert wind.agent is None and wind.agent_source == "off_track_500m"
    assert wind.first_loss == 1
    harvest = _routed()
    assert apply_cause_override(harvest, table["a-1"]) is harvest
    unknown = _routed(agent=None)
    assert apply_cause_override(unknown, table["a-1"]) is unknown


def test_config_has_the_table_off_by_default() -> None:
    assert load_label().routing.cause_overrides is None
