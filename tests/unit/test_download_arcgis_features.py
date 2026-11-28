"""Tests for the reader of ArcGIS feature layers. No network calls."""

from __future__ import annotations

from typing import Any

import pytest
import requests

from csdv_core.download import arcgis_features
from csdv_core.download.arcgis_features import query_features

BOX = (-87.0, 38.25, -86.0, 39.5)


class _Response:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._payload


def _feature(i: int) -> dict[str, Any]:
    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [-86.5 + i * 0.01, 39.0]},
        "properties": {"objectid": i, "stormdate": 1747353600000, "efscale": "EF2"},
    }


def _service(monkeypatch: pytest.MonkeyPatch, n: int, cap: int) -> list[dict[str, Any]]:
    """A fake layer of ``n`` points that returns at most ``cap`` per request."""
    calls: list[dict[str, Any]] = []

    def fake_get(url: str, params: dict[str, Any], **kwargs: Any) -> _Response:
        calls.append({"url": url, "params": dict(params), **kwargs})
        start = int(params["resultOffset"])
        stop = min(start + min(cap, int(params["resultRecordCount"])), n)
        payload: dict[str, Any] = {
            "type": "FeatureCollection",
            "features": [_feature(i) for i in range(start, stop)],
        }
        if stop < n:
            payload["properties"] = {"exceededTransferLimit": True}
        return _Response(payload)

    monkeypatch.setattr(requests, "get", fake_get)
    return calls


def test_pages_are_read_until_the_service_has_no_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _service(monkeypatch, n=5, cap=2)
    frame = query_features("https://example.org/FeatureServer/1", BOX, where="a = 1")
    assert list(frame["objectid"]) == [0, 1, 2, 3, 4]
    assert [c["params"]["resultOffset"] for c in calls] == [0, 2, 4]
    assert calls[0]["url"].endswith("/FeatureServer/1/query")
    assert calls[0]["params"]["where"] == "a = 1"
    assert calls[0]["params"]["geometry"] == "-87.000000,38.250000,-86.000000,39.500000"
    assert calls[0]["headers"]["User-Agent"] == arcgis_features.USER_AGENT
    assert frame.crs.to_epsg() == 4326


def test_date_fields_become_dates(monkeypatch: pytest.MonkeyPatch) -> None:
    _service(monkeypatch, n=1, cap=10)
    frame = query_features("https://example.org/FeatureServer/1", BOX)
    assert str(frame["stormdate"].iloc[0].date()) == "2025-05-16"


def test_an_empty_box_gives_an_empty_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    _service(monkeypatch, n=0, cap=10)
    frame = query_features("https://example.org/FeatureServer/1", BOX)
    assert len(frame) == 0
    assert "geometry" in frame.columns


def test_an_error_of_the_service_is_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        requests,
        "get",
        lambda *a, **k: _Response({"error": {"code": 400, "message": "bad where"}}),
    )
    with pytest.raises(RuntimeError, match="bad where"):
        query_features("https://example.org/FeatureServer/1", BOX, attempts=1)
