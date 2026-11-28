"""csdv_core.download.arcgis_features — vector features of an ArcGIS service.

Reference layers that do not come from the pair model are kept by public
agencies behind ArcGIS REST services: the damage surveys of the National
Weather Service (tornado tracks and swaths), the harvest activity units of the
Forest Service (FACTS). :func:`query_features` reads the features of one layer
over a box, page by page, as a GeoDataFrame in EPSG:4326.

Inputs: the URL of a layer (``.../FeatureServer/1`` or ``.../MapServer/8``), an
EPSG:4326 box and an optional ``where`` clause. Output: a GeoDataFrame. Fields
whose name ends in ``date``, or that are listed in ``date_fields``, are turned
from epoch milliseconds into dates.

A request carries the box, the clause and a generic client name, nothing else.
"""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

#: Damage Assessment Toolkit of the National Weather Service. Layers: 0 damage
#: points, 1 tracks (lines), 2 swaths (polygons).
NWS_DAT_URL = (
    "https://services.dat.noaa.gov/arcgis/rest/services/"
    "nws_damageassessmenttoolkit/DamageViewer/FeatureServer"
)
#: Harvest activity units of the Forest Service (FACTS), all years.
FACTS_HARVEST_URL = (
    "https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_TimberHarvest_01/MapServer/8"
)

USER_AGENT = "python-requests"

__all__ = ["FACTS_HARVEST_URL", "NWS_DAT_URL", "query_features"]


def _get(url: str, params: dict[str, Any], attempts: int, timeout: float) -> Any:
    """One page of a query as parsed JSON, asked again after a failure."""
    import requests

    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(
                url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT}
            )
            response.raise_for_status()
            payload = response.json()
            if "error" in payload:
                raise RuntimeError(
                    f"The service answered with an error: {payload['error']}"
                )
            return payload
        except (requests.RequestException, ValueError) as error:
            if attempt == attempts:
                raise
            logger.warning(
                "Query failed (%s), attempt %d of %d", error, attempt, attempts
            )
            time.sleep(2.0 * attempt)
    raise AssertionError("unreachable")


def _exceeded(payload: dict[str, Any]) -> bool:
    """Whether the service says that more features follow this page."""
    return bool(
        payload.get("exceededTransferLimit")
        or (payload.get("properties") or {}).get("exceededTransferLimit")
    )


def query_features(
    layer_url: str,
    bbox_4326: tuple[float, float, float, float],
    *,
    where: str = "1=1",
    out_fields: str = "*",
    date_fields: tuple[str, ...] = (),
    page_size: int = 1000,
    attempts: int = 3,
    timeout: float = 120.0,
) -> Any:
    """Features of one layer that intersect ``bbox_4326``.

    Args:
        layer_url: URL of the layer, without ``/query``.
        bbox_4326: ``(west, south, east, north)`` in degrees.
        where: SQL clause of the service, for example
            ``"stormdate >= DATE '2022-06-21'"``.
        out_fields: Comma-separated field names, or ``*``.
        date_fields: Fields to read as dates besides those whose name ends in
            ``date``.
        page_size: Features asked for per request.
        attempts: Requests per page before giving up.
        timeout: Seconds per request.

    Returns:
        A GeoDataFrame in EPSG:4326, empty with a ``geometry`` column when
        nothing intersects the box.
    """
    import geopandas as gpd
    import pandas as pd

    params = {
        "where": where,
        "geometry": ",".join(f"{v:.6f}" for v in bbox_4326),
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": out_fields,
        "returnGeometry": "true",
        "outSR": "4326",
        "f": "geojson",
    }
    features: list[dict[str, Any]] = []
    while True:
        page = _get(
            f"{layer_url}/query",
            {**params, "resultOffset": len(features), "resultRecordCount": page_size},
            attempts,
            timeout,
        )
        got = page.get("features", [])
        features.extend(got)
        if not got or not (_exceeded(page) or len(got) >= page_size):
            break
    features = [f for f in features if f.get("geometry")]
    if not features:
        return gpd.GeoDataFrame({"geometry": []}, geometry="geometry", crs=4326)
    frame = gpd.GeoDataFrame.from_features(features, crs=4326)
    for column in frame.columns:
        if column == "geometry":
            continue
        if column.lower().endswith("date") or column in date_fields:
            frame[column] = pd.to_datetime(frame[column], unit="ms", errors="coerce")
    logger.info("%s: %d features", layer_url, len(frame))
    return frame
