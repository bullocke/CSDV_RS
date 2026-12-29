"""Small synthetic label snapshots, with disputed windows and distinct owners."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from functools import partial

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Polygon

from csdv_core.training_database.catalog import connect, ingest
from csdv_core.training_database.labels import load_labels


def test_window_conflict_and_reserved_place(tmp_path):
    paths = {k: tmp_path / k for k in ["windows", "units", "intervals", "chips"]}
    paths["windows"].write_text("unit,window_id\nq,w1\nq,w2\n")
    paths["units"].write_text("unit\nq\nempty\n")
    paths["locations"] = tmp_path / "locations"
    paths["locations"].write_text("unit,context\nother,context only\n")
    gpkg = paths["labels"] = tmp_path / "labels.gpkg"
    days = ["2015-06-01", "2017-06-01", "2019-06-01"]
    events = gpd.GeoDataFrame(
        {
            "window_id": ["w1", "w2"],
            "candidate_ids": ["id"] * 2,
            "event_id": ["first", "second"],
            "agent": ["wind", "harvest"],
            "severity": ["partial"] * 2,
            "unit": ["q"] * 2,
            "loss_intervals": ["_".join(days[:2]), "_".join(days[1:])],
            "outcomes": ["loss|open", "intact|loss"],
        },
        geometry=[Polygon([(0, 0), (1, 1), (1, 0), (0, 1)])] * 2,
        crs=5070,
    )
    events.to_file(gpkg, layer="events")
    with closing(sqlite3.connect(gpkg)) as conn, conn:
        conn.execute(
            "CREATE TABLE acquisitions(fid INTEGER PRIMARY KEY,window_id,unit,year,acquisition_date,native_m,naip_source,item_ids)"
        )
        conn.executemany(
            "INSERT INTO acquisitions VALUES(NULL,?,'q',?,?,1,'local','item')",
            [(win, int(d[:4]), d) for win in ["w1", "w2"] for d in days],
        )
    chips = pd.DataFrame(
        [
            dict(
                chip_id="chip",
                window_id="w1",
                unit="q",
                epsg=5070,
                dates=json.dumps(days),
                pixels=4,
                bounds="[0,0,2,2]",
                background="[0,0]",
                partial="[1,0]",
                full="[0,0]",
            )
        ]
    )
    chips.to_parquet(paths["chips"])
    with closing(connect(tmp_path / "catalog")) as db:

        def run():
            return ingest(
                db,
                tmp_path,
                "round1",
                paths,
                {},
                "r",
                partial(load_labels, paths=paths, family="r1", reserved={"q"}),
            )

        run()
        assert db.execute(
            "SELECT windows,date_dispute,cause_dispute FROM conflict"
        ).fetchall() == [(2, 1, 1)]
        assert db.execute(
            "SELECT role,window_id,partial,ignored FROM coverage ORDER BY k"
        ).fetchall() == [("test", "w1", 1, 3), ("test", "w1", 0, 4)]
        assert db.execute("SELECT count(*) FROM place").fetchone() == (2,)
        assert db.execute(
            "SELECT count(*) FROM occurrence WHERE valid=0 AND original!=geometry"
        ).fetchone() == (2,)
        assert db.execute("SELECT count(*) FROM event_index").fetchone() == (2,)
        chips["dates"] = json.dumps(days[::-1])
        chips.to_parquet(paths["chips"])
        with pytest.raises(ValueError, match="dates"):
            run()
        assert db.execute("SELECT count(*) FROM batch").fetchone() == (1,)
