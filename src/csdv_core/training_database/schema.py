"""Initial SQLite schema. Input is a new database, output is empty tables."""

from __future__ import annotations

SCHEMA = """
CREATE TABLE metadata(version INTEGER, namespace TEXT);
CREATE TABLE batch(
 id INTEGER PRIMARY KEY, name TEXT NOT NULL, digest TEXT NOT NULL UNIQUE,
 settings TEXT NOT NULL, revision TEXT NOT NULL, previous INTEGER REFERENCES batch,
 captured TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), rows_added INTEGER
);
CREATE TABLE asset(sha256 TEXT PRIMARY KEY, bytes INTEGER NOT NULL);
CREATE TABLE evidence(
 batch INTEGER REFERENCES batch, role TEXT, path TEXT NOT NULL, sha256 TEXT REFERENCES asset,
 PRIMARY KEY(batch,role)
);
CREATE TABLE issue(batch INTEGER REFERENCES batch, subject TEXT, reason TEXT,
 PRIMARY KEY(batch,subject,reason));
CREATE TABLE alias(
 id INTEGER PRIMARY KEY, public_id TEXT UNIQUE NOT NULL, family TEXT NOT NULL,
 kind TEXT NOT NULL, native TEXT NOT NULL, UNIQUE(family,kind,native)
);
CREATE TABLE place(
 batch INTEGER REFERENCES batch, unit TEXT, identity INTEGER NOT NULL REFERENCES alias,
 role TEXT NOT NULL, holdout_with TEXT, site TEXT, location TEXT, PRIMARY KEY(batch,unit)
);
CREATE TABLE window(
 id INTEGER PRIMARY KEY, batch INTEGER NOT NULL, unit TEXT NOT NULL, name TEXT NOT NULL,
 properties TEXT NOT NULL, UNIQUE(batch,name), FOREIGN KEY(batch,unit) REFERENCES place
);
CREATE TABLE acquisition(
 window INTEGER REFERENCES window, position INTEGER, day TEXT NOT NULL,
 year INTEGER, native_m REAL, source TEXT, items TEXT, fid INTEGER, stack TEXT,
 PRIMARY KEY(window,position), UNIQUE(window,day)
);
CREATE TABLE pair(
 window INTEGER, k INTEGER, next_k INTEGER NOT NULL CHECK(next_k=k+1),
 days INTEGER NOT NULL CHECK(days>0), shares TEXT, PRIMARY KEY(window,k),
 FOREIGN KEY(window,k) REFERENCES acquisition,
 FOREIGN KEY(window,next_k) REFERENCES acquisition
);
CREATE TABLE chip(
 id INTEGER PRIMARY KEY, batch INTEGER NOT NULL REFERENCES batch, native TEXT NOT NULL,
 window INTEGER NOT NULL REFERENCES window, epsg INTEGER NOT NULL, bounds TEXT NOT NULL,
 pixels INTEGER NOT NULL CHECK(pixels>0), raw TEXT NOT NULL,
 UNIQUE(batch,native), UNIQUE(id,window)
);
CREATE TRIGGER owner BEFORE INSERT ON chip
 WHEN (SELECT batch FROM window WHERE id=new.window) != new.batch
 BEGIN SELECT RAISE(ABORT,'wrong chip owner'); END;
CREATE TABLE sample(
 id INTEGER PRIMARY KEY, chip INTEGER NOT NULL, window INTEGER NOT NULL, k INTEGER NOT NULL,
 background INTEGER NOT NULL CHECK(background>=0), partial INTEGER NOT NULL CHECK(partial>=0),
 full INTEGER NOT NULL CHECK(full>=0), ignored INTEGER NOT NULL CHECK(ignored>=0),
 UNIQUE(chip,k), FOREIGN KEY(chip,window) REFERENCES chip(id,window),
 FOREIGN KEY(window,k) REFERENCES pair
);
CREATE TABLE component(
 sample INTEGER REFERENCES sample, change INTEGER, reason INTEGER, agent INTEGER,
 forest_a INTEGER, forest_b INTEGER, pixels INTEGER NOT NULL CHECK(pixels>0),
 PRIMARY KEY(sample,change,reason,agent,forest_a,forest_b)
);
CREATE TABLE occurrence(
 id INTEGER PRIMARY KEY, window INTEGER NOT NULL REFERENCES window,
 event INTEGER NOT NULL REFERENCES alias, candidate TEXT NOT NULL, exported TEXT NOT NULL,
 fid INTEGER NOT NULL, outcomes TEXT, intervals TEXT NOT NULL, severity TEXT, agent TEXT,
 raw TEXT NOT NULL, original BLOB, epsg INTEGER NOT NULL, geometry BLOB,
 valid INTEGER, area_delta_m2 REAL, method TEXT, UNIQUE(window,event)
);
CREATE VIRTUAL TABLE event_index USING rtree(id,xmin,xmax,ymin,ymax);
CREATE INDEX occurrences_by_event ON occurrence(event);
CREATE INDEX chip_owner ON chip(window);
CREATE VIEW conflict AS
 SELECT w.batch,o.event,min(o.candidate) AS candidate,count(*) AS windows,
 count(DISTINCT json_quote(outcomes))>1 AS outcome_dispute,
 count(DISTINCT intervals)>1 AS date_dispute,
 count(DISTINCT json_quote(severity))>1 AS severity_dispute,
 count(DISTINCT json_quote(agent))>1 AS cause_dispute
 FROM occurrence o JOIN window w ON w.id=o.window GROUP BY w.batch,o.event;
CREATE VIEW coverage AS
 SELECT b.id AS batch,b.name AS run,p.unit,p.role,w.name AS window_id,
 c.native AS chip_id,s.id AS sample,s.k,a.day AS date_a,z.day AS date_b,
 json_extract(a.stack,'$.mixed_dates') AS mixed_a,
 json_extract(z.stack,'$.mixed_dates') AS mixed_b,
 c.pixels,s.background,s.partial,s.full,s.ignored
 FROM sample s JOIN chip c ON c.id=s.chip JOIN batch b ON b.id=c.batch
 JOIN window w ON w.id=c.window JOIN place p ON p.batch=b.id AND p.unit=w.unit
 JOIN acquisition a ON a.window=w.id AND a.position=s.k
 JOIN acquisition z ON z.window=w.id AND z.position=s.k+1;
CREATE TABLE merge_source(
 batch INTEGER REFERENCES batch, name TEXT, position INTEGER, alias TEXT NOT NULL,
 source INTEGER NOT NULL REFERENCES batch, PRIMARY KEY(batch,name,position),
 UNIQUE(batch,name,alias)
);
CREATE TABLE job(
 batch INTEGER REFERENCES batch, name TEXT, plan_file TEXT, plan TEXT, config TEXT,
 staged TEXT, checkpoint TEXT, log TEXT, table_check TEXT, PRIMARY KEY(batch,name)
);
CREATE TABLE unit_split(
 batch INTEGER, job TEXT, unit TEXT, side TEXT, PRIMARY KEY(batch,job,unit,side),
 FOREIGN KEY(batch,job) REFERENCES job
);
CREATE TABLE chip_split(
 batch INTEGER, job TEXT, chip TEXT, side TEXT NOT NULL, PRIMARY KEY(batch,job,chip),
 FOREIGN KEY(batch,job) REFERENCES job
);
CREATE TABLE membership(
 batch INTEGER REFERENCES batch, job_batch INTEGER NOT NULL, job TEXT NOT NULL,
 chip INTEGER NOT NULL REFERENCES chip, alias TEXT NOT NULL, proxy INTEGER NOT NULL,
 side TEXT NOT NULL, PRIMARY KEY(batch,chip), FOREIGN KEY(job_batch,job) REFERENCES job
);
CREATE TABLE draw(
 batch INTEGER REFERENCES batch, sample INTEGER REFERENCES sample,
 eligible INTEGER NOT NULL, probability REAL NOT NULL CHECK(probability BETWEEN 0 AND 1),
 PRIMARY KEY(batch,sample)
);
"""
