# Recovery records: what stood on a patch and what has grown since

`csdv recovery` follows every mapped disturbance patch through the image years of the public NAIP-CHM archive. For each patch and year it records height, cover, gaps, crowns and biomass, split into the canopy that stayed, the new gap and the gaps that were there before. The records are tables in a release folder. A release can be read over the web, shown on a page and loaded into a MySQL database, where the disturbance protocol appears as a form.

## The tables

| Table | One row per | Holds |
|---|---|---|
| `patches` | patch | The patch as mapped (cause, interval, area, outline), its window of dates, the split into parts, and the state before, after and at the last image year |
| `patch_years` | patch and image year | Height, cover, gaps, crowns and biomass of the whole patch and of each part, the reference forest around it, and the values relative to that forest |
| `runs` | run | Code versions, settings and costs of the run that made the rows |
| `sites` | patch | Where the patch lies: terrain, soil, climate, water, roads, land cover, ownership and earlier disturbance |
| `patch_shots` | patch and GEDI shot | Every GEDI shot whose footprint touches the patch, with what the height model shows inside the footprint in the nearest image year |
| `dates` | patch | The window of dates of `csdv dating`, or why the patch has none |

`sites`, `patch_shots` and `dates` are in a release when their inputs were given. The key of a patch is `(layer, patch_id)`. The layer names the block and the model that mapped it, such as `indiana__wind_c_s1`.

Every column has a unit and a definition in `src/csdv_core/config/recovery_columns.yaml`, and `csdv recovery columns` prints them. The `form` entry of a column names the field of the disturbance protocol that it fills. A release carries the same list as `columns.csv`.

## The parts of a patch

A patch is split once, between the image year before the loss and the first year after it.

| Part | Rule |
|---|---|
| Residual canopy | Canopy before the loss that kept at least half of its height (`resid_keep_fraction`), after the two flights were scaled by the forest around the patch |
| New gap | Canopy before the loss that fell below half of its height. The share that fell but still counts as canopy is in `lowered_frac` |
| Pre-existing gap | Ground that was not canopy before the loss |

Each part is then followed on its own through the later years (`resid_*`, `newgap_*` and `oldgap_*` in `patch_years`). `canopy_loss_frac` is the share of the former canopy that became new gap. The records store this share and no class. Whether a loss counts as stand-replacing is decided in the form of the database, by a cutoff that can be changed without a new run.

The reference forest is the canopy outside every patch within a ring around the patch. Heights and cover of a patch are divided by it (`rel_height`, `rel_cover`), which removes most of the difference between flights. Biomass has a reference of its own, the crowns of forest 10 to 25 m from the patch (`ref_agb_mg_ha`, `rel_agb`).

## Running it

A run has three steps per quad, and a fourth that closes it. The cluster wrapper chains them (`scripts/chpc/recovery.sh run FOLDER --release NAME`, see its header and `docs/workflow_chpc.md`). By hand:

```bash
# 1. Which quads are left, and the run ID
csdv recovery units --patches patches.gpkg --store heights/ --runs runs/

# 2. Height models of one quad, every archive year (needs the internet)
csdv recovery fetch --patches patches.gpkg --store heights/ --unit q3908662

# 3. Crowns, metrics and table parts of the quad (no internet)
csdv recovery compute --patches patches.gpkg --store heights/ --runs runs/ \
    --unit q3908662 --biomes resolve_biomes_conus.parquet --gedi gedi/l2a_v003

# 4. The release
csdv recovery release indiana_v3 --run runs/<run_id> --out releases/ \
    --dates dates.parquet --sites sites.parquet
```

A quad of ten image years reads about 4 GB from the archive and takes about half an hour on one core, most of it crown segmentation. The run ID ends in a key made from the settings, the column list and the code that the results depend on. New code writes to a new run folder, so a release never mixes two versions.

`--gedi` names a folder with one Parquet file of shots per quad (`shot_number`, `time`, `lon`, `lat`). Without it the run writes no `patch_shots`. `--dates` and `--sites` take tables that were made apart from the run, and the release keeps the rows of its own patches.

## The site table

The site table needs no height models. Its values come from public layers: 3DEP elevation at 10 m, gNATSGO soil map units with the attributes of USDA Soil Data Access, PRISM climate normals 1991 to 2020, the National Hydrography Dataset, the National Wetlands Inventory, TIGER roads, Annual NLCD, Global Forest Change, PAD-US and MTBS. The pure functions that reduce a layer to a value per patch are in `csdv_core.recovery.site`. Reading the layers is still done by scripts outside the library.

Three columns differ from the protocol and say so in their definition. `forest_frac_500m` uses the forest of NLCD in the year before the loss, not the forest mask of the mapping run. `prior_dist_count` is 0 or 1, because Global Forest Change holds one loss per pixel and starts in 2001. `site_type` is empty until a site type classification is available.

## The database

```bash
csdv recovery database releases/indiana_v3 --database csdv \
    --host HOST --user USER --defaults-file ~/.my.cnf
```

The command needs the `mysql` client and a database that exists. The password comes from the option file or from the variable `MYSQL_PWD`, never from the command line. It does four things.

1. **Tables.** It makes the tables of the release, with unit and definition as the comment of every column, and replaces the rows of the release's patch layers. Rows of other layers stay. After a change of columns, `--fresh` drops the tables first.
2. **The form.** It builds the disturbance protocol as eight views in the protocol's field names: `form_ais_polygon`, `form_site_context`, `form_pre_disturbance`, `form_post_disturbance`, `form_monitoring`, `form_components`, `form_classification` and `form_data_provenance`. The table `form_fields` lists every field with the expression that fills it and its state.
3. **A summary.** The view `patch_summary` has one row per patch with what to read first: cause, dates, area, share of canopy lost, and relative height by image year.
4. **Review tables.** It makes `review_patches` where it is missing and never drops or empties it.

`--sql-only FOLDER` writes the statements to `load.sql` and sends nothing. `--inserts` sends rows as `INSERT` statements, for a server that refuses `LOAD DATA LOCAL INFILE`.

### States of a field

| State | Meaning |
|---|---|
| `filled` | The column holds what the protocol defines |
| `differs` | The records measure something else, and the note says what |
| `revise` | The records hold what the mapping gives, and the protocol's definition is the one to change |
| `waits` | No value yet, for the reason in the note |
| `review` | A reviewer enters the value in `review_patches` |
| `missing` | No column in the records |

The form is defined in `src/csdv_core/config/recovery_form.yaml`: the fields in the protocol's order, each with its SQL expression, state and note. To change where a field comes from, edit that file and load again. The cutoff between a stand-replacing and a partial loss is the setting `stand_replacing_frac` of that file (0.75 of the former canopy). `--stand-replacing` sets another value for one database.

### Entries of a reviewer

A reviewer writes to `review_patches` with any MySQL client:

```sql
INSERT INTO review_patches (layer, patch_id, traj_class_reviewed, review_notes, qc_flag, qc_reviewer, qc_date)
VALUES ('indiana__wind_c_s1', 'PATCH_ID', 'CLASS', 'NOTES', 'ok', 'NAME', CURRENT_DATE)
ON DUPLICATE KEY UPDATE traj_class_reviewed = VALUES(traj_class_reviewed),
    review_notes = VALUES(review_notes), qc_flag = VALUES(qc_flag),
    qc_reviewer = VALUES(qc_reviewer), qc_date = VALUES(qc_date);
```

The entry shows up in `form_classification`, `form_data_provenance` and `patch_summary`. It keeps the longitude, latitude and interval of its patch, taken at the first insert. When a new map replaces the layer and the patch is gone, the entry stays and the view `review_orphans` lists it with its place, so it can be matched to a patch of the new map.

## Code

| Module | Role |
|---|---|
| `recovery/fetch.py`, `grid.py` | Height models of the ground near the patches, for every archive year |
| `recovery/crowns.py` | Crowns and their biomass, from the sibling package `naipcrowns` |
| `recovery/metrics.py` | The records of one quad. No file reading or writing |
| `recovery/tables.py`, `schema.py` | The tables and their column list |
| `recovery/site.py` | A site layer reduced to a value per patch |
| `recovery/run.py`, `version.py` | The steps of a run and the run ID |
| `recovery/release.py`, `page.py`, `serve.py` | Release folder, page and a local server |
| `recovery/database.py` | SQL for the tables, the form, the summary and the review tables |

The metric definitions are in `docs/metrics.md`.
