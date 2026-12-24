# Data layout

The library code reads and writes data under three roots resolved at runtime by `csdv_core.io.paths.project_paths()`. Each root is configurable via an environment variable so the same code runs locally, on CHPC, and on Colab.

| Variable | Default (local) | Purpose |
|---|---|---|
| `CSDV_DATA_ROOT` | `<repo>/data` | Inputs: NAIP, NEON, topo/soils, CHM model weights |
| `CSDV_RESULTS_ROOT` | `<repo>/results` | Outputs: derived rasters, tables, figures |
| `CSDV_CACHE_ROOT` | `<repo>/.cache` | Intermediate caches (downloads, tile mosaics) |

## Expected `data/` layout

```
data/
├── naip/<site_code>/<year>/         # NAIP DOQQs (RGBN, 0.6 m)
├── naip_chm/<site_code>/<year>/     # NAIP-CHM rasters
├── neon/<site_code>/
│   ├── als_chm/<year>/              # NEON ALS CHM
│   ├── lidar/<year>/                # NEON point clouds
│   └── field/<year>/                # Vegetation structure tables
├── satellite/<site_code>/           # Per-stand Landsat observations (parquet)
├── topo/<site_code>/                # DEM-derived (slope, aspect, TWI, ...)
├── soils/<site_code>/               # SSURGO joins
└── chm_model/
    └── conditioning/                # 5 static CONUS-wide NAIP-CHM rasters (EPSG:5070)
```

The conditioning rasters are fetched once with `csdv download conditioning`. Their location can be relocated outside this layout (e.g. a shared, read-only copy) by setting `CSDV_CONDITIONING_DIR`.

`data/satellite/<site_code>/` holds `landsat_observations.parquet`, one row per stand per scene from 1985 onward, and a `landsat_observations.manifest.json` sidecar recording the sensors, the date range, the pixel rule and any chunk that failed. It is written by `csdv satellite fetch` and is a cache: it can be deleted and refetched, but refetching costs an Earth Engine session and about twenty minutes for a forty-stand module.

## Expected `results/` layout

```
results/
├── metrics/<site_code>/<year>/<window>m/
├── stages/<site_code>/<year>/
├── stands/<site_code>/              # Per-stand tables, incl. satellite_annual.parquet
├── trajectories/<site_code>/
├── disturbance/<site_code>/         # One csdv detect-disturbance run (see below)
└── figures/
```

`results/stands/<site_code>/satellite_annual.parquet` is the derived product: one row per stand per year, carrying the annual metrics, the support columns behind each one and a `satellite_unavailable` string naming the gate that voided anything missing. `csdv satellite join` merges its NAIP-year rows into the stand metrics so the stage classifier can read them.

`results/disturbance/<site_code>/` is the default folder of `csdv detect-disturbance`. Other runs of the same site go to folders named with `--output-dir` (for example `results/disturbance/<site_code>_D6s_1ha/`), because a run never writes into an existing folder. Each run folder has the same layout:

```
results/disturbance/<site_code>/
├── run_params.json                  # Final parameters, command line, grid
├── detect_disturbance.log
├── summary.json                     # Machine-readable summary
├── report.md                        # Readable report with figure links
├── layers/                          # Cell layers, one band per year (float32, NaN nodata)
│   ├── chm_height.tif  chm_cover.tif  valid_share.tif  forest.tif (uint8)
│   └── ndvi.tif                     # Only for --input d_ndvi
├── z/                               # int16 z x 100, nodata -32768, one band per year
│   └── z_<input>_<method>[_<window>m].tif
├── detection/
│   ├── onset_year.tif               # int16: onset year, 0 none, -1 never monitored
│   ├── onset_year_nommu.tif         # The same before the minimum mapping unit
│   ├── probability.tif              # float32 decision probability, one band per year
│   ├── disturbances.gpkg            # objects, refined_outlines, refined_openings
│   └── objects.csv                  # One row per object, with centroids, for sampling
├── figures/                         # PNGs, rebuilt by csdv disturbance-figures
└── inspection/                      # Optional: csdv disturbance-chips (samples, chips, contact sheet)
```

The rasters are on the run's cell grid (19.2 m by default), and band descriptions hold the year. [disturbance_api.md](disturbance_api.md) specifies every file, and `--from-run` reloads `layers/` and `z/` to repeat the decision with other settings, copying them into the new run folder.

## Grid runs

`csdv grid` (see [guides/grid_processing.md](guides/grid_processing.md)) uses a unit ID (`q4407159` for a 7.5 minute quad cell, `p_<label>` for a box around a point) as the site name, so its inputs follow the layout above (`naip/<unit>/`, `naip_chm/<unit>/`) and its runs go to `results/disturbance/<unit>/<run_tag>/`. Its records and exports live in two more folders, `$CSDV_GRID_DIR` and `$CSDV_EXPORT_DIR` (default `results/grid` and `results/exports`, on CHPC `$CSDV_STORE/grid` and `$CSDV_STORE/exports`):

```
grid/
├── units/<unit>/unit.json           # Box, label, notes, planned NAIP years with source and coverage
├── submissions.csv                  # Ledger: one row per submission, with job IDs and options
└── status.csv                       # Last `csdv grid status` table
exports/                             # Small files for download (scripts/chpc/pull_exports.sh)
├── status.csv
├── runs/<run_tag>/<unit>/           # 8-bit onset and probability COGs, vectors, report, figures, chips
└── quicklooks/<unit>/               # 3 m CHM (uint8) and NAIP RGB (JPEG) COGs, one per year
```

## Blocks, dates and records

The tables of a block lie beside its patch layer, in `$CSDV_EXPORT_DIR/blocks/<folder>/` (on the laptop `results/chpc_exports/blocks/<folder>/`). The folder of the default map has the name of the block, and the layer of another model adds the model's name (`indiana__wind_c_s1`).

```
exports/blocks/<folder>/
├── patches.gpkg                     # csdv pair patches: outlines, interval, cause, change of height
├── seams.csv  background.csv        # checks of the layer
├── dates.parquet                    # csdv dating: one row per patch, columns in config/dating.yaml
└── dates.json                       # counts, false dates on test places, settings, hours
dating/                              # $CSDV_DATING_DIR, default $CSDV_STORE/dating
├── values/<layer>/<unit>/           # one number per place, date and index (5 to 10 MB a quad). Kept
│   ├── places.parquet  fetch.json  key.txt
│   └── values_<sensor>_<year>.parquet  days_<sensor>_<year>.parquet
└── runs/<layer>__<key>/             # parts/, controls/, status/, dates.parquet, dates.json
recovery/runs/<layer>__<key>/        # $CSDV_RECOVERY_DIR: tables per quad
csdv_recovery/releases/<name>/       # under $CSDV_PUBLIC_HTML: patches, patch_years, runs, sites, patch_shots and dates
```

`<layer>` is the block and the model, and it is part of every table. A `patch_id` is unique within a layer only, so tables are joined on `layer` and `patch_id`. Deleting a run folder loses nothing that the values cannot give back in minutes, while deleting the values means reading the scenes again.

## Viewer cache

The interactive viewer writes Cloud Optimized GeoTIFFs to `<CSDV_CACHE_ROOT>/viewer/<site>/` (default `<repo>/.cache/viewer/<site>/`, gitignored): `naip/` and `chm/` hold the 0.6 m images with overviews (about 4 GB for six dates), `di/<grain>/` the DI onset, outcome, probability, agreement and forest layers, and `step1/` the step 1 cell changes and rule flags. Every file can be deleted and is rebuilt from the analysis outputs when next needed.

Both `data/` and `results/` are gitignored. On CHPC, symlink them to scratch or project storage. On Colab, point the env vars at a mounted Drive folder.
