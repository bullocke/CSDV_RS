# Disturbance labels: training windows from candidates and vision models

`csdv label` turns the detections of the disturbance runs into labelled windows of multi-date NAIP for a segmentation model. Two vision models judge every candidate in a window, their agreed answers become label rasters, and everything they could not settle is left unlabelled. The thresholds are in `src/csdv_core/config/label.yaml`. The design and its test are described in `analysis/vlm_labeling/2_scale_test/PLAN.md`.

For the labels as built, see `results/vlm_labeling/training_labels/README.md`: one table of every label run (counts by cause, place, round and season, maps of loss and background labels, and where labels are thin against the forest of the conterminous states), with `WHERE.md` beside it as the directory of every label file. That folder is not in git. Its scripts are in `analysis/vlm_labeling/training_labels/`. The summary of round 1 alone, with a gallery of training samples, is in `results/vlm_labeling/2_scale_test/training_labels/`.

## Quick start

The steps run on two machines. The laptop holds the API keys and the exported runs. CHPC holds the NAIP mosaics. A small run can skip CHPC, because `render` can also read NAIP from Planetary Computer and the USDA image service.

```bash
# Laptop, once: the cell layers the label rules need (about 0.4 GB)
scripts/chpc/pull_label_layers.sh

LABEL=results/chpc_exports/label/scale_test

# Laptop: candidates, then the sample (dry run first, then once for good)
REVIEWED=data/reference/grid_pilot/review_default.gpkg
csdv label candidates --label-dir $LABEL
csdv label sample --label-dir $LABEL --reviewed $REVIEWED --dry-run
csdv label sample --label-dir $LABEL --reviewed $REVIEWED
scripts/chpc/push_label_run.sh $LABEL scale_test

# CHPC: render the request images (the build writes the four-band chips)
source scripts/chpc/env.sh
LABEL="$CSDV_EXPORT_DIR/label/scale_test"
N=$(($(wc -l < "$LABEL/units.csv") - 1))
sbatch $CSDV_SBATCH_CPU --array=1-1 --output="$CSDV_LOG_DIR/%x-%A_%a.out" \
    scripts/slurm/run_label_render.sbatch "$LABEL"

# Laptop: fetch the images, the dates and the cell NDVI (one login)
scripts/chpc/pull_label_run.sh scale_test

# Laptop: ask the models about the first stage, look at it, then the rest
csdv label verdict --label-dir $LABEL --stage 1 --cap 12 --dry-run
csdv label verdict --label-dir $LABEL --stage 1 --cap 12
csdv label build --label-dir $LABEL --stage 1 --no-imagery
csdv label verdict --label-dir $LABEL --cap 90 --dry-run
csdv label verdict --label-dir $LABEL --cap 90
csdv label build --label-dir $LABEL --no-imagery
```

These steps keep the calls on the laptop, as in the scale test. "The whole chain on CHPC" below runs them on CHPC in one submission. The cap is for the whole label run, not for one command. Set it to what the run may cost so far: a cap below the forecast of `--dry-run` stops the run part of the way.

A run without CHPC replaces the push, the batch job and the pulls with `csdv label render --label-dir $LABEL`, and drops `--no-imagery`.

## The label run folder

Every step reads and writes one folder.

| Path | Content | Written by |
|---|---|---|
| `windows.csv`, `units.csv` | The windows and the units that have one. `windows.csv` can be edited by hand, followed by `csdv label units`. | `sample` |
| `candidates/<unit>.gpkg` | The candidates of a unit in its UTM CRS. | `candidates` |
| `stacks/<window>/` | Four-band NAIP of the window, one GeoTIFF per year, and `meta.json` with the dates. | `render` |
| `requests/<window>/` | Request JPEGs, `requests.jsonl` and, later, `polygons.jsonl`. | `render` |
| `answers.jsonl` | One record per model answer. | `verdict` |
| `ledger.jsonl`, `responses/` | What each call cost, and the response cache. | `verdict` |
| `chips/` | Training chips and `chips.parquet`. | `render --chips`, `build` |
| `labels/` | `labels.gpkg` and the tables `intervals.csv`, `events_kept.csv` and `suspects.csv`. | `build` |
| `sheets/` | Review sheets. | `sheets` |
| `locations.csv` | Location text of the run's units (columns `unit`, `location`), read whenever the run is opened. Optional. | by hand or a siting script |
| `judged.csv` | The candidates to judge in each window (columns `window_id`, `cand_id`). Optional: without it every candidate of a window is judged. | `sample`, or by hand |

## Candidates

A window is labelled completely only if everything that might be a disturbance in it has been judged. The candidate set is therefore inclusive, and it has three sources. `di` objects are the detections of the run, with the refined 0.6 m outline where the run has one. `weak` objects are connected cells whose disturbance probability is at least 0.2 but which were not detected. `chm` objects are connected cells that left the forest mask with a drop in canopy cover of at least 0.2. The last source exists because the detection standardises change against nearby forest, so a fire that affects a whole neighbourhood is largely removed. False candidates cost one call each and nothing else, because the models reject them.

A unit whose run holds a map of the pair model (`<run>/model/prob_forest_<unit>.tif`, written by `csdv grid queue --checkpoint`) gets a fourth source. `model` objects are connected 9.6 m map cells with a loss probability of at least 0.2 on forest that lie more than two map cells from every candidate of the same interval. They are the loss that the canopy height missed and the pair model's false alarms, and only a verdict tells the two apart. An object above 20 ha is cut along lattice lines every 614.4 m, because on an off-season image the model can flag a whole hillside and one object would be seen through one window. Every candidate of such a unit also carries `model_share`: the share of its map cells the model gives 0.5 or more, in the candidate's interval or one beside it, whichever is largest. On the 11 round-1 units with a holdout map, candidates with a share of half or more were loss in 92% of cases and those under a tenth in 55%, so the share says where a call is most likely to teach the model something.

A `model` object differs from the other sources in two ways, both because nothing but the pair model stands behind it. Where it is not judged it changes no label: it leaves no unlabelled patch and no ring, and it does not stop a chip from counting as quiet. Otherwise the stable forest that the model flags on a leaf-off image, which is the ground most wanted as background, would all be left out. And where both vision models report no loss, its own interval is labelled background like any other interval they call intact (`routing.model_rejected: background`), while a rejected candidate of the other sources stays unlabelled in the interval that flagged it. Set `routing.model_rejected: ignore` to treat it like the others, or `confident` to label it background only when both models reject it with a confidence of `routing.reject_confidence` or more and to leave a weaker rejection unlabelled. Round 2 uses `confident`: at its stage-1 check the user read 12 rejected model objects, the four confident rejections were background, and of the eight weak ones two held real loss and two were unclear. Candidates are computed once per label run and saved, so the map has to exist before `csdv label candidates` first sees the unit.

`csdv label candidates` writes the candidates and prints their number and area per unit and source. Check that table before sampling. A unit where `chm` objects cover thousands of hectares in an interval has either a landscape-scale event or a canopy height model that sits low on one date, and the models will tell the two apart.

## The sample

`csdv label sample` draws three strata and records the inclusion probability of every seed. `di` windows are seeded by a detected object, with the same number per unit, shared among sub-strata (last interval or not, probability above or below 0.9, three size classes). `other` windows are seeded by a weak or CHM-loss object. `quiet` windows are forest chips with no candidate and low probability throughout, which measure omission and add plain background. A window is the block of 512 px chips that covers its seed with a margin, at most three chips on a side. A larger candidate is seen through a window placed on a random point inside it. `--reviewed data/reference/grid_pilot/review_default.gpkg` adds a window for every polygon already interpreted in `csdv review`, as a fixed reference inside the run.

Units differ widely in how much quiet forest they hold. Each unit gets the same number of quiet windows as far as it has quiet chips, and what a unit cannot take goes to the others, up to `--quiet-max-per-unit` (25). In the 17 pilot units five have no quiet chip and seven have 12 or fewer, so 125 of the 150 quiet windows lie in five units. Their inclusion probabilities say so.

`sample` also writes a `stage` for every window. Stage 1 holds the reviewed windows, the quiet windows (no candidate, so no call) and, per unit, `--stage1-di` windows seeded by a detected object and `--stage1-other` windows seeded by another object, chosen by a hash of their own. It is a random part of the sample, small enough to judge and look at before the rest is paid for. `verdict`, `build` and `sheets` take `--stage`. The example windows were mostly chosen on large events, and in the eight random ones both models reported loss for 39% of the candidates against 76% in the others, so the first stage is where the yield of a random sample is first seen.

A sample is drawn once per label folder. Window IDs follow the order of the sample, so another design gives other windows the same IDs. `sample` refuses a folder that has been rendered or judged, and `render` refuses a stack folder that holds other ground than its window.

The inclusion probability belongs to the seed. Other candidates in a window were not drawn with a known probability, and windows can overlap, so rates for a paper should be estimated from seeds only.

### A run of stable forest only

A run of quiet windows alone needs no model call: `--n-di 0 --n-other 0 --n-quiet N`, with `--quiet-max-per-unit` raised to the number wanted per unit and `--units` naming the units (without it every unit of the export is drawn). The quiet rule asks for no raised probability and no candidate in any interval, which few chips pass where forest is harvested on short rotations. In the ten stable-forest units, chosen for NAIP flown outside the growing season, it found none in the pine units of South Carolina, Georgia and Arkansas or in the Arizona unit.

`--quiet-intervals FILE` judges a chip only in the intervals the file names for its unit (columns `unit` and `interval`, for example `2016-2018`). A chip qualifies when, in at least one of them, it is at least 80% forest on both dates, holds at most 2% raised cells and touches no candidate of that interval. The intervals in which it is quiet are written to `sub_stratum`. Its other intervals may hold candidates, and the build leaves those unlabelled (`unjudged` in their interval) like any unjudged candidate. Units missing from the file keep the rule over all intervals, and a chip's random key is the same under both rules.

The label run `stable_forest` was drawn this way, with the intervals that have an off-season date at either end (`analysis/vlm_labeling/2_scale_test/stable_forest/offseason_intervals.py` writes the file from the grid runs):

```bash
LABEL=results/chpc_exports/label/stable_forest
U=q3608211,q4107744,q4207853,q3608146,q3308153,q3008818,q3008212,q3409262,q4511420,q3310922
csdv label candidates --label-dir $LABEL --units $U
csdv label sample --label-dir $LABEL --units $U --n-di 0 --n-other 0 --n-quiet 400 \
    --quiet-max-per-unit 40 --quiet-intervals $LABEL/quiet_intervals.csv --dry-run
csdv label sample ...                     # the same without --dry-run
: > $LABEL/answers.jsonl                  # the CHPC build job asks for the file
```

The chips still hold candidates of other intervals, so `render` writes request images for them, and each unit needs its line in `LOCATIONS`. They are never sent unless `verdict` is run.

### A sample by class, judged in stages

`csdv label sample --design classes` spreads the windows over how the pair model and the detection relate, for runs whose units have a model map. It is the sampler of round 2, where a fixed budget is spread over more than a hundred places.

```bash
LABEL=results/chpc_exports/label/round2
csdv label candidates --label-dir $LABEL --config $LABEL/config.yaml
csdv label sample --label-dir $LABEL --config $LABEL/config.yaml --design classes \
    --sites config/label/round2/sites.csv --n-quiet 1500 --quiet-max-per-unit 12 \
    --quiet-offseason --dry-run
csdv label sample ...                     # the same without --dry-run
# After stage 1 is judged and looked at: say what stage 2 takes
csdv label allocate --label-dir $LABEL --plan stage2_plan.csv --stage 2 --dry-run
csdv label allocate --label-dir $LABEL --plan stage2_plan.csv --stage 2
```

Every candidate of 0.3 ha or more gets a class. `model_only` is a `model` object. `cand_only` is a detected, weak or CHM-loss object of which the model flags under a tenth. `agree` is one it flags by half or more, and `partly` lies between. Units without a map, and units with the role `test` in `--sites`, use the source as the class and never seed a window from a `model` object: a test set chosen by one model's errors would make every other model look better than it is. Within a unit each class is split by whether the candidate lies in the unit's priority interval (the column `interval` of `--sites`, the pair of dates around the event the place was chosen for). A seed must lie mostly 260 m inside its unit's grid (`--edge-m`), because canopy heights near the edge of a mosaic depend on the mosaic. The grid is the extent of the mosaic, which reaches 150 m beyond a box, so the rule leaves out the outer 110 m of the box itself. In the round-2 pilot the heights of a box and of the quad around it were identical beyond 260 m and differed by 0.3 to 0.9 m RMSE in the band from 150 to 260 m.

The draw takes the first `--draw-per-stratum` (8) candidates of each stratum in the order of their random keys, which is more than any stage will judge. `windows.csv` records the stratum size (`stratum_n`) and the order (`rank`). Stage 1 holds the first window of each stratum, priority intervals and disagreement classes first, up to `--stage1-per-unit` (4), and every quiet window. All other windows have stage 0 and wait. `csdv label allocate` gives the next windows of each stratum to a stage, as a plan says (a CSV with the columns `unit`, `sub_stratum` and `n`), and sets each seed's inclusion probability to the windows staged so far over the size of its stratum. Nothing is drawn again, no window ID changes, and windows that hold answers keep their stage. Given again for the same stage it replaces the windows of that stage that are not yet judged. The plan is written by whoever reads stage 1: the strata whose verdicts contradicted the model most often deserve the most windows.

A plan can also steer by season. A row with a fourth column `season` (`nov-apr` or `may-oct`, by the month of the later image of the seed's interval) takes only windows of that season, and its stratum is split by season from then on. The image is that of the quad which covers the seed, read from the sidecar of the unit's mosaic as for a rendered window (`--data-root`, by default `$CSDV_DATA_ROOT`), because the date a run records for a year is the median over the unit's quads and a box can span flights months apart. A row with a season that asks for more windows than its season has left takes those that are left, and the command lists such rows: the plan is written on the laptop, where the season of a seed that is not rendered yet can only be estimated from the stage-1 windows near it. The windows drawn in a stratum are its first candidates in key order, so those of one season are the first candidates of that season, and taking them in the order of rank is still a random sample of the season. `windows.csv` then has the columns `season` and `season_n` (candidates of that season in the stratum) for the split strata, and their inclusion probability is the windows staged in the season over `season_n`. The command lists the candidates of each season again from the run, so a plan with seasons needs `--sites` (the sites file of the draw) and, when the draw did not use the default, `--edge-m`. It refuses when a stratum does not hold the number of candidates it held at the draw. Round 2 uses this to take every window where the pair model alone raised an alarm on an interval that ends in November to April (`config/label/round2/stage2_plan.csv`, written by `analysis/vlm_labeling/3_round2/stage1/stage2_plan.py`).

`sample` also writes `judged.csv`. A window is judged in part: its seed and at most `--judged-per-window` minus one further candidates of the seed's interval, the largest in view, each candidate in one window only. The scale test judged every candidate of every window and paid twice for 522 of 4,344. Windows of this sampler overlap and can coincide, and a chip in two windows takes its labels from the first. In a run with `judged.csv` the build therefore lets a window use the verdict and polygon of every candidate it holds, whichever window asked for it. A candidate that its own window cannot show by at least 0.3 ha is passed over at the draw.

`--quiet-offseason` judges quiet chips in each unit's intervals with a date outside May to September, and in all of a unit's intervals where it has none, so that a chip needs one quiet interval and not all of them. Set `chips.max_window_chips: 2` in the run's `config.yaml` before the first command, so that a window holds at most four chips.

## Rendering

`csdv label render` fetches every year of a window on the 0.6 m lattice of its UTM zone and writes the images the models will see. Imagery finer than 0.6 m is averaged and coarser imagery is interpolated, on both machines with the same code. With `--naip-source local` the mosaics under `$CSDV_DATA_ROOT/naip/<unit>/<year>/` are read, and a missing mosaic is an error, because a compute node has no internet. `--check` lists the mosaics without rendering.

The mosaics written by `csdv download` flag their fourth band as alpha. A warp straight from such a file treats near-infrared as transparency, which removes pixels where it is zero and weights the others by it. `render` reads the pixels into an array first, so the flag has no effect. Stacks and chips written here carry band names and no alpha flag.

A window near the edge of its unit reaches past the unit's mosaics. In the sample of the scale test this holds for about one window in nine. Ground outside the unit's cell grid has no cell layer and is always `no_data` in the labels, so imagery is not required there. A year is kept when its imagery covers at least 98% of the part of the window, with its collar, that lies inside the cell grid. The ground beyond the unit is left empty (black) in the request images and in the chips, whatever the source, so a window looks the same on both machines. The remote sources could fill it from the neighbouring quads, but the mosaics on CHPC end at the unit. A test on the two example windows of this kind (22 candidates, judged again with the strip) changed the loss label of one candidate, which is what a plain repeat of identical requests also does. A window that still lacks a year is skipped, because the cell layers and the verdict states are indexed by the unit's years. `render` names the skipped windows in its last line, and `stacks/<window>/meta.json` records the reason under `failed` and the share of the stack inside the unit under `inside_unit`. A later `render` tries the failed years again.

The acquisition date of a window is the date of the quarter quad that fills most of it. The date is drawn on every request image, listed in the prompt and stored with the chips. A unit's mosaic is named after the median date of all its quads, which was up to 168 days from the date of a window's own quad in the example set, so the file name is not used. The mosaic's `.provenance.json` lists the quads in the order they were pasted, and a pixel keeps the first quad that reaches it. `render` follows that order over the quads' footprints (the nominal quarter quad and 150 m around it) and takes the quad that fills most of the window. On the 40 example windows this gives the true date in 281 of 282 window-years. `meta.json` records the rule per year (`date_rule`: `quad` from a sidecar, `item` from a remote read, `mosaic_name` when a mosaic has no usable sidecar), the share of the window flown on that date and any other date in it (`mixed_dates` when the share is under 0.75, about one window-year in sixty). `render --check` counts the mosaics without a sidecar, and the last lines of `render` count the window-years by rule. A line that mentions `mosaic_name` means wrong dates and should stop the run.

`render` also writes `stacks/<window>/cell_ndvi.tif`: the NDVI of every 19.2 m cell of the unit under the window, one band per year, from the sums of the near-infrared and red digital numbers of the cell. It is a few kilobytes, and it is what the never-green rule needs on a machine without the imagery (see the label rules).

Each candidate gets one image per date with a thin yellow outline. The view follows the rule adopted after the pilot: zoom in on a small candidate (down to 150 m), use 384 m at 640 px when the candidate fits, and widen the view only when it does not, at up to 1,280 px so that resolution stays at 0.6 m up to 768 m. After the verdicts, `csdv label render --kind polygon` writes two images (before and after the agreed loss) for every accepted candidate whose outline the models doubt.

A unit needs a line of location text (state and physiographic region), either in `LOCATIONS` in `src/csdv_core/label/requests.py` or in `locations.csv` in the label run folder, which suits a run with many new units. Rendering stops for a unit without one, because a prompt without a location has not been tested. Site labels such as "CA_CampFire" name the answer and are never shown to a model.

On CHPC, render the 40 example windows first and compare them with the laptop's renders before the full array:

```bash
csdv label compare-renders results/vlm_labeling/archive/2_scale_test/examples/requests \
    results/chpc_exports/label/examples/requests
```

For the scale test this check was done on 2026-11-12. Both request folders were archived afterwards and their images deleted, so the command above is kept as the pattern for a new label run.

The two renders start from the same quads, but the CHPC mosaics were resampled once when they were written, so small differences are expected. A median difference of a few grey levels is normal. A large one means the two sides read different dates or different bands. The command compares pixels only. The dates are in `requests.jsonl` on each side, and they should be compared too: the first CHPC render of the example windows had the right pixels and the unit's median date on every window. Images are compared where both renders have imagery, and the command lists the windows where one render lacks imagery over more than 5% of the view, which are the windows on the edge of a unit.

## Verdicts and cost

`csdv label verdict` sends the rendered requests to Gemini 3.7 Flash and GPT-6.1 Terra (the prompt is `label/prompts/verdict_v3.txt`). The keys `GEMINI_API_KEY` and `OpenRouter_API_KEY` are read from the environment or from `~/.bashrc`. `--cap` is required and has no default. A call is refused when its estimated cost would take the run past the cap, and the ledger survives between sessions, so the cap holds for the whole label run. Every answer is cached on a hash of the prompt and the images, so repeating a finished run costs nothing. Answers are stored with their prompt version, and only answers to the current version are used, so a run can be re-judged after a prompt change while the old answers stay in `answers.jsonl` for comparison. A verdict that arrives but cannot be read as one (a wrong number of states, or a word that is not a state) is asked for once more. On the 82 probe sites one answer in 164 was of this kind. A window without rendered requests adds no call, and `verdict` says how many of the selected windows are in that state, so a forecast that looks small can be told from one that is complete. An answer of "too many requests" or "overloaded" (HTTP 429, 503, 529) is waited for, up to six times and two minutes each, without using up the three attempts of an ordinary failure.

The answers are not exactly repeatable. Thirty example candidates asked again with identical images and prompt kept their status in 27 cases and their loss label in 29. Terra changed the state of some date for six of them and Gemini for one.

Two verdicts on one candidate cost $0.016 in the example run, which is more than the pilot's $0.012 because many candidates needed the larger image. A polygon costs $0.004.

`verdict` sends both models at once, on the requests of a batch of windows (`--batch-windows`, 16), and writes the answers after each batch. The windows are taken in a fixed pseudo-random order, so a run that its cap or its walltime stops has judged a random part of every unit and not the first units of `windows.csv`. A call that the cap refused leaves no record and is asked by the next run. `--stage` takes one stage or several (`1,2`), as it does for `render`, `build` and `sheets`.

Three guards serve runs that nobody watches. `--refuse-over-cap` sends nothing when the expected cost of the new calls would pass the cap. A run in which more than a fifth of the calls fail ends with exit code 4, and it stops after the first batch when most of that batch failed, which is what a wrong key looks like. `--max-unrendered-share` ends the run with code 5, before any call, when too many of the selected windows have no request file. A cap that stops the run gives code 3. A last line of `answers.jsonl` or `ledger.jsonl` that a killed job cut short is left out with a warning when the file is read again.

### Judging part of a window

Without `judged.csv` every candidate with at least 0.3 ha inside a window is judged. With it, only the candidates the file names for a window are judged there. The others stay in the window as candidates without a verdict: unlabelled in the interval that flagged them, with their ring, and never background on anyone's say-so. This is how a run spreads a fixed number of calls over many windows.

### The whole chain on CHPC

The calls can run on CHPC, on a data transfer node, which has the internet that compute nodes lack. Rendering, the calls, the polygon pass and the build then form one chain of jobs, and no request image leaves CHPC.

```bash
# Once: two lines (export GEMINI_API_KEY=..., export OpenRouter_API_KEY=...)
# in a private file, named by CSDV_KEYS_FILE in scripts/chpc/env.sh
chmod 600 ~/.csdv_keys

source scripts/chpc/env.sh
LABEL="$CSDV_EXPORT_DIR/label/round2"
scripts/chpc/submit_label_chain.sh "$LABEL" --stage 1 --cap 16 --dry-run
scripts/chpc/submit_label_chain.sh "$LABEL" --stage 1 --cap 16
# A later stage: the cap is cumulative, and the build covers both stages
scripts/chpc/submit_label_chain.sh "$LABEL" --stage 2 --cap 76 --build-stages 1,2
```

The chain is: render (one array task per unit), verdicts (`scripts/slurm/run_label_verdict.sbatch`), the same verdict job a second time, polygon render, polygon calls, build. The second verdict job sends only what a hung call or the walltime left and costs nothing otherwise. A verdict job that ends with a non-zero code cancels everything behind it, so nothing is built on missing answers. The key file is sourced inside the verdict job only. Do not export the keys in a login shell, because Slurm copies that environment into every job.

On CHPC the render job copies back only `stacks/`, `requests/` and `render_done/`. It reads `answers.jsonl` for the polygon pass and never writes it, so it can run beside a verdict job. Its marker of a finished unit names the stage (`render_done/<unit>_verdict_stage1.json`), and the polygon pass reads the stacks of the verdict pass in place of the mosaics. The four-band chips are written by the build. Run one verdict job per label run at a time (`--dependency=singleton`, which the chain script sets): two jobs would each count the spending on their own.

A label run that follows a grid queue starts with `scripts/slurm/run_label_prepare.sbatch` (submitted by `scripts/chpc/round2.sh pilot` and `grid` behind the queue's finish array). It builds the candidates of the sites in `sites.csv`, draws the sample by class and submits the chain. The sample is drawn once and kept, so a site whose run is merely late (a preempted worker, a walltime) would be left out of the label run for good. Before the sample exists the job therefore stops with exit code 1 when a site has no finished run, names the sites and submits nothing. The same `round2.sh` command given again submits what is missing and the prepare job behind it. `--without-missing` draws the sample without those sites, for sites that are not coming (too few usable years, a failed download).

### A label place made on the laptop

A small place needs no CHPC step before training. The height models of the NAIP-CHM archive are public and are read as windows of the box, detection runs in seconds, and the label steps read NAIP from the catalogues. A box of 3.6 km with three or four years takes about a minute for the unit and about 20 minutes for the model's map.

```bash
# The unit: height models from the archive, detection, export (results/exports)
csdv grid local-unit --label wp_de_20230401 --lonlat -75.46701 38.79377 \
  --buffer-km 1.8 --years 2018,2021,2023
# The pair model's map, for the model candidates (one heavy job at a time)
csdv pair map-box --unit p_wp_de_20230401 \
  --checkpoint results/chpc_exports/pairmodel/reserved_norejsf_s0/best.pt
# The label steps as for any run, on the laptop's own exports
LABEL=results/exports/label/wind_pilot
csdv label candidates --label-dir $LABEL --export-dir results/exports
```

The unit record names the catalogue of each year (`pc` or `rest`), so `csdv label render` with `--naip-source remote` reads the imagery remotely and writes the four-band chips itself. The label rules run unchanged, because the unit has the same four cell layers as a unit made on CHPC. The archive's heights are close to those made on CHPC and not identical (the archive's model ran without the lattice tiling and the masking of NAIP gaps): on an Indiana quad the forest mask agreed in 98.9 to 99.7% of cells, and the DI probability differed about as much as a box differs from a whole quad. See [grid_processing.md](grid_processing.md), section "A unit made on one machine".

Two cautions from the first run of 30 such places (December 2026). The archive's model fails on some flights: in four of 24 boxes drawn across the Southeast, closed hardwood forest on hills came out at 0 to 1 m, in one year or in all. Such a unit cannot stay in a label run, because the label rules call ground that is neither forest nor woody background, and loss that no judged candidate covers is then taught as no change. Compare the forest share of the years in the log of `csdv grid local-unit`, and look at the image beside the heights of each year before the sample is drawn. Nothing checks this automatically yet. Second, the chips of such a run exist only on the machine that built them. `scripts/chpc/push_label_chips.sh LABEL_DIR NAME` copies the finished chips, the labels and the small tables to CHPC, where `csdv pair merge-chips` takes the folder like any other run.

The later steps of such a run can also run on CHPC, which matters once the windows number in the hundreds (about ten seconds of reading per window). `scripts/chpc/push_local_label_run.sh LABEL_DIR NAME --units` sends the small files of the run and the run and cell layers of each unit into the export tree on CHPC, laid out as on the laptop, with one login. `scripts/chpc/submit_label_chain.sh LABEL --stage S --cap DOLLARS --remote-naip` then renders the windows on a data transfer node from the image services (`scripts/slurm/run_label_render_remote.sbatch`), and the verdict and build jobs read the units from the export tree (`CSDV_LABEL_UNITS=exports`, which the option sets for every job of the chain). A run that continues one rendered on the laptop also needs that run's window stacks on CHPC, because the build covers every stage: `--stacks-from DIR` sends them (about 10 MB a window). The requests, the ledger and the response cache stay on the laptop, so the run on CHPC counts its own spending from zero and its `--cap` is for the calls made there. `scripts/chpc/wind_fill.sh` is the worked example: the label run that judges the candidates the wind pilot left unjudged, with a first step (`test`) that renders one box and counts its calls before any is made.

### An event as context

A unit can carry one or two sentences about an event that an interpreter of the place would know of, in a column `context` of the run's `locations.csv`. The vision models read it after the location. `csdv_core.label.requests.storm_context` gives the wording that was tested for a tornado, and wording for a hurricane and a windstorm. Its second sentence belongs to it: it says that the outlined area need not have been damaged, and that harvest, salvage and unrelated clearing also occur there.

On six surveyed tornado tracks the two models, not told of the storm, called 12 of 83 candidates inside the swaths wind. With the sentence they called 44 wind, and 2 of 20 outside the swaths. A reader who knew of the storms agreed with the informed cause for 16 of 20 candidates and with the uninformed cause for 8. The sentence also moves the loss decision a little (8 of 11 weak rejections inside the swaths became accepted or disputed), so candidates that are accepted only with it deserve a look.

A request with context keeps the sentence in its record (`extra.context`), so its answers have their own key. A unit with a context uses only answers to exactly that sentence, and a unit without one uses only answers to the plain prompt. Changing the sentence therefore asks the candidates again.

## What counts as loss

Canopy loss means that live trees were removed or died between two dates. Two things that change the image are not loss, and the prompt names both.

Defoliation is not loss. A canopy that is leafless, brown or thin in one growing-season image and green again later was defoliated. The models record such a date as `stressed`, a fifth state beside forest, partial loss, full loss and open. They use the same state when they cannot tell from the images whether standing trees are dead. An interval that ends on a stressed date is left unlabelled.

Left unlabelled, defoliation is never shown to a classifier as a negative, and a pair model that reads two dates can take a leafless canopy for a lost one. `routing.stressed_recovered: background` labels such an interval background where both models call its later date stressed and both call the next date forest: a defoliation that both saw end. Every other stressed date stays unlabelled, namely one that only one model sees, one that a loss or further stress follows, and one with no later image, so that early mortality is not taught as background. The option is off by default. In the scale test it applies to 98 candidate dates, nearly all in three outbreaks (Rhode Island 2016, New Jersey 2017, the Adirondacks 2021). A candidate whose stress recovered has no ring of unlabelled ground around it in that interval, like any candidate the models call intact, and the interval that flagged a candidate stays unlabelled as before.

The removal or fall of trees that were already dead is not a second loss. Once the trees have died the ground is no longer forest, so the loss belongs to the interval in which they died, and later intervals are `open`.

The first version of the prompt had neither rule. In the example run it dated an oak stand's loss to the July image in which spongy moth had stripped it, called every later date open, and so labelled the interval in which the trees were removed as background.

## Routing and outlines

No person takes part in routing. A candidate is accepted when both models report canopy loss beginning on the same date, and rejected when neither reports loss on any date. When both report loss but name different first dates, the candidate is kept. The interval of the later date is labelled as loss, and the intervals before it, back to the earlier date, stay unlabelled (`routing.disputed_date: later`). By the later date both models agree that the canopy is gone, and without this rule a stand that died slowly gave almost no loss labels, because the models rarely agree on the date of a gradual mortality. On the 82 adjudicated sites the rule raised the share of real disturbances that receive a loss label from 71% to 85%, and four of the six disputed real sites were dated to the right interval. With `disputed_date: ignore` the whole range from the earlier to the later date stays unlabelled. Apart from this case, an interval is labelled only where the two models agree about it.

The models date the first visible damage to the crowns. The detection dates the loss of height. The two differ often: in the example run about a third of the accepted candidates were dated one to three intervals before the interval that flagged them. The label follows the models, because the classifier reads NAIP only, with two safeguards. The interval that flagged a candidate is left unlabelled unless both models report loss in it (`routing.guard_flagged_interval`), so that a height loss the detection saw is never background on the models' say-so. Loss reported again in the interval right after an agreed loss is also left unlabelled (`routing.consecutive_loss`): in the three example cases that were checked, the second interval showed ground already cleared. A later loss after a quiet interval is a new event and is labelled.

The agent of a loss is the group both models name (harvest, wind, fire, biotic mortality, conversion, other). When they name different groups the loss is still labelled, but without an agent, so it teaches the agent head nothing. Inside large fires this happens often: one model sees a burn, the other dead crowns (insects and disease), a cleared stand (clearcut, partial harvest) or wind. `routing.fire_perimeters` names a file of fire perimeters with an ignition date `ig_date`, such as the MTBS burned-area perimeters, as a path absolute or relative to the label run folder. A loss whose agent the models dispute then gets the agent fire when one of them said fire and at least `routing.fire_perimeter_share` (0.5) of the candidate lies inside perimeters that ignited after the earlier date of its first loss interval and on or before the later one. An agreed agent is never changed, the change type stays unset, and the loss label is not touched. `labels.gpkg` records in `agent_source` whether the agent came from the models or from a perimeter. The rule is off by default. On the scale test, 738 of 744 agreed fire events lay inside an MTBS perimeter of their interval, and the rule gives the agent fire to 153 of the 351 events without an agreed agent (254 ha). MTBS maps fires of at least 1,000 acres in the west and 500 in the east and misses most prescribed and slash burns, so the rule settles disputes inside large fires only. Put the file in the label run folder as `fire_perimeters.gpkg` and name it in `config.yaml`, so that `scripts/chpc/push_label_run.sh` sends it and the build job on CHPC uses it.

`routing.cause_overrides` names a table of causes by candidate, as a path absolute or relative to the label run folder. Its columns are `cand_id`, `agent` (one of the six groups, or empty for a loss whose cause is not known) and `agent_source` (for example `storm_context` or `reader`). Two more columns are kept for the record and not read by the build: `salvage` (1 where a reader saw the damage salvaged before the image) and `agent_plain` (the cause given without the event stated). The table serves two sources that know more than a verdict from the images alone: the same models asked again with an event stated, and a reader. Unlike the fire rule it replaces a cause the two models agreed on, because on storm tracks they agree on harvest or clearing for damage that is wind. It applies only to a candidate with an agreed loss, and it never changes a loss label, its date or its outline. `labels.gpkg` records the source in `agent_source`. The rule is off by default. On CHPC the build job takes a `cause_overrides.csv` that lies in the label run folder to the node with the other small files.

An optional column `when_agent` makes a row conditional: it applies only where the two models agreed on that cause. A rule can then be written before the verdicts exist. The completed tornado boxes use it for wind far from the surveyed track: every new candidate more than 500 m off the survey has a row with an empty `agent`, the source `off_track_500m` and `when_agent` set to wind. If both models name wind there, the loss keeps its label and loses its cause. A harvest or a clearing at the same place keeps the cause the models gave.

The candidate outline is the labelled core whenever both models call it about right. Otherwise Terra draws a polygon. It replaces or extends the outline only if it covers at least half of the candidate and is at most ten times its area. For types with sharp edges (clearcut, clearing, mining, and fire with full loss) the polygon beyond the candidate is labelled as loss. For diffuse types it is left unlabelled, so that an unflagged part of a damaged stand cannot become background. A polygon that covers its candidate but is more than ten times its area says that the candidate is a fragment of a larger event. In the example run 27 of 51 polygons were of this kind. Such a polygon is kept as unlabelled ground, never as loss (`outlines.polygon_oversize`). It leaves only forest and scattered trees unlabelled. Ground that was not forest before the event (fields, houses, roads, water) stays background, and the polygon adds no ring of its own (`rules.oversize_keeps_nonforest`). Without this, a polygon drawn around a whole burn left chips that held loss and no background at all.

## Label rules and reasons

Each pixel of each interval gets a reason, and the change label is a lookup of the reason through the `policy` table in `label.yaml`. A loader can apply another table to the stored reason raster without new labels or new calls.

| Reason | Meaning | Default label |
|---|---|---|
| `accepted_full`, `accepted_partial`, `accepted_severity_disputed` | Inside an accepted candidate, both models report loss in this interval | 1 |
| `extension_full`, `extension_partial` | Model polygon beyond a crisp candidate | 1 |
| `boundary_inside`, `boundary_outside` | Band along the outline of the labelled loss: 4.8 m on both sides of a precise outline, 9.6 m outside an envelope | ignore |
| `extension_ignored`, `outline_trimmed` | Model polygon beyond a diffuse candidate, and candidate the polygon leaves out | ignore |
| `disagree`, `date_disputed`, `verdict_failed`, `unjudged` | The models split (for a disputed date: the intervals before the later date), or there is no usable pair of verdicts | ignore |
| `flagged_unconfirmed`, `loss_repeated`, `canopy_stressed` | The models place the loss in another interval than the one that flagged the candidate, report loss again right after an agreed loss, or see a leafless or thin canopy that is not a loss | ignore |
| `rejected_flagged`, `rejected_weak` | Jointly rejected candidate, in the interval that flagged it. `rejected_flagged` when both models gave a confidence of `routing.reject_confidence` or more, `rejected_weak` otherwise | ignore |
| `margin` | Ring of 19.2 m around a candidate that is loss or unlabelled. None around an accepted candidate with a precise outline | ignore |
| `under_min`, `raised_prob`, `forest_lost_unjudged` | Candidate under 0.3 ha, probability of 0.2 or more, or a cell that left the forest mask, none of them judged | ignore |
| `sparse_woody`, `unstable_forest`, `no_data` | Trees below the forest rule (canopy cover from 0.05, about one crown in a cell, or mean height from 2 m), forest in an interval where the unit's forest mask moves by more than 15%, missing imagery or canopy height | ignore |
| `judged_intact`, `post_event_open` | Inside a candidate, both models report no loss in this interval | 0 |
| `stressed_recovered` | Inside a candidate, both models call the later date stressed and the next date forest. Written only with `routing.stressed_recovered: background` | 0 |
| `nonforest` | Not forest at the earlier date, and no trees to speak of | 0 |
| `stable_forest` | Forest on both dates, outside every candidate | 0 |
| `repair_added_full`, `repair_added_partial` | Loss added when the outline was [redrawn](#redrawing-the-outlines) | 1 |
| `repair_background` | Unlabelled ground that the redrawing found unchanged | 0 |
| `repair_loss_dropped`, `repair_background_dropped` | Loss or background that the photos did not support in the redrawing | ignore |

A run can change the label of a reason in its `config.yaml`. Round 2 sets `policy: {rejected_flagged: 0}`, so a confident joint rejection of a height candidate is background in the interval that flagged it, while a weak one stays unlabelled. The reason raster still records `rejected_flagged`, and the `candidates` layer of `labels.gpkg` keeps the status, the outcomes and both models' reasons of every candidate, so removing the line and building again (no new call) restores the default. The risk is real loss that both models miss: 1 of 33 rejections in the audit of the scale test, and one of five confident rejections the user read at the stage-1 check of round 2.

Where several rules claim a pixel, loss wins over ignore and ignore wins over background. The band is measured from the edge of the whole event, so a core that runs into an unlabelled extension has no band on that side.

An envelope has no band on its inside and a precise outline has no ring. Both were in the first plan and both were dropped after the example run. A 9.6 m band inside an envelope left a median of 48% of its area as labelled loss, and the uncertainty of an envelope lies outside it, where the ring already is. The ring around a precise outline hid the forest edge next to a clearcut, which is the contrast the model most needs. The widths are in `label.yaml` (`band_inside_envelope_m`, `margin_precise_m`), and `csdv label build --config FILE` builds the labels under other values without touching the packaged ones.

The forest rule of the grid runs is canopy height alone, so a roof or a rock face taller than 5 m is forest, and a lower one counts as scattered trees. `rules.never_green_ndvi` (off by default) treats a cell as non-forest when its NDVI never reaches the value on any date: `stable_forest`, `unstable_forest`, `forest_lost_unjudged`, `raised_prob` and `sparse_woody` become `nonforest` there, and the forest bands of `_aux.tif` follow. Everything a candidate paints stays as it is, so a loss that both models accept is still loss. The rule compares the largest NDVI over all dates and never one date, because a third of the forest cells of the example set fall below 0.10 on some date (leaf-off flights, uncalibrated radiometry). On the example set a value of 0.10 flags 0.4% of the forest cells, most of them roofs in downtown Flagstaff, and the only candidates that lie mostly on such cells are three roofs that both models rejected. A value of 0.15 reaches into living forest: dry conifer stands in Arizona and Colorado peak between 0.10 and 0.20. Most of the ground the rule moves is scattered trees, which change from unlabelled to background. A low value is the safer one, for a reason that showed only on the full sample of the scale test. Some flights carry almost no vegetation signal (the median NDVI of forest cells was about zero in one summer flight and in one November flight), so forest that was lost right after such a flight never has a high NDVI as forest. At 0.05 the ground vegetation that follows a harvest or a burn still lifts the cell above the value on a later date, and what stays flagged is ground with no vegetation at all: roofs, roads, rock slides, water. At 0.10 sparse regrowth stays below it, and dead or burned forest is flagged with the roofs. The scale test uses 0.05, which flags 0.15% of its forest cells. Choose the value from the run's own windows (`analysis/vlm_labeling/archive/2_scale_test/checks/never_green.py report`) and pass it with `--config`. Keeping that file as `config.yaml` in the label run folder lets `scripts/chpc/push_label_run.sh` send it and the build job on CHPC (`scripts/slurm/run_label_build.sbatch`) apply it. The candidates, the sample and the test for an unreliable forest mask keep the height-only rule, because cell NDVI exists only inside windows.

There is one loss class. The models judge severity for the whole outline, so cleared ground inside an envelope is often called partial, and the example run found bare ground labelled partial in a mine bench, a clearcut and a log landing. The reason raster keeps what the models said (`accepted_full` against `accepted_partial`), and the policy table can map stand-replacing loss to 2 again once severity is reliable at cell scale. The `events` layer keeps the severity of each event.

Labels are stored at 0.6 m and pooled to the model's output cells by `csdv_core.label.pooling.pool_change`. A cell is ignore when half of it is ignore. Otherwise it is loss when at least half of its labelled pixels are loss, background when at most 10% are, and ignore in between.

### Redrawing the outlines

A candidate is often smaller than its event, and the area a vision model draws around a diffuse candidate stays unlabelled (`extension_ignored`). On 144 loss cases read blind, the labels covered 62% of the ground that was clearly lost. `csdv label repair` redraws the loss of a finished label run from the photos and the canopy heights of both flights, and writes the result as a new label run. The source is only read. After the repair the labels covered 93% of the same ground. They also took in 16% of the ground the reader called unchanged, against 9% before. The reader misses some diffuse loss, so part of that is real. The thresholds were set on the same reads, so the numbers may flatter the method.

Two classifiers give each 2.4 m pixel a probability of loss. One is trained in the window itself, labelled loss against unchanged ground. The other is trained on the labels of about 140 other places and never sees its own unit. Their mean is evened out over superpixels that follow edges in the photos. The label then sets how much evidence is needed: 0.3 where it already says loss, 0.6 inside the area a vision model drew, 0.8 elsewhere. Trees that both flights see at the same height are added only inside the drawn area, or as a gap under 1,000 m2. In the drawn area the exception matters: burnt and thinned stands keep their height, and of the standing ground added there the reader saw 60% as lost or partly lost. New patches under 1,000 m2 are not added, while labelled loss is kept at any size. Dropped loss becomes unlabelled and never background. Added loss takes its cause from the labelled loss it is joined to, and no cause where it joins loss of different causes.

Five guards keep the label where the photos or heights cannot decide. A window with almost no unchanged forest keeps all its loss, and gains loss only inside the drawn area or where the canopy fell by 3 m and by half (`min_forest_m2`). Without standing trees to compare with, the classifiers can take forest itself for loss. An interval without heights on one of its dates keeps its label. The public height models fail on some flights and then show a standing forest at 2 m, and bare or defoliated trees look the same. So canopy that fell and stands again at the next flight is not added as loss, and where that holds for more than 40% of all fallen canopy in a window, the window keeps its label (`canopy_back` in `repair.csv`, settings `back_*`). The last interval of a window has no next flight, so it lacks this guard. Ground that holds loss in another interval gets no second loss. Ground whose verdicts speak against a loss (a disagreement, a disputed date, a rejection, stressed canopy) stays unlabelled. The thresholds are in the `repair` section of `label.yaml`.

```bash
# Where there is internet: heights of every window with loss, from the public archive
csdv label repair-heights --label-dir $RUN --heights $HEIGHTS --hold hold.txt
# Anywhere: the new label run, then pictures of 45 intervals before and after
csdv label repair --label-dir $RUN --out ${RUN}_repair --heights $HEIGHTS \
    --samples repair_samples.npz --hold hold.txt --workers 16
csdv label repair-look --label-dir $RUN --repaired ${RUN}_repair --out look
```

`--hold` names windows to leave as they are, such as reserved places. A window is redrawn from its own chips only, so nothing of a held window, or of a window in another split, enters a repair. The samples come from training chips alone. `repair_inputs.json` holds the hashes of the source, the samples, the hold list, the settings and the code. A stopped run goes on where it was, and a run with other inputs needs a folder of its own (`CSDV_REPAIR_TAG` in the CHPC chain, default `repair2`). `repair.csv` in the new run lists loss and background before and after for every interval. One interval takes about 12 seconds on one core. Unchanged files are links to the source run, so both folders must stay on one file system. The new run holds no `labels/` folder, because the event polygons of the source no longer match its rasters. On CHPC, `scripts/chpc/label_repair.sh run` does all steps for the runs behind the current map model and merges them. `run --reserved` afterwards redraws the reserved test places, from the repaired runs and into runs of their own. Scores on redrawn places compare with other scores on redrawn places only.

### A variant of the labels in a second run folder

A rule can be tried without touching the labels a model was trained on. A second run folder gets the same sample and the same answers and its own `config.yaml`. Nothing is drawn or asked again, because `build` only routes the answers that are there. The label run `scale_test_stressbg` was made this way from `scale_test`, with `routing.stressed_recovered: background` added to the configuration.

```bash
# Laptop: the small inputs, the stacks through a link, the new rule
BASE=results/chpc_exports/label/scale_test
NEW=results/chpc_exports/label/scale_test_stressbg
mkdir -p $NEW && cp -p $BASE/{windows.csv,units.csv,answers.jsonl,fire_perimeters.gpkg} $NEW/
cp -rp $BASE/candidates $NEW/ && ln -s ../scale_test/stacks $NEW/stacks
cp $BASE/config.yaml $NEW/config.yaml                 # then add the rule to it
csdv label build --label-dir $NEW --no-imagery --config $NEW/config.yaml   # to look at the labels
scripts/chpc/push_label_run.sh $NEW scale_test_stressbg

# CHPC: link the stacks of the base run, then build beside the four-band chips
ln -s ../scale_test/stacks "$CSDV_EXPORT_DIR/label/scale_test_stressbg/stacks"
sbatch $CSDV_SBATCH_CPU --output="$CSDV_LOG_DIR/%x-%j.out" \
    scripts/slurm/run_label_build.sbatch "$CSDV_EXPORT_DIR/label/scale_test_stressbg"
```

The build on CHPC writes the four-band chips of the variant again from the linked stacks (about 11 GB for the scale test), so that both folders are complete and a training job reads either one through `CSDV_PAIR_LABEL_DIR`. With `routing.stressed_recovered: background` the last lines of the build say how many candidate intervals of recovered stress became background.

## Chips

A chip is 512 by 512 px (307.2 m) on the global 0.6 m lattice, so it is the same ground whichever unit it is cut from. Its ID gives the EPSG code and the lattice position (`e26919_x904_y14972`).

| File | Bands |
|---|---|
| `<chip>_naip.tif` | Dates by four bands, named `YYYY-MM-DD_R` and so on |
| `<chip>_change.tif` | One per interval: 0 background, 1 loss, 255 ignore (2 is reserved for stand-replacing loss) |
| `<chip>_agent.tif` | One per interval: 1 harvest, 2 wind, 3 fire, 4 biotic mortality, 5 conversion, 6 other, 255 where there is no agreed loss or the models named different agents |
| `<chip>_reason.tif` | One per interval: the reason codes of `csdv_core.label.rules.Reason` |
| `<chip>_aux.tif` | Disturbance probability per interval (percent) and the forest mask per date. Not model inputs |

The label rasters need only the candidates, the answers and the cell layers, so `csdv label build --no-imagery` writes them on the laptop while the four-band chips stay on CHPC. The vector labels in `labels/labels.gpkg` (layers `events`, `reviewed_areas`, `candidates` and `acquisitions`, EPSG:5070) are the source of truth. Chips can be rebuilt from them.

`csdv pair` trains on these chips (`docs/guides/pair_model.md`). It reads `chips.parquet`, `_naip.tif`, `_change.tif`, `_agent.tif` and `_aux.tif`, pairs consecutive dates, and takes bands by their position, not by their names.

Windows can overlap, and a chip that lies in two windows is written once, with the labels of the first window in the order of `windows.csv`. `build` writes its tables and `labels.gpkg` anew for the windows it is given, so the last build of a run should select all of them.

## Sheets and diagnostics

`csdv label sheets` draws two kinds of sheet for windows whose stacks are on this machine. An overview sheet shows every date in natural colour and colour-infrared, and the label of every interval over the later date. A pair sheet shows one training sample at native resolution: the earlier date, the later date, the later date with the 0.6 m label, the reasons as flat colours, and the target pooled to 9.6 m, with the 2.4 m and 4.8 m targets beside it.

`build` writes three tables. `intervals.csv` has one row per window and interval with the share of each reason group, the class shares after pooling to each cell size, and where cells with a strong greenness loss ended up. `events_kept.csv` says how many output cells each accepted candidate keeps as loss after the band. `suspects.csv` lists clusters of forest-background cells with a strong greenness loss, which are the places to look for a disturbance that no candidate source flagged. The greenness score (`csdv_core.label.screen`) standardises the later date's NDVI given the earlier date's, against forest background of the same window. It is a diagnostic and a guard, not a label, and it has no value where the whole window changed.

## A map page to share

`csdv label webmap` writes a folder with one static page for a label run. An overview map shows every place by what it was chosen for. A place opens with the image before and after each interval (one key flips between them), the loss labels by cause, the candidates that were rejected, and the probability map of the pair model that proposed candidates. A second tab holds example events of each cause, picked across places.

```
csdv label webmap --label-dir "$CSDV_EXPORT_DIR/label/round2" --out ~/public_html/csdv_round2 \
    --export-dir "$CSDV_EXPORT_DIR" --data-root "$CSDV_DATA_ROOT" --workers 7
```

The folder holds plain files only, so any web server can serve it, and `index.html` also opens from disk. On CHPC a folder under `~/public_html` is served at `https://home.chpc.utah.edu/~<uNID>/` and is public. Images come from the NAIP mosaics under `--data-root` and are drawn at `--resolution` metres (1.2 by default). Without mosaics the 3 m quicklooks of the exports are used, which is enough to test the page on a laptop. The first place is drawn alone, and the build stops when the whole page is projected to pass `--budget-gb`. A second build keeps the images that exist.

An event is stored once for every window that covers it. The page counts and draws it once.

## Notes

The label of an interval describes live trees that were removed or died in it. Ground that was cleared earlier, or dead trees that are removed later, counts as background when both models report no new loss, even though the two images differ. The classifier may still respond to a defoliated canopy or to the removal of dead trees, because both change the image strongly. The labels leave the first unlabelled and call the second background where the models are sure.

Jointly rejected candidates are unlabelled only in the interval that flagged them. About one joint rejection in twelve was a real disturbance in the pilot.

The forest mask comes from the canopy height model, which can sit low over a whole unit on one date. Single-date dips are filled, and intervals in which the unit's forest area still moves by more than 15% lose their unverified forest background.

Model IDs and the prompt version are stored with every event (`label_source`), because the models will change.
