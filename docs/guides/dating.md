# Dating patches: when was the forest lost?

A mapped patch says that canopy was lost between two NAIP flights, usually two to three years apart. `csdv dating` narrows that interval to a window of dates from public satellite scenes. A patch gets a date only where the signal is clear. Every other patch keeps its two flight dates and a word that says why.

![The four steps of the method, and two dated patches](../images/dating/overview.jpg)

*Top: the steps. Below: two patches with the NAIP pair, Sentinel-2 chips (shortwave infrared, near infrared, red) and the series of the patch. Grey bars are the noise of each scene, dashed lines the flights, the yellow band the window. The first patch lost forest twice, to a clearing in March 2024 and to Hurricane Helene on 27 September 2024, and its window holds both. The second is a faint harvest, dated to ten days.*

## How it works

1. **Read.** Sentinel-2 for intervals that start in 2017 or later, Landsat 5, 7, 8 and 9 for earlier ones, from three years before the first flight to 18 months after the second. Clouds and shadows are masked with the scene's own mask. The scenes are read from the Planetary Computer and need no account.
2. **Compare.** For each clear scene the patch is reduced to one number per index (NDVI and NBR): its mean minus the mean of forest within 400 m that no patch touches. Season, haze and drought act on both and cancel out. What remains of the season is learned from the years before the first flight, the patch's *normal year*.
3. **Ask two questions.** *Was there a loss between the flights?* A patch that stays near its normal year is set against one that falls below it and stays lower. The ratio of the two is the evidence. *When?* Every gap between two clear scenes is a possible date. The loss is measured against small changes before it, so that a faint early dip does not take the date of a larger loss.
4. **Answer, or decline.** The window is the shortest run of dates that holds the loss with a probability of 95%. It starts at the last scene before the loss and ends at the first scene after it, so the loss is often seen at the end of the window.

How noisy each scene is comes from test places: outlines of real patches moved onto forest where the map shows no loss. Half of them measure the noise. The other half are dated like patches, and any date they get is false. The share of false dates is reported with every run.

### Why a patch has no date

| `date_status` | Meaning |
|---|---|
| `dated` | The window is in `date_lo` and `date_hi` |
| `no clear loss` | The patch does not leave its normal year clearly enough. Most often a small or slight loss |
| `two dates` | A first loss and a larger one lie apart, and no single date is right. Both windows are kept |
| `came back` | Back to normal within 6 to 18 months, such as flooding or defoliation |
| `gradual` | A slow slide fits better than a step |
| `too few scenes` | Not enough clear scenes before, between or after the flights |

## Running it

On CHPC, after the patch layer of the block exists and before its recovery records (see [workflow_chpc.md](../workflow_chpc.md)):

```bash
source scripts/chpc/env.sh && activate_csdv
scripts/chpc/dating.sh run indiana__wind_c_s1 --only q3908662 --dry-run   # the jobs, nothing sent
scripts/chpc/dating.sh run indiana__wind_c_s1 --only q3908662             # one quad as a test
scripts/chpc/dating.sh run indiana__wind_c_s1                             # the block, and again for what is left
scripts/chpc/dating.sh status indiana__wind_c_s1
```

The download is an array on the data transfer partition, one task per quad, `CSDV_DATING_FETCH_TASKS` (4) at a time. One CPU job then dates all quads and writes the table. A year that is on disk is not read again.

The same steps work on any machine:

```bash
P="--patches blocks/indiana__wind_c_s1/patches.gpkg --store dating/values"
csdv dating fetch $P --forest "run_layers/{unit}/default/layers/forest.tif" --unit q3908662
csdv dating compute $P --runs dating/runs
csdv dating units $P --runs dating/runs                    # the run ID, and the state of every quad
csdv dating collect $P --runs dating/runs --run-id RUN_ID
```

`--sensor landsat` on `fetch` and `compute` uses Landsat for every interval, for tests.

### Cost

Measured on a laptop at home, per quad. Not yet measured on CHPC.

| Step | Time | Volume |
|---|---|---|
| Download | 8 to 12 minutes | 5 to 10 GB read, 5 to 10 MB kept |
| Dating | 5 to 20 seconds on one core | |

A block of 80 quads would then take about 3 hours with four downloads at a time, and read about half a terabyte.

## What is stored

`dates.parquet` lies beside `patches.gpkg` and has one row per patch, dated or not. Join it on `layer` and `patch_id`. `csdv dating columns` prints every column with its definition.

| Columns | What they tell |
|---|---|
| `date_lo`, `date_hi`, `date_best`, `window_days` | The window, the most likely day in it, and its width. For a patch without a date, the two flights |
| `date_status`, `date_source` | Dated or why not. `sentinel-2`, `landsat` or `naip_interval` |
| `date_strength` | `strong` or `weak`, from the next two |
| `evidence` | Log odds of a loss in the interval against none. Kept for every patch, so that a stricter or looser rule needs no new run |
| `peak_share` | Probability of the single gap between scenes that holds `date_best`. Near 1 where the date is sharp |
| `drop_ndvi`, `drop_nbr`, `later_diff`, `slide` | Size of the loss, what is left of it 6 to 18 months later, and how gradual it was |
| `first_sign_lo`, `first_sign_hi`, `main_lo`, `main_hi` | The window of the first departure from normal and the window of the main loss |
| `n_before`, `n_inside`, `n_after` | Clear scenes before, between and after the flights |
| `date_a`, `date_b`, `layer`, `patch_id`, `unit`, `run_id` | The flights, the keys, and the run that made the row |

`dates.json` holds the counts, the share of test places with a date, the settings and the hours. The values per patch and scene are kept too (5 to 10 MB a quad), so new settings need `compute` only, which takes seconds.

A recovery release takes the dates with it. `recovery.sh run` finds `dates.parquet`, writes it into the release as a fourth table, and fills `date_lo`, `date_hi`, `date_best`, `date_source` and `years_since_loss` of the dated patches. No record is computed again.

## How good are the dates?

Tested in December 2026 on seven quads in Indiana, Georgia and North Carolina (5,658 patches), with the packaged code and public files. The settings were tuned on some of these quads, so treat the numbers as a first look and not as an accuracy assessment.

| Check | Result |
|---|---|
| Patches with a date | 60%. The median window is 32 days, and a quarter are 15 days or shorter |
| Losses read by eye with a clear date (29) | Sentinel-2 dates 28, and 27 windows agree |
| Patches that an interpreter confirmed on an earlier version (21) | Sentinel-2 dates 17, and all agree. Landsat dates 17, and 14 agree |
| Wind patches of Hurricane Helene (790) | Sentinel-2 dates 492, and 86% of the windows hold the day. Some of these patches were lost to other causes |
| Test places without a loss (1,001) | 11 get a date (1%) |

**Sentinel-2 or Landsat.** Both were run on the same 4,374 patches of intervals from 2016 on. They date as many (55% and 54%), and where both give a date, 97% of the windows overlap. With Landsat 8 alone, as thin as the record was in 2012, 98% overlap and the median window grows from 40 to 75 days. For first flights before 2016, 99% of the Landsat windows hold the loss year of LCMS where LCMS sees the loss, and a random year of the interval would do so in about 40%. LCMS uses Landsat too, so this is not a fully independent check, and it covers larger losses. For first flights in 2016 Landsat dates more patches than Sentinel-2 (70% against 54%) with narrower windows, which is why Sentinel-2 takes over in 2017.

**Where it is weaker.**

- Small or slight losses, and cuts in leafless hardwoods, get no date or a window of months. Indiana has 46 to 48% of recent patches dated, against 60% in Georgia and 68% in North Carolina.
- A patch that holds two events gets one wide window, or `two dates`.
- Dates marked `weak` are right less often: for Helene 75%, against 88% of those marked `strong`.
- A date is the date of a spectral change. Flooding can pass as a loss.

## Settings

All settings are in `src/csdv_core/config/dating.yaml`. A change there, or in the code, gives a new run ID, so dates of two settings never mix. A change of the sensors, the places or the years read also means that the scenes are read again. The functions are listed in [disturbance_api.md](../disturbance_api.md#dates-of-patches-csdv_coredating).
