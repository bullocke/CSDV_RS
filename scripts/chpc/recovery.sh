#!/usr/bin/env bash
# Recovery records of a block's disturbance patches: height, cover, crowns
# and biomass of every patch in every image year of the public NAIP-CHM
# archive, as tables that are read over the web, and a page. Run on CHPC,
# after `source scripts/chpc/env.sh` and `activate_csdv`.
#
#   scripts/chpc/recovery.sh run FOLDER [--only UNIT[,UNIT...]] [--release NAME]
#                                [--title TEXT] [--note TEXT] [--reuse FOLDER]
#                                [--dry-run]
#       FOLDER is the block's patch layer, $CSDV_EXPORT_DIR/blocks/FOLDER
#       (`region.sh patches ... --page FOLDER` writes it). Three jobs:
#         1. an array on the data transfer partition, one task per quad,
#            which reads the height models of the quad's patches for every
#            archive year (scripts/slurm/run_recovery_fetch.sbatch),
#         2. an array on CPU nodes, task i after fetch task i, which makes
#            the quad's records (scripts/slurm/run_recovery_compute.sbatch),
#         3. one job that closes the run when the array has ended: the
#            run's row and costs, the release and the page.
#       A quad whose records exist is left out, so the command is given
#       again for what is left (a failed read, a task out of time). The
#       release is built when every quad is done.
#       A block mapped by another model has a layer and a FOLDER of its own,
#       BLOCK__RUN (indiana__wind_c_s1). config/grid/default_maps.csv says
#       which layer is a block's current map. Its records go to a run, a
#       height store, a release and a page of their own, and those of the
#       earlier map stay. --reuse FOLDER2 names a layer of the same block
#       whose height models are still on scratch: ground that both need is
#       copied and not read from the archive again.
#       --note is a paragraph for the README of the release: what a reader
#       has to know about this map.
#       When the layer is dated (scripts/chpc/dating.sh, its dates.parquet
#       lies beside patches.gpkg), the release takes the dates with it.
#       The same holds for the site table: a sites.parquet beside
#       patches.gpkg goes into the release.
#       --only takes a few quads as a test: the release is then
#       FOLDER_test and the page FOLDER_test, and both are replaced by the
#       next test.
#   scripts/chpc/recovery.sh status FOLDER
#       Quads done, fetched and waiting, your recovery jobs, the size of
#       the height models on scratch and of the web folder, and the costs
#       of the run so far.
#
# `scripts/chpc/region.sh recovery ...` is the same command.
#
# Where things go:
#   height models   $CSDV_RECOVERY_CACHE/heights/<unit>/ (default
#                   /scratch/general/vast/$USER/csdv_recovery). Transient:
#                   scratch is purged after 60 days without access, and the
#                   archive has them again. About 2 GB a quad for ten years.
#                   A layer BLOCK__RUN uses heights__BLOCK__RUN/<unit>/: the
#                   rasters hold only the ground near the layer's patches.
#   run folders     $CSDV_RECOVERY_DIR/runs/<layer>__<key>/ (default
#                   $CSDV_STORE/recovery). The key names the code versions
#                   and the settings, so new code writes to a new folder.
#   release, page   $CSDV_RECOVERY_PAGE_DIR (default
#                   $CSDV_PUBLIC_HTML/csdv_recovery): releases/<name>/ and
#                   FOLDER/. Public, and counted against the home quota: a
#                   block of 38,000 patches takes about 200 MB.
#
# Settings, all in scripts/chpc/env.sh (optional but the first):
#   CSDV_SBATCH_CPU             Slurm options of the CPU allocation.
#   CSDV_BIOME_LAYER            the biome layer of `naipcrowns biomes`.
#                               Default: $CSDV_RECOVERY_DIR/biomes/
#                               resolve_biomes_conus.parquet, made by a small
#                               job of the first run when it is missing.
#   CSDV_GEDI_SHOTS             folder of GEDI shots by quad (<quad>.parquet
#                               with shot_number, time, lon, lat). With it a
#                               run writes the table patch_shots. Unset or
#                               missing: no such table.
#   CSDV_RECOVERY_FETCH_TASKS   fetch tasks at once, the connections the
#                               archive sees (default 4).
#   CSDV_RECOVERY_TASKS         compute tasks at once (default 40).
#   CSDV_RECOVERY_CONTACT       an address for the archive's operators,
#                               sent with every read.
#   CSDV_PUBLIC_URL             the web address of $CSDV_PUBLIC_HTML, for
#                               the example queries of the release.

set -euo pipefail

STEP="${1:-}"
[[ -n "$STEP" ]] && shift
FOLDER="" ONLY="" RELEASE="" TITLE="" REUSE="" NOTE="" DRY=0
while (($#)); do
    case "$1" in
        --only) ONLY="${2:?--only needs unit IDs}"; shift 2 ;;
        --release) RELEASE="${2:?--release needs a name}"; shift 2 ;;
        --note) NOTE="${2:?--note needs a text}"; shift 2 ;;
        --reuse) REUSE="${2:?--reuse needs a block folder}"; shift 2 ;;
        --title) TITLE="${2:?--title needs a text}"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        -h | --help) sed -n '2,/^$/p' "$0" | sed '$d'; exit 0 ;;
        -*) echo "Unknown option: $1" >&2; exit 2 ;;
        *)
            [[ -z "$FOLDER" ]] || { echo "One FOLDER at a time, got $FOLDER and $1" >&2; exit 2; }
            FOLDER="$1"; shift ;;
    esac
done
case "$STEP" in
    run | status) ;;
    *) echo "usage: $0 run|status FOLDER [--only UNITS] [--release NAME] [--title TEXT] [--note TEXT] [--reuse FOLDER] [--dry-run]" >&2; exit 2 ;;
esac
: "${FOLDER:?give the block folder, as in \$CSDV_EXPORT_DIR/blocks/FOLDER}"

: "${CSDV_REPO:?source scripts/chpc/env.sh first}"
: "${CSDV_SBATCH_CPU:?CSDV_SBATCH_CPU is not set in scripts/chpc/env.sh}"
cd "$CSDV_REPO"
mkdir -p "$CSDV_LOG_DIR" "$CSDV_MANIFEST_DIR"

LAYER="$CSDV_EXPORT_DIR/blocks/$FOLDER/patches.gpkg"
[[ -f "$LAYER" ]] || { echo "ERROR: no patch layer at $LAYER" >&2; exit 1; }
CACHE="${CSDV_RECOVERY_CACHE:-/scratch/general/vast/$USER/csdv_recovery}"
# The height store of a layer. A store holds the ground near one layer's patches.
store_of() { if [[ "$1" == *__* ]]; then echo "$CACHE/heights__$1"; else echo "$CACHE/heights"; fi; }
STORE="$(store_of "$FOLDER")"
# indiana__wind_c_s1 is the block indiana. The tables name the layer
# <block>__<model>, with the model read from the patches.
BLOCK="${FOLDER%%__*}"
REUSE_STORE=""
if [[ -n "$REUSE" ]]; then
    REUSE_STORE="$(store_of "$REUSE")"
    [[ "${REUSE%%__*}" == "$BLOCK" && "$REUSE_STORE" != "$STORE" ]] ||
        { echo "ERROR: --reuse takes another layer of the block $BLOCK, got $REUSE" >&2; exit 2; }
    [[ -d "$REUSE_STORE" ]] ||
        { echo "ERROR: no height models at $REUSE_STORE (purged?). Leave --reuse out to read all from the archive." >&2; exit 1; }
fi
CURRENT="$(awk -F, -v b="$BLOCK" '$1 == b {print $2}' config/grid/default_maps.csv 2>/dev/null || true)"
HOME_DIR="${CSDV_RECOVERY_DIR:-$CSDV_STORE/recovery}"
RUNS="$HOME_DIR/runs"
BIOMES="${CSDV_BIOME_LAYER:-$HOME_DIR/biomes/resolve_biomes_conus.parquet}"
if [[ -n "${CSDV_GEDI_SHOTS:-}" && ! -d "$CSDV_GEDI_SHOTS" ]]; then
    echo "No GEDI shots at $CSDV_GEDI_SHOTS: the run writes no patch_shots." >&2
    unset CSDV_GEDI_SHOTS
fi
[[ -n "${CSDV_GEDI_SHOTS:-}" ]] && export CSDV_GEDI_SHOTS
WEB="${CSDV_RECOVERY_PAGE_DIR:-${CSDV_PUBLIC_HTML:?set CSDV_PUBLIC_HTML or CSDV_RECOVERY_PAGE_DIR in scripts/chpc/env.sh}/csdv_recovery}"

# The crown and biomass code comes from naipcrowns, a sibling clone installed
# into the environment. Stop before anything is submitted when this shell's
# python cannot import what the fetch, compute and closing jobs import, and
# show which python that is and what it said.
NEEDS="numba, scipy.ndimage, skimage, rasterio, pyogrio, pyarrow.parquet"
NEEDS+=", geopandas, shapely, PIL, matplotlib, yaml, naipcrowns.segment"
NEEDS+=", naipcrowns.tiles, naipcrowns.agb, naipcrowns.national.biomes"
NEEDS+=", naipcrowns.national.agbpass, csdv_core.recovery.run"
NEEDS+=", csdv_core.recovery.crowns, csdv_core.recovery.release"
NEEDS+=", csdv_core.recovery.page"
if ! IMPORT_ERR="$(python -c "import $NEEDS" 2>&1)"; then
    cat >&2 <<EOF
ERROR: this shell's python cannot import what the recovery records need
(the packages of environment.yml, and naipcrowns with its modules
national.biomes and national.agbpass).
  python: $(command -v python || echo "none on PATH")
  error:  $(tail -n 1 <<<"$IMPORT_ERR")
If that python is not the one of the environment ${CSDV_ENV:-of env.sh}, run
activate_csdv in this shell first. If the error names a package of
environment.yml, the environment is older than that file: add the package
with mamba (mamba install -n ${CSDV_ENV:-ENV} --freeze-installed NAME), not
with pip. If naipcrowns is missing or has no such modules (in December 2026
they are not yet on the main branch of
https://github.com/bullocke/naip-crowns), install a clone that holds them
from the activated environment:
  python -m pip install --no-deps --no-build-isolation -e <clone>
The run ID holds a digest of the modules of that clone that make crowns and
biomass, so use one whose package does not change while a block runs (a
detached worktree does this).
EOF
    exit 1
fi

# The run ID and the quads that are not done, from the code as it is now.
UNITS_ARGS=(--patches "$LAYER" --block "$BLOCK" --store "$STORE" --runs "$RUNS")
[[ -n "$ONLY" ]] && UNITS_ARGS+=(--only "$ONLY")
LIST="$(csdv recovery units "${UNITS_ARGS[@]}" --all)"
RUN_ID="$(awk '$1 == "run_id" {print $2}' <<<"$LIST")"
: "${RUN_ID:?csdv recovery units gave no run ID}"
N_ALL=$(grep -vc '^run_id' <<<"$LIST" || true)
N_DONE=$(awk '$4 == "done"' <<<"$LIST" | wc -l)
N_FETCHED=$(awk '$4 == "fetched"' <<<"$LIST" | wc -l)
N_NEW=$(awk '$4 == "new"' <<<"$LIST" | wc -l)

if [[ -n "$CURRENT" && "$CURRENT" != "$FOLDER" ]]; then
    echo "NOTE: the current map of $BLOCK is the layer $CURRENT (config/grid/default_maps.csv). This is $FOLDER."
fi

if [[ "$STEP" == status ]]; then
    echo "== Run $RUN_ID"
    echo "quads: $N_ALL in the layer, $N_DONE done, $N_FETCHED fetched and waiting for their records, $N_NEW not fetched"
    awk '$4 != "done" && $1 != "run_id" {print "  " $1, $4}' <<<"$LIST" | head -20
    echo
    echo "== Your recovery jobs"
    squeue -h -u "$USER" -o "%.14i %.22j %.9T %.10M %R" | grep -E "csdv_r(fetch|comp|close|biomes)" |
        sort -k2 | uniq -c -f1 | head -20 || echo "  none in the queue"
    echo
    echo "== Tasks that did not end well in the last 3 days"
    sacct -u "$USER" -S "$(date -d '3 days ago' +%F)" -X -n \
        --state=FAILED,TIMEOUT,OUT_OF_MEMORY,NODE_FAIL,CANCELLED \
        -o "JobID%20,JobName%22,State%14,Elapsed%10" 2>/dev/null |
        grep -E "csdv_r(fetch|comp|close|biomes)" | tail -n 12 || echo "  none"
    echo "A cancelled compute task waited for a fetch or biome job that failed."
    echo "A task's log: $CSDV_LOG_DIR/<job name>-<job>_<task>.out"
    echo
    echo "== Sizes"
    du -sh "$STORE" 2>/dev/null || echo "no height models at $STORE"
    du -sh "$RUNS/$RUN_ID" 2>/dev/null || echo "no run folder yet"
    du -sh "$WEB" 2>/dev/null || echo "nothing at $WEB yet"
    if [[ -f "$RUNS/$RUN_ID/cost.csv" ]]; then
        echo
        echo "== Costs of the run when it was last closed ($RUNS/$RUN_ID/cost.csv)"
        python - "$RUNS/$RUN_ID/cost.csv" <<'PY'
import sys

import pandas as pd

cost = pd.read_csv(sys.argv[1])
total = cost.select_dtypes("number").sum()
print(
    f"{len(cost)} quads, {int(total['patches'])} patches, {int(total['patch_years'])} patch years\n"
    f"compute {(total['crown_seconds'] + total['metric_seconds']) / 3600:.1f} core hours "
    f"(crowns {total['crown_seconds'] / 3600:.1f}, metrics {total['metric_seconds'] / 3600:.1f})\n"
    f"fetch {total['fetch_seconds'] / 3600:.1f} task hours, {total['network_mb'] / 1e3:.1f} GB read, "
    f"{total['disk_mb'] / 1e3:.1f} GB on disk, {int(total['requests'])} requests"
)
PY
    fi
    exit 0
fi

# ---------------------------------------------------------------- run
TEST=0
[[ -n "$ONLY" ]] && TEST=1
NAME="${RELEASE:-${FOLDER}_v1}"
PAGE="$FOLDER"
if ((TEST)); then
    NAME="${FOLDER}_test"
    PAGE="${FOLDER}_test"
fi
ROWS="$CSDV_MANIFEST_DIR/recovery_${FOLDER}_$(date +%Y%m%d_%H%M%S).txt"
N=$((N_FETCHED + N_NEW))

echo "== Run $RUN_ID"
echo "quads: $N_ALL named, $N_DONE done, $N to do ($N_NEW of them not fetched yet)"
echo "GEDI shots: ${CSDV_GEDI_SHOTS:-none}    dates: $([[ -f "${LAYER%/*}/dates.parquet" ]] && echo yes || echo no)    sites: $([[ -f "${LAYER%/*}/sites.parquet" ]] && echo yes || echo no)"
echo "height models: $STORE${REUSE_STORE:+, shared ground copied from $REUSE_STORE}"
df -h "$CACHE" 2>/dev/null | tail -n 1 || true
echo "release: $WEB/releases/$NAME    page: $WEB/$PAGE"

say() { printf 'would submit:'; printf ' %q' "$@"; echo; }
read -r -a CPU <<<"$CSDV_SBATCH_CPU"

PREP=""
if [[ ! -f "$BIOMES" ]]; then
    CMD=(sbatch --parsable --output="$CSDV_LOG_DIR/%x-%j.out"
        scripts/slurm/run_recovery_biomes.sbatch "$BIOMES")
    echo "No biome layer at $BIOMES: a small job makes it."
    if ((DRY)); then say "${CMD[@]}"; PREP="BIOMES"; else
        PREP="$("${CMD[@]}")"; PREP="${PREP%%;*}"; echo "biome job: $PREP"
    fi
fi

COMPUTE=""
if ((N > 0)); then
    FETCH_CMD=(sbatch --parsable --job-name="csdv_rfetch_$FOLDER"
        --array="1-$N%${CSDV_RECOVERY_FETCH_TASKS:-4}"
        --output="$CSDV_LOG_DIR/%x-%A_%a.out"
        scripts/slurm/run_recovery_fetch.sbatch "$ROWS" "$LAYER" "$STORE")
    [[ -n "$REUSE_STORE" ]] && FETCH_CMD+=("$REUSE_STORE")
    if ((DRY)); then
        say "${FETCH_CMD[@]}"; FETCH="FETCH"
    else
        mkdir -p "$STORE" "$RUNS"
        { echo unit; awk '$4 == "new" || $4 == "fetched" {print $1}' <<<"$LIST"; } >"$ROWS"
        FETCH="$("${FETCH_CMD[@]}")"; FETCH="${FETCH%%;*}"
        echo "fetch array: $FETCH, $N tasks, ${CSDV_RECOVERY_FETCH_TASKS:-4} at once. Rows: $ROWS"
    fi
    # Task i waits for fetch task i and is cancelled when that one fails.
    DEP="aftercorr:$FETCH"
    [[ -n "$PREP" ]] && DEP="$DEP,afterok:$PREP"
    COMPUTE_CMD=(sbatch --parsable "${CPU[@]}" --job-name="csdv_rcomp_$FOLDER"
        --array="1-$N%${CSDV_RECOVERY_TASKS:-40}"
        --dependency="$DEP" --kill-on-invalid-dep=yes
        --output="$CSDV_LOG_DIR/%x-%A_%a.out"
        scripts/slurm/run_recovery_compute.sbatch "$ROWS" "$LAYER" "$BLOCK"
        "$STORE" "$RUNS" "$BIOMES" "$RUN_ID")
    if ((DRY)); then
        say "${COMPUTE_CMD[@]}"; COMPUTE="COMPUTE"
    else
        COMPUTE="$("${COMPUTE_CMD[@]}")"; COMPUTE="${COMPUTE%%;*}"
        echo "compute array: $COMPUTE, $N tasks"
    fi
fi

CLOSE_CMD=(sbatch --parsable "${CPU[@]}" --job-name="csdv_rclose_$FOLDER"
    --mem=24G --time=02:00:00 --output="$CSDV_LOG_DIR/%x-%j.out")
[[ -n "$COMPUTE" ]] && CLOSE_CMD+=(--dependency="afterany:$COMPUTE")
CLOSE_CMD+=(scripts/slurm/run_csdv_cpu.sbatch recovery collect
    --patches "$LAYER" --block "$BLOCK" --runs "$RUNS" --run-id "$RUN_ID"
    --release-root "$WEB/releases" --release "$NAME" --page "$WEB/$PAGE"
    --title "${TITLE:-Disturbance patches by year of change: $FOLDER}")
[[ -n "${CSDV_PUBLIC_URL:-}" ]] &&
    CLOSE_CMD+=(--base-url "${CSDV_PUBLIC_URL%/}/csdv_recovery/releases/$NAME")
[[ -f "${LAYER%/*}/dates.parquet" ]] && CLOSE_CMD+=(--dates "${LAYER%/*}/dates.parquet")
[[ -f "${LAYER%/*}/sites.parquet" ]] && CLOSE_CMD+=(--sites "${LAYER%/*}/sites.parquet")
if ((TEST)); then
    CLOSE_CMD+=(--partial --note "A test on the quads $ONLY.${NOTE:+ $NOTE}")
elif [[ -n "$NOTE" ]]; then
    CLOSE_CMD+=(--note "$NOTE")
fi
if ((DRY)); then
    say "${CLOSE_CMD[@]}"
else
    mkdir -p "$WEB/releases"
    CLOSE="$("${CLOSE_CMD[@]}")"; CLOSE="${CLOSE%%;*}"
    echo "closing job: $CLOSE"
    echo
    echo "Watch:  scripts/chpc/recovery.sh status $FOLDER"
    echo "Result: tail -n 8 $CSDV_LOG_DIR/csdv_rclose_$FOLDER-$CLOSE.out"
fi
