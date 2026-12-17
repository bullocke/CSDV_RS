#!/usr/bin/env bash
# Date the disturbance patches of a block inside their NAIP interval, from
# public Sentinel-2 and Landsat scenes. Run on CHPC, after
# `source scripts/chpc/env.sh` and `activate_csdv`.
#
#   scripts/chpc/dating.sh run FOLDER [--only UNIT[,UNIT...]] [--dry-run]
#       FOLDER is the block's patch layer, $CSDV_EXPORT_DIR/blocks/FOLDER.
#       Two jobs:
#         1. an array on the data transfer partition, one task per quad,
#            which reads the scenes and keeps one number per patch and date
#            (scripts/slurm/run_dating_fetch.sbatch),
#         2. one job on a CPU node when the array has ended, which dates the
#            patches of every quad and joins them to one table
#            (scripts/slurm/run_dating_close.sbatch).
#       A quad that is done is left out, so the command is given again for
#       what is left. The table is written when every quad is done:
#       $CSDV_EXPORT_DIR/blocks/FOLDER/dates.parquet, with dates.json beside
#       it. The patch layer is not changed.
#       --only takes a few quads as a test and writes no table.
#   scripts/chpc/dating.sh status FOLDER
#       Quads done, fetched and waiting, the jobs, and the summary.
#
# Run it after `region.sh patches` and before `recovery.sh run`: the recovery
# release takes the dates with it.
#
# Where things go:
#   numbers     $CSDV_DATING_DIR/values/<layer>/<unit>/ (default
#               $CSDV_STORE/dating). Kept: new settings need no new reads.
#   run folders $CSDV_DATING_DIR/runs/<layer>__<key>/. The key names the code
#               and the settings.
#
# Settings, in scripts/chpc/env.sh:
#   CSDV_SBATCH_CPU            Slurm options of the CPU allocation.
#   CSDV_DATING_FETCH_TASKS    fetch tasks at once (default 4), each with 8
#                              reads at once.

set -euo pipefail

STEP="${1:-}"
[[ -n "$STEP" ]] && shift
FOLDER="" ONLY="" DRY=0
while (($#)); do
    case "$1" in
        --only) ONLY="${2:?--only needs unit IDs}"; shift 2 ;;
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
    *) echo "usage: $0 run|status FOLDER [--only UNITS] [--dry-run]" >&2; exit 2 ;;
esac
: "${FOLDER:?give the block folder, as in \$CSDV_EXPORT_DIR/blocks/FOLDER}"
: "${CSDV_REPO:?source scripts/chpc/env.sh first}"
: "${CSDV_SBATCH_CPU:?CSDV_SBATCH_CPU is not set in scripts/chpc/env.sh}"
cd "$CSDV_REPO"
mkdir -p "$CSDV_LOG_DIR" "$CSDV_MANIFEST_DIR"

LAYER="$CSDV_EXPORT_DIR/blocks/$FOLDER/patches.gpkg"
[[ -f "$LAYER" ]] || { echo "ERROR: no patch layer at $LAYER" >&2; exit 1; }
HOME_DIR="${CSDV_DATING_DIR:-$CSDV_STORE/dating}"
STORE="$HOME_DIR/values"
RUNS="$HOME_DIR/runs"
FOREST="$CSDV_EXPORT_DIR/run_layers/{unit}/default/layers/forest.tif"

NEEDS="numba, scipy.sparse, rasterio, pyogrio, pyarrow.parquet, geopandas"
NEEDS+=", pystac_client, planetary_computer, csdv_core.dating.run"
if ! IMPORT_ERR="$(python -c "import $NEEDS" 2>&1)"; then
    echo "ERROR: this shell's python cannot import what the dating needs." >&2
    echo "  python: $(command -v python || echo "none on PATH")" >&2
    echo "  error:  $(tail -n 1 <<<"$IMPORT_ERR")" >&2
    echo "Run activate_csdv first. A missing package is in environment.yml: add it with mamba, not pip." >&2
    exit 1
fi

ARGS=(--patches "$LAYER" --store "$STORE" --runs "$RUNS")
LIST="$(csdv dating units "${ARGS[@]}" ${ONLY:+--only "$ONLY"})"
RUN_ID="$(awk '$1 == "run_id" {print $2}' <<<"$LIST")"
: "${RUN_ID:?csdv dating units gave no run ID}"
count() { awk -v s="$1" '$1 != "run_id" && $3 == s' <<<"$LIST" | wc -l; }
N_DONE=$(count "done") N_FETCHED=$(count fetched) N_NEW=$(count new)

echo "== Run $RUN_ID"
echo "quads: $N_DONE done, $N_FETCHED fetched and not dated, $N_NEW not fetched"

if [[ "$STEP" == status ]]; then
    awk '$1 != "run_id" && $3 != "done" {print "  " $1, $3}' <<<"$LIST" | head -20
    echo
    echo "== Your dating jobs"
    squeue -h -u "$USER" -o "%.14i %.24j %.9T %.10M %R" | grep -E "csdv_d(fetch|close)" ||
        echo "  none in the queue"
    echo
    echo "== Tasks that did not end well in the last 3 days"
    sacct -u "$USER" -S "$(date -d '3 days ago' +%F)" -X -n \
        --state=FAILED,TIMEOUT,OUT_OF_MEMORY,NODE_FAIL,CANCELLED \
        -o "JobID%20,JobName%24,State%14,Elapsed%10" 2>/dev/null |
        grep -E "csdv_d(fetch|close)" | tail -n 12 || echo "  none"
    echo
    du -sh "$STORE" 2>/dev/null || echo "nothing fetched yet"
    if [[ -f "$RUNS/$RUN_ID/dates.json" ]]; then
        echo
        echo "== Summary ($RUNS/$RUN_ID/dates.json)"
        sed -n '/"units"/,/"compute_hours"/p' "$RUNS/$RUN_ID/dates.json"
    fi
    exit 0
fi

# ---------------------------------------------------------------- run
say() { printf 'would submit:'; printf ' %q' "$@"; echo; }
read -r -a CPU <<<"$CSDV_SBATCH_CPU"
ROWS="$CSDV_MANIFEST_DIR/dating_${FOLDER}_$(date +%Y%m%d_%H%M%S).txt"
FETCH=""
if ((N_NEW > 0)); then
    CMD=(sbatch --parsable --job-name="csdv_dfetch_$FOLDER"
        --array="1-$N_NEW%${CSDV_DATING_FETCH_TASKS:-4}"
        --output="$CSDV_LOG_DIR/%x-%A_%a.out"
        scripts/slurm/run_dating_fetch.sbatch "$ROWS" "$LAYER" "$STORE" "$FOREST")
    if ((DRY)); then say "${CMD[@]}"; FETCH="FETCH"; else
        mkdir -p "$STORE" "$RUNS"
        { echo unit; awk '$1 != "run_id" && $3 == "new" {print $1}' <<<"$LIST"; } >"$ROWS"
        FETCH="$("${CMD[@]}")"; FETCH="${FETCH%%;*}"
        echo "fetch array: $FETCH, $N_NEW tasks. Rows: $ROWS"
    fi
fi
CMD=(sbatch --parsable "${CPU[@]}" --job-name="csdv_dclose_$FOLDER"
    --output="$CSDV_LOG_DIR/%x-%j.out")
[[ -n "$FETCH" ]] && CMD+=(--dependency="afterany:$FETCH")
CMD+=(scripts/slurm/run_dating_close.sbatch "$LAYER" "$STORE" "$RUNS" "$RUN_ID")
if ((DRY)); then say "${CMD[@]}"; exit 0; fi
CLOSE="$("${CMD[@]}")"; CLOSE="${CLOSE%%;*}"
echo "closing job: $CLOSE"
echo
echo "Watch:  scripts/chpc/dating.sh status $FOLDER"
echo "Result: tail -n 6 $CSDV_LOG_DIR/csdv_dclose_$FOLDER-$CLOSE.out"
