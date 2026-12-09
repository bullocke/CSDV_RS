#!/bin/bash
#SBATCH --job-name=csdv_label_render_remote
#SBATCH --partition=notchpeak-dtn
#SBATCH --qos=notchpeak-dtn
#SBATCH --account=dtn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=%x-%A_%a.out
#
# Render the windows of a label run whose units have no NAIP mosaics on CHPC
# (`csdv label render --naip-source remote`). Such units were made on another
# machine from the public height models (`csdv grid local-unit`) and pushed
# with scripts/chpc/push_local_label_run.sh. Their imagery is read from the
# source each unit records per year (Planetary Computer or the USDA service),
# which needs the internet, so the job runs on a data transfer node like the
# downloads and the verdict calls. Units with mosaics on CHPC are rendered by
# scripts/slurm/run_label_render.sbatch on a compute node.
#
# The first argument is the label run folder. Every further argument is
# passed to `csdv label render` unchanged. As an array, task K renders the
# unit on line K + 1 of the folder's units.csv.
#
# Usage (after `source scripts/chpc/env.sh`):
#   LABEL="$CSDV_EXPORT_DIR/label/wind_fill"
#   N=$(($(wc -l <"$LABEL/units.csv") - 1))
#   CSDV_LABEL_UNITS=exports sbatch --array=1-$N%4 \
#       --output="$CSDV_LOG_DIR/%x-%A_%a.out" \
#       scripts/slurm/run_label_render_remote.sbatch "$LABEL" --stage 3
#   # The polygon images, after the verdicts
#   CSDV_LABEL_UNITS=exports sbatch --array=1-$N%4 \
#       --output="$CSDV_LOG_DIR/%x-%A_%a.out" \
#       scripts/slurm/run_label_render_remote.sbatch "$LABEL" --kind polygon --stage 3
#
# scripts/chpc/submit_label_chain.sh --remote-naip submits the whole chain.
#
# Where the units are. CSDV_LABEL_UNITS=exports reads each unit's run from
# the export tree ($CSDV_EXPORT_DIR/runs/<tag>/<unit> with its cell layers in
# run_layers/<unit>/<tag>), which is where push_local_label_run.sh puts them.
# Without it the runs are read from $CSDV_RESULTS_ROOT/disturbance.
#
# Outputs, written straight into the label run folder with no node scratch:
# stacks/<window>/ (one GeoTIFF per year, meta.json, cell_ndvi.tif),
# requests/<window>/ and render_done/<unit>_<kind>[_stage<S>].json. A stack
# with a complete meta.json is not read again, so a task that was stopped
# goes on where it was when the same command is given again. Tasks of
# different units write different windows, so they can run side by side.
#
# A window that lacks a year is skipped and named in the last line of
# `csdv label render`. The job tries such windows three times and still
# succeeds when some stay left out: look for "Skipped" in the log. The
# verdict job counts the windows without requests and refuses above a tenth.
#
# Resources: about ten seconds and four requests to the image service per
# window. A unit of 60 windows takes about ten minutes.

set -euo pipefail

LABEL_DIR="${1:?usage: sbatch [--array=1-N] $0 LABEL_DIR [csdv label render options...]}"
shift

source "${CSDV_REPO:?source scripts/chpc/env.sh before sbatch}/scripts/chpc/env.sh"

RUN_TAG="${CSDV_LABEL_RUN_TAG:-default}"
KIND="verdict"
STAGE=""
ARGS=("$@")
for ((i = 0; i < ${#ARGS[@]}; i++)); do
    case "${ARGS[$i]}" in
        --kind) KIND="${ARGS[$((i + 1))]:?--kind needs a value}" ;;
        --kind=*) KIND="${ARGS[$i]#--kind=}" ;;
        --stage) STAGE="${ARGS[$((i + 1))]:?--stage needs a value}" ;;
        --stage=*) STAGE="${ARGS[$i]#--stage=}" ;;
    esac
done
MARK="${KIND}${STAGE:+_stage${STAGE//,/-}}"

if [[ ! -f "$LABEL_DIR/windows.csv" ]]; then
    echo "ERROR: $LABEL_DIR has no windows.csv. Push the label run first." >&2
    exit 1
fi

UNIT_ARGS=()
UNIT="all"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    UNIT=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LABEL_DIR/units.csv" | tr -d '\r')
    : "${UNIT:?no unit on line $((SLURM_ARRAY_TASK_ID + 1)) of $LABEL_DIR/units.csv}"
    UNIT_ARGS=(--unit "$UNIT")
fi

echo "host=$(hostname) job=${SLURM_JOB_ID:-none} unit=$UNIT kind=$KIND stage=${STAGE:-all} started=$(date -Is)"
echo "label_dir=$LABEL_DIR run_tag=$RUN_TAG units=${CSDV_LABEL_UNITS:-results} args: ${ARGS[*]-}"

DONE="$LABEL_DIR/render_done/${UNIT}_${MARK}.json"
if [[ -e "$DONE" ]]; then
    echo "Already rendered ($DONE), skipping."
    exit 0
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export GDAL_CACHEMAX="${GDAL_CACHEMAX:-512}"
export MPLBACKEND=Agg

activate_csdv

if [[ "${CSDV_LABEL_UNITS:-results}" == "exports" ]]; then
    WHERE=(--label-dir "$LABEL_DIR" --export-dir "$CSDV_EXPORT_DIR" --run-tag "$RUN_TAG")
else
    WHERE=(--label-dir "$LABEL_DIR"
        --runs-dir "$CSDV_RESULTS_ROOT/disturbance" --run-subdir "$RUN_TAG" --run-tag "$RUN_TAG")
fi
[[ -f "$LABEL_DIR/config.yaml" ]] && WHERE+=(--config "$LABEL_DIR/config.yaml")

# A year that the image service did not deliver leaves its window out
# ("Skipped" in the last line). The render is tried up to three times, and
# each try reads only what is missing. The marker of a finished unit is
# written only when no window was left out, so that the same command given
# again tries the unit once more.
OUT="$(mktemp)"
trap 'rm -f "$OUT"' EXIT
LEFT=1
for try in 1 2 3; do
    csdv label render "${WHERE[@]}" --naip-source remote \
        ${UNIT_ARGS[@]+"${UNIT_ARGS[@]}"} ${ARGS[@]+"${ARGS[@]}"} 2>&1 | tee "$OUT"
    if ! grep -q '^Skipped' "$OUT"; then
        LEFT=0
        break
    fi
    echo "Windows were left out, try $try of 3."
    sleep 60
done

if ((LEFT)); then
    echo "WARNING: windows of $UNIT are still left out. No marker is written." >&2
    echo "done $(date -Is)"
    exit 0
fi
mkdir -p "$LABEL_DIR/render_done"
printf '{"unit": "%s", "kind": "%s", "stage": "%s", "job": "%s", "finished": "%s"}\n' \
    "$UNIT" "$KIND" "${STAGE:-all}" "${SLURM_JOB_ID:-none}" "$(date -Is)" >"$DONE"
echo "done $(date -Is)"
