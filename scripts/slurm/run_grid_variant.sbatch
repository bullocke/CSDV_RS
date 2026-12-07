#!/bin/bash
#SBATCH --job-name=csdv_variant
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%A_%a.out
#
# Map one finished unit with other pair models, beside its default map, on
# CPU. Array task i reads line i + 1 of the row file. Submitted by
# `scripts/chpc/region.sh variant`. This script names no allocation: pass
# $CSDV_SBATCH_CPU at submission.
#
# Usage:
#   sbatch $CSDV_SBATCH_CPU --array=1-N --output="$CSDV_LOG_DIR/%x-%A_%a.out" \
#       scripts/slurm/run_grid_variant.sbatch ROWS.csv RUN_TAG best.pt [best.pt ...]
#
# For each checkpoint in turn, skipped when its map exists:
#   1. `csdv pair predict --device cpu` into <run>/models/<name>/, where
#      <name> is the training run of the checkpoint (the folder above
#      best.pt). The folder names its model in checkpoint.txt. The mosaics
#      are read where they are.
#   2. `csdv grid export --variant <name>`, which copies that map to
#      <exports>/run_layers/<unit>/<tag>/models/<name>/.
#
# The unit's detection, its default map (<run>/model/) and the rest of its
# export are not touched, so this can run beside any other step of the unit,
# and the maps of several checkpoints never replace one another. A task
# takes its checkpoints one after the other, because a user may have at
# most 1,000 jobs submitted.
#
# Resources: as the finish task. The log gives the seconds per checkpoint.

set -euo pipefail

USAGE="usage: sbatch --array=1-N $0 ROWS.csv RUN_TAG best.pt [best.pt ...]"
ROWS="${1:?$USAGE}"
RUN_TAG="${2:?$USAGE}"
shift 2
(($#)) || { echo "$USAGE" >&2; exit 2; }
CHECKPOINTS=("$@")

source "${CSDV_REPO:?source scripts/chpc/env.sh before sbatch}/scripts/chpc/env.sh"

UNIT=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$ROWS" | tr -d '\r')
: "${UNIT:?no row $SLURM_ARRAY_TASK_ID in $ROWS}"
RUN_DIR="$CSDV_RESULTS_ROOT/disturbance/$UNIT/$RUN_TAG"

echo "host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} started=$(date -Is)"
echo "unit=$UNIT run_tag=$RUN_TAG checkpoints=${CHECKPOINTS[*]}"

[[ -f "$RUN_DIR/summary.json" ]] || {
    echo "ERROR: no finished detection run at $RUN_DIR" >&2
    exit 1
}

export MPLBACKEND=Agg
THREADS="${SLURM_CPUS_PER_TASK:-8}"

activate_csdv

for CHECKPOINT in "${CHECKPOINTS[@]}"; do
    [[ -f "$CHECKPOINT" ]] || { echo "ERROR: no checkpoint at $CHECKPOINT" >&2; exit 1; }
    # The run that trained the model: the folder above best.pt.
    NAME="$(basename "$(dirname "$CHECKPOINT")")"
    OUT="$RUN_DIR/models/$NAME"
    if [[ -f "$OUT/checkpoint.txt" ]]; then
        echo "variant $NAME: exists"
    else
        TMP="$RUN_DIR/models/.tmp.$NAME.${SLURM_JOB_ID:-$$}"
        mkdir -p "$RUN_DIR/models"
        STARTED=$SECONDS
        OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" GDAL_CACHEMAX=512 \
            csdv pair predict --checkpoint "$CHECKPOINT" --unit "$UNIT" \
            --runs-dir "$CSDV_RESULTS_ROOT/disturbance" --run-subdir "$RUN_TAG" \
            --data-root "$CSDV_DATA_ROOT" --out-dir "$TMP" --device cpu --workers 2
        echo "$NAME" >"$TMP/checkpoint.txt"
        if [[ -f "$OUT/checkpoint.txt" ]]; then
            # Another task finished this map in the meantime: keep its map.
            rm -rf "$TMP"
        else
            rm -rf "$OUT"
            mv "$TMP" "$OUT"
        fi
        echo "variant $NAME: $((SECONDS - STARTED)) s on $THREADS threads"
    fi
    csdv grid export --unit "$UNIT" --run-tag "$RUN_TAG" --variant "$NAME"
done

echo "done $(date -Is)"
