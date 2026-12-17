#!/bin/bash
#SBATCH --job-name=csdv_dfetch
#SBATCH --partition=notchpeak-dtn
#SBATCH --qos=notchpeak-dtn
#SBATCH --account=dtn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%A_%a.out
#
# Sentinel-2 and Landsat scenes of one unit, read from the Planetary Computer
# on a data transfer node (compute nodes have no internet) and reduced at once
# to one number per patch, date and index. Array task i reads line i + 1 of
# the row file. Submitted by `scripts/chpc/dating.sh run`.
#
# Usage:
#   sbatch --array=1-N%K --output="$CSDV_LOG_DIR/%x-%A_%a.out" \
#       scripts/slurm/run_dating_fetch.sbatch ROWS.txt patches.gpkg STORE FOREST
#
# FOREST is the path of a unit's forest.tif with {unit} in it. A year on disk
# is not read again, so a task that is given again goes on where it stopped.

set -euo pipefail

USAGE="usage: sbatch --array=1-N $0 ROWS.txt patches.gpkg STORE FOREST"
ROWS="${1:?$USAGE}"
LAYER="${2:?$USAGE}"
STORE="${3:?$USAGE}"
FOREST="${4:?$USAGE}"

source "${CSDV_REPO:?source scripts/chpc/env.sh before sbatch}/scripts/chpc/env.sh"

UNIT=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$ROWS" | tr -d '\r')
: "${UNIT:?no row $SLURM_ARRAY_TASK_ID in $ROWS}"

echo "host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} started=$(date -Is)"
echo "unit=$UNIT store=$STORE"

export GDAL_CACHEMAX=256 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
activate_csdv
csdv dating fetch --patches "$LAYER" --store "$STORE" --forest "$FOREST" --unit "$UNIT"

echo "done $(date -Is)"
