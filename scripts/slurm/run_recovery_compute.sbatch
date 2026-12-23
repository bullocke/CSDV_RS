#!/bin/bash
#SBATCH --job-name=csdv_rcomp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%A_%a.out
#
# Recovery records of one unit of a block: crowns and biomass, the metrics
# per patch and image year, and the unit's parts of the tables. Array task i
# reads line i + 1 of the row file. Submitted by `scripts/chpc/recovery.sh
# run`. This script names no allocation: pass $CSDV_SBATCH_CPU at submission.
#
# Usage:
#   sbatch $CSDV_SBATCH_CPU --array=1-N --output="$CSDV_LOG_DIR/%x-%A_%a.out" \
#       scripts/slurm/run_recovery_compute.sbatch ROWS.txt patches.gpkg BLOCK \
#       STORE RUNS BIOMES RUN_ID
#
# The task reads the unit's height models from STORE (no internet) and
# writes RUNS/RUN_ID/parts/<unit>.parquet, patches/<unit>.parquet and, last,
# status/<unit>.json. A unit with a status record is skipped. The task stops
# when the code or the settings give another run ID than RUN_ID.
#
# One core: a quad and year took about three minutes on a laptop core
# (161 s crowns, 26 s metrics), so ten years fit in an hour.

set -euo pipefail

USAGE="usage: sbatch --array=1-N $0 ROWS.txt patches.gpkg BLOCK STORE RUNS BIOMES RUN_ID"
ROWS="${1:?$USAGE}"
LAYER="${2:?$USAGE}"
BLOCK="${3:?$USAGE}"
STORE="${4:?$USAGE}"
RUNS="${5:?$USAGE}"
BIOMES="${6:?$USAGE}"
RUN_ID="${7:?$USAGE}"

source "${CSDV_REPO:?source scripts/chpc/env.sh before sbatch}/scripts/chpc/env.sh"

UNIT=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$ROWS" | tr -d '\r')
: "${UNIT:?no row $SLURM_ARRAY_TASK_ID in $ROWS}"

echo "host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} started=$(date -Is)"
echo "unit=$UNIT run=$RUN_ID"

# One core means one thread, and a compiled cache of its own.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
SCRATCH="/scratch/local/$USER/${SLURM_JOB_ID:-$$}"
mkdir -p "$SCRATCH" 2>/dev/null || SCRATCH="$(mktemp -d)"
export NUMBA_CACHE_DIR="$SCRATCH/numba"
export GDAL_CACHEMAX=512 MPLBACKEND=Agg

# GEDI shots by quad (CSDV_GEDI_SHOTS, set by recovery.sh when the folder
# exists): with them the run writes the table patch_shots.
GEDI=()
[[ -n "${CSDV_GEDI_SHOTS:-}" ]] && GEDI=(--gedi "$CSDV_GEDI_SHOTS")

activate_csdv
csdv recovery compute --patches "$LAYER" --block "$BLOCK" --store "$STORE" \
    --runs "$RUNS" --biomes "$BIOMES" --unit "$UNIT" --run-id "$RUN_ID" \
    "${GEDI[@]}"

echo "done $(date -Is)"
