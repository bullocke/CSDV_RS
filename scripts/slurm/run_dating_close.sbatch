#!/bin/bash
#SBATCH --job-name=csdv_dclose
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out
#
# Date the patches of every fetched unit of a block and join them to one
# table, dates.parquet beside the patch layer. Reads no internet. Submitted by
# `scripts/chpc/dating.sh run`. This script names no allocation: pass
# $CSDV_SBATCH_CPU at submission.
#
# Usage:
#   sbatch $CSDV_SBATCH_CPU --output="$CSDV_LOG_DIR/%x-%j.out" \
#       scripts/slurm/run_dating_close.sbatch patches.gpkg STORE RUNS RUN_ID
#
# One core, under a minute a quad. A unit that is dated is skipped.

set -euo pipefail

USAGE="usage: sbatch $0 patches.gpkg STORE RUNS RUN_ID"
LAYER="${1:?$USAGE}"
STORE="${2:?$USAGE}"
RUNS="${3:?$USAGE}"
RUN_ID="${4:?$USAGE}"

source "${CSDV_REPO:?source scripts/chpc/env.sh before sbatch}/scripts/chpc/env.sh"
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} started=$(date -Is) run=$RUN_ID"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
SCRATCH="/scratch/local/$USER/${SLURM_JOB_ID:-$$}"
mkdir -p "$SCRATCH" 2>/dev/null || SCRATCH="$(mktemp -d)"
export NUMBA_CACHE_DIR="$SCRATCH/numba"

activate_csdv
csdv dating compute --patches "$LAYER" --store "$STORE" --runs "$RUNS" --run-id "$RUN_ID"
csdv dating collect --patches "$LAYER" --store "$STORE" --runs "$RUNS" --run-id "$RUN_ID"

echo "done $(date -Is)"
