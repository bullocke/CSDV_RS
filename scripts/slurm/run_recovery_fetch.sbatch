#!/bin/bash
#SBATCH --job-name=csdv_rfetch
#SBATCH --partition=notchpeak-dtn
#SBATCH --qos=notchpeak-dtn
#SBATCH --account=dtn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%A_%a.out
#
# Height models of one unit of a block, read from the public NAIP-CHM
# archive on a data transfer node (compute nodes have no internet). Array
# task i reads line i + 1 of the row file. Submitted by
# `scripts/chpc/recovery.sh run`.
#
# Usage:
#   sbatch --array=1-N%K --output="$CSDV_LOG_DIR/%x-%A_%a.out" \
#       scripts/slurm/run_recovery_fetch.sbatch ROWS.txt patches.gpkg STORE [REUSE]
#
# The task reads only the cells of 307 m that hold a patch or its 60 m
# ring, for every archive year, into STORE/<unit>/chm_<year>.tif. A year on
# disk is not read again, and STORE/<unit>/fetch.json is written when all
# years are there, so a task that is given again reads what is missing.
# REUSE, optional, is the height store of another patch layer on the same
# quads: ground that both need is copied from it.
# Reads go one after the other over one connection. K, the tasks at once, is
# the number of connections the archive sees: keep it small.
#
# CSDV_RECOVERY_CONTACT (scripts/chpc/env.sh, optional): an address for the
# archive's operators, sent with every read.

set -euo pipefail

USAGE="usage: sbatch --array=1-N $0 ROWS.txt patches.gpkg STORE [REUSE]"
ROWS="${1:?$USAGE}"
LAYER="${2:?$USAGE}"
STORE="${3:?$USAGE}"
REUSE="${4:-}"

source "${CSDV_REPO:?source scripts/chpc/env.sh before sbatch}/scripts/chpc/env.sh"

UNIT=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$ROWS" | tr -d '\r')
: "${UNIT:?no row $SLURM_ARRAY_TASK_ID in $ROWS}"

echo "host=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} started=$(date -Is)"
echo "unit=$UNIT store=$STORE reuse=${REUSE:-none}"

export GDAL_CACHEMAX=512
activate_csdv
csdv recovery fetch --patches "$LAYER" --store "$STORE" --unit "$UNIT" \
    ${REUSE:+--reuse "$REUSE"}

echo "done $(date -Is)"
