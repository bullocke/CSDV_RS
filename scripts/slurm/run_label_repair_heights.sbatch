#!/bin/bash
#SBATCH --job-name=csdv_lrheights
#SBATCH --partition=notchpeak-dtn
#SBATCH --qos=notchpeak-dtn
#SBATCH --account=dtn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
#
# Canopy heights for the windows that `csdv label repair` redraws, read from the
# public NAIP-CHM archive on a data transfer node (compute nodes have no
# internet). Submitted by scripts/chpc/label_repair.sh.
#
# Usage:
#   sbatch scripts/slurm/run_label_repair_heights.sbatch HOME_DIR RUN[:NAME]...
#
# RUN is a folder under $CSDV_EXPORT_DIR/label, NAME its hold list
# (HOME_DIR/hold/NAME.txt, default RUN). The heights go to
# HOME_DIR/heights/RUN. A window on disk is not read again.
set -euo pipefail

HOME_DIR="${1:?usage: sbatch $0 HOME_DIR RUN[:NAME]...}"
shift
source "${CSDV_REPO:?source scripts/chpc/env.sh before sbatch}/scripts/chpc/env.sh"
export GDAL_CACHEMAX=256 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
activate_csdv
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} started=$(date -Is)"
for entry in "$@"; do
    run="${entry%%:*}" name="${entry##*:}"
    echo "== $run"
    csdv label repair-heights --label-dir "$CSDV_EXPORT_DIR/label/$run" \
        --heights "$HOME_DIR/heights/$run" --hold "$HOME_DIR/hold/$name.txt" --threads 8
done
du -sh "$HOME_DIR/heights"
echo "done $(date -Is)"
