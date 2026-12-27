#!/bin/bash
#SBATCH --job-name=csdv_lrepair
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
#
# Redraw the loss outlines of label runs (`csdv label repair`), draw before and
# after pictures, and merge the repaired runs into one chip folder. CPU only.
# Submitted by scripts/chpc/label_repair.sh, after the heights.
#
# Usage:
#   sbatch $CSDV_SBATCH_CPU scripts/slurm/run_label_repair.sbatch HOME_DIR TAG MERGED \
#       NAME=RUN... -- RUN[:HOLD]...
#
# The runs after -- are repaired to RUN_TAG. MERGED is then made of NAME=RUN
# in the order given, as `csdv pair merge-chips` takes them.
#
# It works on the export folder and not on node scratch: unchanged files of a
# repaired run are links to the source, which only exist on the same file system.
# A job that stopped goes on where it was when it is given again.
set -euo pipefail

HOME_DIR="${1:?usage: see the header}" TAG="${2:?usage: see the header}"
MERGED="${3:?usage: see the header}"
shift 3
PARTS=()
while [[ "${1:?-- is missing}" != "--" ]]; do PARTS+=("$1"); shift; done
shift
source "${CSDV_REPO:?source scripts/chpc/env.sh before sbatch}/scripts/chpc/env.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GDAL_CACHEMAX=128
activate_csdv
LABELS="$CSDV_EXPORT_DIR/label"
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} started=$(date -Is)"
for entry in "$@"; do
    run="${entry%%:*}" name="${entry##*:}"
    echo "== $run"
    # The wide classifier is trained first, on every core. A finished run made
    # from the same inputs is left as it is, one made from others is an error.
    OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" csdv label repair \
        --label-dir "$LABELS/$run" --out "$LABELS/${run}_$TAG" \
        --heights "$HOME_DIR/heights/$run" --hold "$HOME_DIR/hold/$name.txt" \
        --samples "$HOME_DIR/repair_samples.npz" --workers "${SLURM_CPUS_PER_TASK:-16}"
    csdv label repair-look --label-dir "$LABELS/$run" \
        --repaired "$LABELS/${run}_$TAG" --out "$HOME_DIR/look_$TAG/$run"
    cp "$LABELS/${run}_$TAG"/repair.{csv,json} "$HOME_DIR/look_$TAG/$run/"
done
if [[ -f "$LABELS/$MERGED/chips/chips.parquet" ]]; then
    for part in "${PARTS[@]}"; do
        if [[ "$LABELS/${part#*=}/chips/chips.parquet" -nt "$LABELS/$MERGED/chips/chips.parquet" ]]; then
            echo "ERROR: $MERGED is older than ${part#*=}. Merge into another folder." >&2
            exit 1
        fi
    done
    echo "$MERGED is merged already"
else
    ARGS=()
    for part in "${PARTS[@]}"; do ARGS+=(--run "${part%%=*}=$LABELS/${part#*=}"); done
    csdv pair merge-chips --out "$LABELS/$MERGED" "${ARGS[@]}"
fi
echo "done $(date -Is)"
