#!/usr/bin/env bash
# Redraw the loss outlines of the label runs behind the current map model, as new
# label runs beside the old ones. Run on CHPC, after `source scripts/chpc/env.sh`
# and `activate_csdv`.
#
# Before it, on the laptop (about 55 MB, the samples of the wide classifier and
# the lists of windows to leave as they are):
#   rsync -avh --mkpath results/label_shapes/{repair_samples.npz,hold} \
#       "$CSDV_CHPC_HOST:$CSDV_CHPC_EXPORTS/label_repair/"
#
# Usage:
#   scripts/chpc/label_repair.sh run [--reserved] [--dry-run]
#   scripts/chpc/label_repair.sh status [--reserved]
#
# run     Two jobs:
#           1. canopy heights of every window with loss, on the data transfer
#              partition (scripts/slurm/run_label_repair_heights.sbatch),
#           2. the repair of scale_test, round2_wind and wind_pilot, pictures of
#              45 intervals of each, and the merge with stable_forest into
#              merged_wind_repair2 (scripts/slurm/run_label_repair.sbatch).
#         No vision model is called and nothing is trained. The source runs are
#         only read. Steps that are done are skipped, so the command can be given
#         again after a stop. After a change of the code, the samples or the
#         hold lists it stops with an error: give the new runs another ending
#         with CSDV_REPAIR_TAG (default repair2).
# status  The jobs, and what is done.
#
# --reserved  The reserved test places, once the rest is done. The source is then
#         the repaired runs, and hold/<run>_repair2.txt names every other window, so
#         no training label can change. Writes {run}_repair2_reserved and
#         merged_wind_repair2_reserved. The runs it starts from keep the old
#         outlines of the reserved places.
#
# Outputs: $CSDV_EXPORT_DIR/label/{scale_test,round2_wind,wind_pilot}_repair2,
# label/merged_wind_repair2, and label_repair/{heights,look_repair2}.
#
# Afterwards, on the laptop, the pictures and tables (about 30 MB):
#   rsync -avh "$CSDV_CHPC_HOST:$CSDV_CHPC_EXPORTS/label_repair/look_repair2" \
#       results/label_shapes/repaired/

set -euo pipefail

USAGE="usage: $0 run [--reserved] [--dry-run] | status [--reserved]"
STEP="${1:-}"
case "$STEP" in
    run | status) shift ;;
    -h | --help) sed -n '2,/^$/p' "$0" | sed '$d'; exit 0 ;;
    *) echo "$USAGE" >&2; exit 2 ;;
esac
DRY=0 RESERVED=0
for word in "$@"; do
    case "$word" in
        --dry-run) DRY=1 ;;
        --reserved) RESERVED=1 ;;
        *) echo "$USAGE" >&2; exit 2 ;;
    esac
done
: "${CSDV_REPO:?source scripts/chpc/env.sh first}"
: "${CSDV_SBATCH_CPU:?CSDV_SBATCH_CPU is not set in scripts/chpc/env.sh}"
cd "$CSDV_REPO"
mkdir -p "$CSDV_LOG_DIR"
LABELS="$CSDV_EXPORT_DIR/label"
HOME_DIR="$CSDV_EXPORT_DIR/label_repair"
# Ending of the new runs. Another one keeps the runs of an earlier repair.
TAG="${CSDV_REPAIR_TAG:-repair2}"
MERGED="merged_wind_$TAG"
# Run folder, and its hold list where that has another name.
RUNS=(scale_test round2_wind:round2 wind_pilot)
# The order and the run names of merged_wind, so that a chip in two runs keeps
# the labels it has there.
PARTS=(scale_test="scale_test_$TAG" round2="round2_wind_$TAG"
    stable_forest=stable_forest wind_pilot="wind_pilot_$TAG")
if ((RESERVED)); then
    # Every run has a hold list of its own name.
    RUNS=("scale_test_$TAG" "round2_wind_$TAG" "wind_pilot_$TAG")
    PARTS=(scale_test="scale_test_${TAG}_reserved" round2="round2_wind_${TAG}_reserved"
        stable_forest=stable_forest wind_pilot="wind_pilot_${TAG}_reserved")
    MERGED="${MERGED}_reserved"
    TAG=reserved
fi

if [[ "$STEP" == status ]]; then
    squeue -h -u "$USER" -o "%.12i %.20j %.9T %.10M %R" | grep csdv_lr ||
        echo "no repair job in the queue"
    for entry in "${RUNS[@]}"; do
        run="${entry%%:*}"
        printf '%-20s heights %5s  windows repaired %5s  %s\n' "$run" \
            "$(find "$HOME_DIR/heights/$run" -name '*.npz' 2>/dev/null | wc -l)" \
            "$(find "$LABELS/${run}_$TAG/repair_windows" -name '*.json' 2>/dev/null | wc -l)" \
            "$([[ -f "$LABELS/${run}_$TAG/chips/chips.parquet" ]] && echo complete)"
    done
    [[ -f "$LABELS/$MERGED/chips/chips.parquet" ]] && echo "$MERGED: complete"
    exit 0
fi

[[ -f "$HOME_DIR/repair_samples.npz" ]] || {
    echo "ERROR: no repair_samples.npz in $HOME_DIR. Send it from the laptop, see --help." >&2
    exit 1
}
for entry in "${RUNS[@]}" stable_forest; do
    run="${entry%%:*}" name="${entry##*:}"
    [[ -f "$LABELS/$run/chips/chips.parquet" ]] || {
        echo "ERROR: no chips/chips.parquet in $LABELS/$run" >&2
        exit 1
    }
    [[ "$run" == stable_forest || -f "$HOME_DIR/hold/$name.txt" ]] || {
        echo "ERROR: no hold/$name.txt in $HOME_DIR" >&2
        exit 1
    }
    n=$(find "$LABELS/$run/chips" -name '*_naip.tif' | wc -l)
    m=$(find "$LABELS/$run/chips" -name '*_change.tif' | wc -l)
    echo "$run: $m chips, $n with photos"
    ((n >= m)) || { echo "ERROR: $run lacks photos for some chips" >&2; exit 1; }
done
if ! IMPORT_ERR="$(python -c 'import sklearn, skimage, threadpoolctl, csdv_core.label.repair_run' 2>&1)"; then
    echo "ERROR: $(tail -n 1 <<<"$IMPORT_ERR"). Run activate_csdv first." >&2
    exit 1
fi

read -r -a CPU <<<"$CSDV_SBATCH_CPU"
FETCH=(sbatch --parsable --output="$CSDV_LOG_DIR/%x-%j.out"
    scripts/slurm/run_label_repair_heights.sbatch "$HOME_DIR" "${RUNS[@]}")
REPAIR=(scripts/slurm/run_label_repair.sbatch "$HOME_DIR" "$TAG" "$MERGED" "${PARTS[@]}" -- "${RUNS[@]}")
if ((DRY)); then
    printf 'would submit:'; printf ' %q' "${FETCH[@]}"; echo
    printf 'then:'; printf ' %q' sbatch "${CPU[@]}" "${REPAIR[@]}"; echo
    exit 0
fi
JOB="$("${FETCH[@]}")"; JOB="${JOB%%;*}"
echo "heights: job $JOB"
NEXT="$(sbatch --parsable "${CPU[@]}" --dependency="afterok:$JOB" --kill-on-invalid-dep=yes \
    --output="$CSDV_LOG_DIR/%x-%j.out" "${REPAIR[@]}")"
echo "repair:  job ${NEXT%%;*}, when the heights are there"
echo "Watch:   scripts/chpc/label_repair.sh status"
