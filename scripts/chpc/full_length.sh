#!/usr/bin/env bash
# The seed test at one training length, in one command. Run on CHPC, after
# `source scripts/chpc/env.sh` and `activate_csdv`.
#
#   scripts/chpc/full_length.sh            submit everything
#   scripts/chpc/full_length.sh status     what has ended
#   scripts/chpc/full_length.sh --dry-run  print the jobs and submit nothing
#
# The seed test (scripts/chpc/seeds.sh) compared models that the early stop
# had ended at epochs 12 to 40. This test takes the same trainings to epoch
# 40 and keeps that epoch (config/pair/full_length.csv), then maps twelve
# quads of Indiana with each (config/grid/indiana_check.csv). It asks how
# much of the spread between seeds a fixed training length removes.
#
# It is small on purpose. No training starts again: the run RUN_e40 goes on
# from last.pt of RUN, which this script copies into the new run folder, so
# 67 epochs are trained in all and not 200. The run folders of the models
# that exist are not touched. Twelve quads are mapped and not 80.
#
# One call submits five training jobs (GPU, side by side, the longest trains
# 20 epochs), three short jobs that score working model 1 on the test chips
# of the wind pilot, one array of twelve tasks that maps the quads with the
# five models when all are trained, and one job of minutes per model for its
# patch layer. A training job that fails cancels the array. Nothing is
# submitted twice: a run that is trained or queued and a quad that is mapped
# are skipped, so the same command is given again after a failure.
#
#   --time LIMIT  Limit of a training job (default 08:00:00, which also fits
#                 a run that has to train from the first epoch. A job that
#                 hits it left last.pt, and the same command goes on from
#                 there).
#   --table FILE  Another run table. config/pair/label_repair.csv trains on the
#                 repaired outlines (scripts/chpc/label_repair.sh). Give the same
#                 table to status and to the pull script.
#
# Afterwards, on the laptop: scripts/chpc/full_length_pull.sh

set -euo pipefail

STEP=submit DRY=() TIME=08:00:00 TABLE=config/pair/full_length.csv
while (($#)); do
    case "$1" in
        status) STEP=status; shift ;;
        --dry-run) DRY=(--dry-run); shift ;;
        --time) TIME="${2:?--time needs HH:MM:SS}"; shift 2 ;;
        --table) TABLE="${2:?--table needs a file}"; shift 2 ;;
        -h | --help) sed -n '2,/^$/p' "$0" | sed '$d'; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "${CSDV_REPO:-}" ]]; then
    echo "ERROR: this script runs on CHPC, in a shell where scripts/chpc/env.sh was" \
        "sourced. On the laptop the command is scripts/chpc/full_length_pull.sh." >&2
    exit 1
fi
cd "$CSDV_REPO"
[[ -f "$TABLE" ]] || { echo "ERROR: no run table $TABLE" >&2; exit 1; }
BLOCK=indiana_check
SUFFIX=_e40
MODELS="$CSDV_RESULTS_ROOT/pairmodel"

RUNS=()
while IFS=, read -r run kind _rest; do
    [[ "$kind" == "score" ]] && RUNS+=("$run")
done < <(grep -v '^#' "$TABLE")

# job_of RUN: the queued or running training job of a run, or nothing.
job_of() {
    squeue -h -u "$USER" -n "pair_$1" -o "%i" 2>/dev/null | head -n 1 || true
}

# epochs_of FOLDER...: the epochs trained, from the metrics of the first
# folder that has them. A run that was copied and has not finished an epoch
# of its own stands at the epoch of the run it continues.
epochs_of() {
    local folder
    for folder in "$@"; do
        if [[ -f "$folder/metrics.csv" ]]; then
            echo $(($(wc -l <"$folder/metrics.csv") - 1))
            return
        fi
    done
    echo 0
}

if [[ "$STEP" == status ]]; then
    mapfile -t UNITS < <(grep -v '^#' "config/grid/$BLOCK.csv" | tail -n +2 |
        cut -d, -f5 | grep .)
    ALL=1
    for run in "${RUNS[@]}"; do
        AT="$(epochs_of "$MODELS/$run" "$MODELS/${run%"$SUFFIX"}")"
        trained="no (at epoch $AT)" scored=no layer=no mapped=0
        [[ -f "$MODELS/$run/last.pt" ]] || trained="not started"
        [[ -f "$MODELS/$run/kept.json" ]] && trained=yes
        JOB="$(job_of "$run")"
        [[ -n "$JOB" ]] && trained="job $JOB (at epoch $AT)"
        [[ -f "$CSDV_EXPORT_DIR/pairmodel/$run/score/score.json" ]] && scored=yes
        for unit in "${UNITS[@]}"; do
            [[ -f "$CSDV_RESULTS_ROOT/disturbance/$unit/default/models/$run/checkpoint.txt" ]] &&
                mapped=$((mapped + 1))
        done
        [[ -f "$CSDV_EXPORT_DIR/blocks/${BLOCK}__$run/patches.gpkg" ]] && layer=yes
        echo "$run: trained $trained, scored $scored, mapped $mapped of ${#UNITS[@]} quads, patch layer $layer"
        [[ "$scored" == yes && "$layer" == yes && "$mapped" == "${#UNITS[@]}" ]] || ALL=0
    done
    while IFS=, read -r run kind _rest; do
        [[ "$kind" == "rescore" ]] || continue
        scored=no
        [[ -f "$CSDV_EXPORT_DIR/pairmodel/$run/score/score.json" ]] && scored=yes
        echo "$run: scored $scored"
        [[ "$scored" == yes ]] || ALL=0
    done < <(grep -v '^#' "$TABLE")
    LEFT="$(squeue -h -u "$USER" -o "%j" 2>/dev/null |
        grep -c "^pair_.*$SUFFIX\|^csdv_variant_$BLOCK\|^csdv_patches_$BLOCK" || true)"
    echo "Jobs of the test in the queue: $LEFT"
    if ((ALL)); then
        echo "All done. On the laptop: scripts/chpc/full_length_pull.sh --table $TABLE"
    elif [[ "$LEFT" == 0 ]]; then
        echo "Not all done and nothing in the queue: give scripts/chpc/full_length.sh" \
            "--table $TABLE again, it submits only what is missing."
    fi
    exit 0
fi

# Each run goes on from the last state of the training it continues. The
# copy is made once, and never over a state the new run has written itself.
echo "== Where each training starts"
for run in "${RUNS[@]}"; do
    SOURCE="$MODELS/${run%"$SUFFIX"}"
    if [[ -f "$MODELS/$run/kept.json" ]]; then
        echo "$run: trained to the last epoch already"
    elif [[ -f "$MODELS/$run/last.pt" ]]; then
        echo "$run: goes on after epoch $(epochs_of "$MODELS/$run" "$SOURCE"), from its own run folder"
    elif [[ -n "$(job_of "$run")" ]]; then
        echo "$run: its job is in the queue"
    elif [[ -f "$SOURCE/last.pt" ]]; then
        echo "$run: goes on after epoch $(epochs_of "$SOURCE") of $(basename "$SOURCE")"
        if ((${#DRY[@]} == 0)); then
            mkdir -p "$MODELS/$run"
            cp "$SOURCE/last.pt" "$MODELS/$run/last.pt.copy"
            mv "$MODELS/$run/last.pt.copy" "$MODELS/$run/last.pt"
        fi
    else
        echo "$run: no last.pt in $SOURCE, so it trains from the first epoch"
    fi
done

echo
echo "== Training: ${RUNS[*]}"
# The training job keeps the last epoch as best.pt (run_pair_first_look.sbatch).
export CSDV_PAIR_KEEP=last
((${#DRY[@]})) && echo "Every training job would run with CSDV_PAIR_KEEP=last."
scripts/chpc/submit_pair_defoliation.sh --table "$TABLE" --predict-args "" \
    --no-smoke --time "$TIME" ${DRY[@]+"${DRY[@]}"} | sed '/^Then, on the laptop/d'

# The mapping waits for the training jobs that are in the queue now. A run
# counts as trained when kept.json says its best.pt is the last epoch: a
# best.pt alone may be an earlier epoch of a training that was cut short.
AFTER="" CKPTS=()
for run in "${RUNS[@]}"; do
    CKPTS+=(--checkpoint "$run")
    JOB="$(job_of "$run")"
    if [[ -n "$JOB" ]]; then
        AFTER="${AFTER:+$AFTER:}$JOB"
    elif ((${#DRY[@]})); then
        [[ -f "$MODELS/$run/kept.json" ]] || AFTER="${AFTER:+$AFTER:}<pair_$run>"
    elif [[ ! -f "$MODELS/$run/kept.json" ]]; then
        echo "ERROR: $run is neither trained to the last epoch nor in the queue." \
            "Read the lines above." >&2
        exit 1
    fi
done

echo
echo "== Maps of twelve quads of Indiana"
MAPPING="$(squeue -h -u "$USER" -n "csdv_variant_$BLOCK" -o "%i" 2>/dev/null | head -n 1 || true)"
if [[ -n "$MAPPING" ]]; then
    # A second array would write the same maps.
    echo "The mapping array ${MAPPING%%_*} is in the queue already, nothing is submitted."
else
    scripts/chpc/region.sh variant "$BLOCK" --page "$BLOCK" "${CKPTS[@]}" \
        ${AFTER:+--after "$AFTER"} ${DRY[@]+"${DRY[@]}"}
fi

echo
echo "Nothing more to do here until all has ended."
echo "  scripts/chpc/full_length.sh status --table $TABLE    says what has ended"
echo "Then on the laptop, one login: scripts/chpc/full_length_pull.sh --table $TABLE"
