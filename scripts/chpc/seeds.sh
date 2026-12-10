#!/usr/bin/env bash
# The seed test in one command. Run on CHPC, after `source
# scripts/chpc/env.sh` and `activate_csdv`.
#
#   scripts/chpc/seeds.sh            submit everything
#   scripts/chpc/seeds.sh status     what has ended
#   scripts/chpc/seeds.sh --dry-run  print the jobs and submit nothing
#
# The test trains models again with other seeds (config/pair/seeds.csv: two
# more seeds of working model 1 and a second seed of wind_c_s0) and maps the
# 80 quads of Indiana with each. It asks how far the cause of a regional map
# moves when nothing but the seed changes.
#
# One call submits the training jobs (GPU, three to five hours each, side by
# side), their scores on the reserved places, one array that maps the quads
# with the new models when all of them are trained (80 tasks, 20 at a time,
# five to six hours) and one job per model for its patch layer. A training
# job that fails cancels the array. Nothing is submitted twice: a run that
# is trained or queued and a quad that is mapped are skipped, so the same
# command is given again after a failure.
#
#   --time LIMIT  Limit of a training job (default 12:00:00. A job that hits
#                 it left last.pt, and the same command goes on from there).
#
# Afterwards, on the laptop: scripts/chpc/seeds_pull.sh

set -euo pipefail

STEP=submit DRY=() TIME=12:00:00
while (($#)); do
    case "$1" in
        status) STEP=status; shift ;;
        --dry-run) DRY=(--dry-run); shift ;;
        --time) TIME="${2:?--time needs HH:MM:SS}"; shift 2 ;;
        -h | --help) sed -n '2,/^$/p' "$0" | sed '$d'; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "${CSDV_REPO:-}" ]]; then
    echo "ERROR: this script runs on CHPC, in a shell where scripts/chpc/env.sh was" \
        "sourced. On the laptop the command is scripts/chpc/seeds_pull.sh." >&2
    exit 1
fi
cd "$CSDV_REPO"
TABLE="config/pair/seeds.csv"
BLOCKS=(indiana_block indiana_ring indiana_south indiana_centre)
PAGE=indiana

RUNS=()
while IFS=, read -r run kind _rest; do
    [[ "$kind" == "score" || "$kind" == "train" ]] && RUNS+=("$run")
done < <(grep -v '^#' "$TABLE")

# job_of RUN: the queued or running training job of a run, or nothing.
job_of() {
    squeue -h -u "$USER" -n "pair_$1" -o "%i" 2>/dev/null | head -n 1 || true
}

if [[ "$STEP" == status ]]; then
    UNITS=()
    for name in "${BLOCKS[@]}"; do
        mapfile -t -O "${#UNITS[@]}" UNITS < <(grep -v '^#' "config/grid/$name.csv" |
            tail -n +2 | cut -d, -f5 | grep .)
    done
    ALL=1
    for run in "${RUNS[@]}"; do
        trained=no scored=no layer=no mapped=0
        [[ -f "$CSDV_RESULTS_ROOT/pairmodel/$run/best.pt" ]] && trained=yes
        JOB="$(job_of "$run")"
        [[ -n "$JOB" ]] && trained="job $JOB"
        [[ -f "$CSDV_EXPORT_DIR/pairmodel/$run/score/score.json" ]] && scored=yes
        for unit in "${UNITS[@]}"; do
            [[ -f "$CSDV_RESULTS_ROOT/disturbance/$unit/default/models/$run/checkpoint.txt" ]] &&
                mapped=$((mapped + 1))
        done
        [[ -f "$CSDV_EXPORT_DIR/blocks/${PAGE}__$run/patches.gpkg" ]] && layer=yes
        echo "$run: trained $trained, scored $scored, mapped $mapped of ${#UNITS[@]} quads, patch layer $layer"
        [[ "$scored" == yes && "$layer" == yes && "$mapped" == "${#UNITS[@]}" ]] || ALL=0
    done
    LEFT="$(squeue -h -u "$USER" -o "%j" 2>/dev/null | grep -c "^pair_\|^csdv_variant_$PAGE\|^csdv_patches" || true)"
    echo "Jobs of the test in the queue: $LEFT"
    if ((ALL)); then
        echo "All done. On the laptop: scripts/chpc/seeds_pull.sh"
    elif [[ "$LEFT" == 0 ]]; then
        echo "Not all done and nothing in the queue: give scripts/chpc/seeds.sh again," \
            "it submits only what is missing."
    fi
    exit 0
fi

echo "== Training: ${RUNS[*]}"
scripts/chpc/submit_pair_defoliation.sh --table "$TABLE" --predict-args "" \
    --no-smoke --time "$TIME" ${DRY[@]+"${DRY[@]}"} | sed '/^Then, on the laptop/d'

# The mapping waits for the training jobs that are in the queue now.
AFTER="" CKPTS=()
for run in "${RUNS[@]}"; do
    CKPTS+=(--checkpoint "$run")
    JOB="$(job_of "$run")"
    if [[ -n "$JOB" ]]; then
        AFTER="${AFTER:+$AFTER:}$JOB"
    elif ((${#DRY[@]})); then
        [[ -f "$CSDV_RESULTS_ROOT/pairmodel/$run/best.pt" ]] || AFTER="${AFTER:+$AFTER:}<pair_$run>"
    elif [[ ! -f "$CSDV_RESULTS_ROOT/pairmodel/$run/best.pt" ]]; then
        echo "ERROR: $run is neither trained nor in the queue. Read the lines above." >&2
        exit 1
    fi
done

echo
echo "== Maps of Indiana"
MAPPING="$(squeue -h -u "$USER" -n "csdv_variant_$PAGE" -o "%i" 2>/dev/null | head -n 1 || true)"
if [[ -n "$MAPPING" ]]; then
    # A second array would write the same maps.
    echo "The mapping array ${MAPPING%%_*} is in the queue already, nothing is submitted."
else
    scripts/chpc/region.sh variant "${BLOCKS[@]}" --page "$PAGE" "${CKPTS[@]}" \
        ${AFTER:+--after "$AFTER"} ${DRY[@]+"${DRY[@]}"}
fi

echo
echo "Nothing more to do here until all has ended, in about ten hours."
echo "  scripts/chpc/seeds.sh status    says what has ended"
echo "Then on the laptop, one login: scripts/chpc/seeds_pull.sh"
