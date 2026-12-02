#!/usr/bin/env bash
# The CHPC part of the wind pilot: the labels of round 2 with corrected
# causes, the merged chip folder, and the training jobs. Run on CHPC, after
# `source scripts/chpc/env.sh` and `activate_csdv`.
#
# Before it, on the laptop:
#   scripts/chpc/push_label_chips.sh results/exports/label/wind_pilot wind_pilot
#
# Usage:
#   scripts/chpc/wind_pilot.sh evaluate [--optional] [--time HH:MM:SS] [--dry-run]
#   scripts/chpc/wind_pilot.sh checkpoints
#
# evaluate  1. Builds the label folder round2_wind: the sample and answers of
#              round2_norej with config/label/round2_wind (the causes of the
#              old wind places corrected). No call to a vision model.
#           2. Merges scale_test, round2_wind (under the run name round2),
#              stable_forest and wind_pilot into merged_wind.
#           3. Submits the rows of config/pair/wind_pilot.csv: two models
#              trained as working model 1 was, without and with the tornado
#              boxes, and working model 1 scored on the same test chips.
#           Steps that are done are skipped, so the command can be given
#           again. --optional adds the second seeds. --time is the limit of
#           a training job (default 12:00:00. A job that hits it left
#           last.pt, and the same command goes on from there).
# checkpoints  Copies best.pt of the trained rows into the export folder, so
#           that scripts/chpc/pull_pair_defoliation.sh --table
#           config/pair/wind_pilot.csv brings them to the laptop, where the
#           reserved boxes are mapped with `csdv pair map-box`.
#
# Afterwards, on the laptop:
#   scripts/chpc/pull_pair_defoliation.sh --table config/pair/wind_pilot.csv

set -euo pipefail

USAGE="usage: $0 evaluate [--optional] [--time HH:MM:SS] [--dry-run] | checkpoints"
STEP="${1:?$USAGE}"
shift
DRY=()
TABLE_ARGS=()
TRAIN_TIME="12:00:00"
while (($#)); do
    case "$1" in
        --dry-run) DRY=(--dry-run); shift ;;
        --optional) TABLE_ARGS+=(--optional); shift ;;
        --time) TRAIN_TIME="${2:?--time needs a limit, for example 12:00:00}"; shift 2 ;;
        -h | --help) sed -n '2,32p' "$0"; exit 0 ;;
        *) echo "$USAGE" >&2; exit 1 ;;
    esac
done

: "${CSDV_REPO:?source scripts/chpc/env.sh first}"
: "${CSDV_SBATCH_CPU:?CSDV_SBATCH_CPU is not set in scripts/chpc/env.sh}"
cd "$CSDV_REPO"
mkdir -p "$CSDV_LOG_DIR"
LABELS="$CSDV_EXPORT_DIR/label"
TABLE="config/pair/wind_pilot.csv"

case "$STEP" in
    evaluate)
        BASE="$LABELS/round2_norej"
        VARIANT="$LABELS/round2_wind"
        for name in scale_test round2_norej stable_forest wind_pilot; do
            [[ -f "$LABELS/$name/chips/chips.parquet" ]] || {
                echo "ERROR: no chips/chips.parquet in $LABELS/$name." \
                    "wind_pilot comes from the laptop: scripts/chpc/push_label_chips.sh" >&2
                exit 1
            }
        done
        [[ -f "$LABELS/wind_pilot/sites.csv" ]] || {
            echo "ERROR: no sites.csv in $LABELS/wind_pilot (the roles of its boxes)." >&2
            exit 1
        }
        [[ -d "$LABELS/round2/stacks" ]] || {
            echo "ERROR: no stacks in $LABELS/round2, which the build reads." >&2
            exit 1
        }
        read -r -a CPU <<<"$CSDV_SBATCH_CPU"
        run() {
            # run COMMAND...: print it in a dry run, do it otherwise.
            if [[ ${#DRY[@]} -gt 0 ]]; then
                printf 'would run:'; printf ' %q' "$@"; echo
            else
                "$@"
            fi
        }
        submit() {
            # submit DEPENDENCY SBATCH-ARGUMENTS...: prints the job ID.
            local after="$1"
            shift
            local cmd=(sbatch --parsable "${CPU[@]}" --output="$CSDV_LOG_DIR/%x-%j.out")
            [[ -n "$after" ]] && cmd+=(--dependency="afterok:$after" --kill-on-invalid-dep=yes)
            cmd+=("$@")
            if [[ ${#DRY[@]} -gt 0 ]]; then
                printf 'would submit:' >&2; printf ' %q' "${cmd[@]}" >&2; echo >&2
                echo "<job>"
            else
                "${cmd[@]}"
            fi
        }
        # 1. Round 2 with the corrected causes: the same sample and answers,
        #    another config.yaml and its table of causes, the stacks through a
        #    link. No call.
        BUILD=""
        if [[ -f "$VARIANT/chips/chips.parquet" ]]; then
            echo "round2_wind is built."
        else
            run mkdir -p "$VARIANT"
            for file in windows.csv units.csv judged.csv answers.jsonl \
                locations.csv sites.csv sample_strata.csv; do
                [[ -f "$BASE/$file" ]] && run cp -p "$BASE/$file" "$VARIANT/"
            done
            [[ -d "$VARIANT/candidates" ]] || run cp -rp "$BASE/candidates" "$VARIANT/"
            [[ -e "$VARIANT/stacks" ]] || run ln -s ../round2/stacks "$VARIANT/stacks"
            run cp config/label/round2_wind/config.yaml "$VARIANT/config.yaml"
            run cp config/label/round2_wind/cause_overrides.csv "$VARIANT/cause_overrides.csv"
            BUILD="$(submit "" --job-name=csdv_label_build_wind \
                "$CSDV_REPO/scripts/slurm/run_label_build.sbatch" "$VARIANT" --stage 1,2)"
            echo "build of round2_wind: job $BUILD"
        fi
        # 2. The merged chip folder. Links only, so a small CPU job.
        MERGE=""
        if [[ -f "$LABELS/merged_wind/chips/chips.parquet" ]]; then
            echo "merged_wind is merged."
        else
            MERGE="$(submit "$BUILD" --job-name=csdv_merge_merged_wind --time=01:00:00 \
                "$CSDV_REPO/scripts/slurm/run_csdv_cpu.sbatch" pair merge-chips \
                --out "$LABELS/merged_wind" --run "scale_test=$LABELS/scale_test" \
                --run "round2=$VARIANT" --run "stable_forest=$LABELS/stable_forest" \
                --run "wind_pilot=$LABELS/wind_pilot")"
            echo "merge of merged_wind: job $MERGE"
        fi
        # 3. One GPU job per row of the run table, after the merge.
        scripts/chpc/submit_pair_defoliation.sh --table "$TABLE" \
            --predict-args "" --no-smoke --time "$TRAIN_TIME" \
            ${MERGE:+--after "$MERGE"} \
            ${TABLE_ARGS[@]+"${TABLE_ARGS[@]}"} ${DRY[@]+"${DRY[@]}"}
        echo
        echo "When the jobs have ended: scripts/chpc/wind_pilot.sh checkpoints"
        echo "Then on the laptop: scripts/chpc/pull_pair_defoliation.sh --table $TABLE"
        ;;
    checkpoints)
        while IFS=, read -r name kind _rest; do
            [[ "$kind" == "score" || "$kind" == "train" ]] || continue
            src="$CSDV_RESULTS_ROOT/pairmodel/$name/best.pt"
            dest="$CSDV_EXPORT_DIR/pairmodel/$name"
            if [[ -f "$src" && -d "$dest" ]]; then
                cp -p "$src" "$dest/best.pt"
                echo "$name: best.pt copied to $dest"
            else
                echo "$name: not trained yet, or no export folder"
            fi
        done < <(grep -v '^#' "$TABLE")
        ;;
    *)
        echo "$USAGE" >&2
        exit 1
        ;;
esac
