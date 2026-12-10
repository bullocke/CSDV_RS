#!/usr/bin/env bash
# The CHPC part of the completed tornado boxes: the verdicts of the label run
# wind_fill, its build, the merged chip folder and the training jobs. Run on
# CHPC, after `source scripts/chpc/env.sh` and `activate_csdv`.
#
# The wind pilot judged a sample of the candidates of its tornado boxes. The
# label run wind_fill judges the rest of the storm's image pair in the
# training boxes (stage 3 of its windows), and wind_quiet holds forest chips
# of the same pairs without any candidate. Both were prepared on the laptop,
# where the boxes were made from the public height models, and are rendered
# here on a data transfer node from the image services.
#
# Before it, on the laptop (one login for both):
#   scripts/chpc/push_local_label_run.sh results/exports/label/wind_fill wind_fill \
#       --units --stacks-from results/exports/label/wind_pilot
#   scripts/chpc/push_local_label_run.sh results/exports/label/wind_quiet wind_quiet
#
# Usage:
#   scripts/chpc/wind_fill.sh test [--unit UNIT] [--cap DOLLARS]
#   scripts/chpc/wind_fill.sh label --cap DOLLARS [--throttle K] [--dry-run]
#   scripts/chpc/wind_fill.sh build [--again] [--dry-run]
#   scripts/chpc/wind_fill.sh evaluate [--time HH:MM:SS] [--dry-run]
#   scripts/chpc/wind_fill.sh checkpoints
#
# test      Checks that what the laptop sent is complete, asks Slurm whether
#           it takes the render job, renders the stage-3 windows of one small
#           box on a data transfer node and counts the calls of those windows
#           without making one. No cost. Read the two logs it names before
#           the next step.
# label     Renders the stage-3 windows of wind_fill, asks the two vision
#           models, renders and asks for the outlines
#           (submit_label_chain.sh --remote-naip, without the build), and
#           renders the windows of wind_quiet (no call). --cap is the hard
#           limit of the run's spending in dollars. The verdict job refuses
#           to start when a cautious forecast (0.81 cents a call) passes it.
# build     After the calls: checks that every stage-3 candidate has its two
#           verdicts, gives wind_quiet the answers and causes of wind_fill,
#           builds both runs, and compares the chips of the reserved boxes
#           with those of wind_pilot by pixel. --again builds a run that is
#           already built.
# evaluate  Merges scale_test, round2_wind (under the run name round2),
#           stable_forest, wind_fill and wind_quiet into merged_fill and
#           submits the rows of config/pair/wind_fill.csv. Steps that are
#           done are skipped, so the command can be given again. --time is
#           the limit of a training job (default 12:00:00. A job that hits
#           it left last.pt, and the same command goes on from there).
# checkpoints  Copies best.pt of the trained rows into the export folder, for
#           scripts/chpc/pull_pair_defoliation.sh --table
#           config/pair/wind_fill.csv on the laptop. The maps of a block
#           with the new models need no copy:
#             scripts/chpc/region.sh variant indiana_block indiana_ring \
#                 indiana_south indiana_centre --page indiana \
#                 --checkpoint wind_d_s0 --checkpoint wind_d_s1
#           The seeds of working model 1 are a test of their own:
#           scripts/chpc/seeds.sh.

set -euo pipefail

USAGE="usage: $0 test | label --cap DOLLARS | build | evaluate | checkpoints  (--help for the options)"
STEP="${1:?$USAGE}"
shift
DRY=() CAP="" THROTTLE=4 TRAIN_TIME="12:00:00" AGAIN=0 TEST_UNIT="p_wp_ok_20170518"
while (($#)); do
    case "$1" in
        --dry-run) DRY=(--dry-run); shift ;;
        --cap) CAP="${2:?--cap needs a value in dollars}"; shift 2 ;;
        --throttle) THROTTLE="${2:?--throttle needs a number}"; shift 2 ;;
        --time) TRAIN_TIME="${2:?--time needs a limit, for example 12:00:00}"; shift 2 ;;
        --unit) TEST_UNIT="${2:?--unit needs a unit}"; shift 2 ;;
        --again) AGAIN=1; shift ;;
        -h | --help) sed -n '2,/^$/p' "$0" | sed '$d'; exit 0 ;;
        *) echo "$USAGE" >&2; exit 1 ;;
    esac
done
[[ "$STEP" == "-h" || "$STEP" == "--help" ]] && { sed -n '2,/^$/p' "$0" | sed '$d'; exit 0; }

if [[ -z "${CSDV_REPO:-}" ]]; then
    echo "ERROR: this script runs on CHPC, in a shell where scripts/chpc/env.sh was" \
        "sourced. On the laptop there is nothing to submit." >&2
    exit 1
fi
: "${CSDV_SBATCH_CPU:?CSDV_SBATCH_CPU is not set in scripts/chpc/env.sh}"
cd "$CSDV_REPO"
mkdir -p "$CSDV_LOG_DIR"
LABELS="$CSDV_EXPORT_DIR/label"
FILL="$LABELS/wind_fill"
QUIET="$LABELS/wind_quiet"
PILOT="$LABELS/wind_pilot"
TABLE="config/pair/wind_fill.csv"
SLURM="$CSDV_REPO/scripts/slurm"
STAGE=3
BUILD_STAGES="1,2,3,9"
RUN_TAG="${CSDV_LABEL_RUN_TAG:-default}"
# The boxes were made on the laptop: every job reads them from the export
# tree. Slurm copies this shell's environment into the jobs.
export CSDV_LABEL_UNITS=exports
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
    local cmd=(sbatch --parsable)
    [[ -n "$after" ]] && cmd+=(--dependency="afterok:$after" --kill-on-invalid-dep=yes)
    cmd+=("$@")
    if [[ ${#DRY[@]} -gt 0 ]]; then
        printf 'would submit:' >&2; printf ' %q' "${cmd[@]}" >&2; echo >&2
        echo "<job>"
    else
        local id
        id="$("${cmd[@]}")"
        echo "${id%%;*}"
    fi
}
# The files of a label folder that the laptop sent.
sent() {
    local folder="$1" file
    shift
    for file in "$@"; do
        [[ -e "$folder/$file" ]] || {
            echo "ERROR: no $file in $folder. On the laptop:" \
                "scripts/chpc/push_local_label_run.sh (see the head of this script)." >&2
            exit 1
        }
    done
}
# Window IDs of a unit and stage, comma-separated.
windows_of() {
    awk -F, -v unit="$2" -v stage="$3" '
        NR == 1 { for (i = 1; i <= NF; i++) col[$i] = i; next }
        $col["unit"] == unit && $col["stage"] == stage { printf "%s%s", sep, $col["window_id"]; sep = "," }
    ' "$1/windows.csv"
}

case "$STEP" in
    test)
        CAP="${CAP:-14}"
        sent "$FILL" windows.csv units.csv judged.csv answers.jsonl sites.csv \
            locations.csv config.yaml cause_overrides.csv candidates
        sent "$QUIET" windows.csv units.csv sites.csv locations.csv config.yaml
        MISSING=0
        while read -r unit; do
            for file in "runs/$RUN_TAG/$unit/run_params.json" "runs/$RUN_TAG/$unit/unit.json" \
                "runs/$RUN_TAG/$unit/disturbances.gpkg" \
                "run_layers/$unit/$RUN_TAG/detection/probability.tif" \
                "run_layers/$unit/$RUN_TAG/layers/forest.tif"; do
                [[ -f "$CSDV_EXPORT_DIR/$file" ]] || { echo "missing: $file"; MISSING=$((MISSING + 1)); }
            done
        done < <(tail -n +2 "$FILL/units.csv" | cut -d, -f1 | tr -d '\r' | grep .)
        ((MISSING == 0)) || {
            echo "ERROR: $MISSING files of the units are not in $CSDV_EXPORT_DIR." \
                "Send them from the laptop with --units." >&2
            exit 1
        }
        N_UNITS=$(($(wc -l <"$FILL/units.csv") - 1))
        N_STACKS=0
        [[ -d "$FILL/stacks" ]] &&
            N_STACKS=$(find "$FILL/stacks" -mindepth 2 -maxdepth 2 -name meta.json | wc -l)
        echo "wind_fill: $N_UNITS units with their runs, $N_STACKS window stacks from the laptop."
        awk -F, 'NR == 1 { for (i = 1; i <= NF; i++) if ($i == "stage") c = i; next }
            { n[$c]++ } END { for (s in n) printf "  stage %s: %d windows\n", s, n[s] }' \
            "$FILL/windows.csv" | sort
        K=$(grep -n "^$TEST_UNIT\$" <(tail -n +2 "$FILL/units.csv" | cut -d, -f1 | tr -d '\r') | cut -d: -f1)
        : "${K:?$TEST_UNIT is not in $FILL/units.csv}"
        WINDOWS="$(windows_of "$FILL" "$TEST_UNIT" "$STAGE")"
        : "${WINDOWS:?$TEST_UNIT has no window of stage $STAGE}"
        echo "Asking Slurm whether it takes the render job (nothing is submitted):"
        sbatch --test-only "$SLURM/run_label_render_remote.sbatch" \
            "$FILL" --stage "$STAGE" || {
            echo "ERROR: Slurm refused the render job. Look at the message above." >&2
            exit 1
        }
        RENDER="$(submit "" --array="$K-$K" --output="$CSDV_LOG_DIR/%x-%A_%a.out" \
            "$SLURM/run_label_render_remote.sbatch" "$FILL" --stage "$STAGE")"
        COUNT="$(submit "$RENDER" --job-name=csdv_label_verdict_test \
            --output="$CSDV_LOG_DIR/%x-%j.out" "$SLURM/run_label_verdict.sbatch" \
            "$FILL" --windows "$WINDOWS" --cap "$CAP" --dry-run)"
        echo
        echo "Render of $TEST_UNIT (windows $WINDOWS): job $RENDER"
        echo "Count of its calls, none made: job $COUNT"
        echo "When both have ended (squeue -u \$USER):"
        echo "  tail -n 6 $CSDV_LOG_DIR/csdv_label_render_remote-${RENDER}_$K.out"
        echo "  tail -n 3 $CSDV_LOG_DIR/csdv_label_verdict_test-$COUNT.out"
        echo "Good: the first names every window and no 'Skipped', with dates 'by item'."
        echo "The second counts two calls for each request."
        ;;
    label)
        : "${CAP:?--cap is required: the hard limit of the spending in dollars, 14 in the plan}"
        sent "$FILL" windows.csv units.csv judged.csv answers.jsonl candidates
        sent "$QUIET" windows.csv units.csv
        # The quiet windows hold no candidate to judge. With the list of
        # wind_fill no request is made for the candidates of their other
        # intervals.
        [[ -d "$QUIET/candidates" ]] || run cp -rp "$FILL/candidates" "$QUIET/"
        run cp -p "$FILL/judged.csv" "$QUIET/judged.csv"
        scripts/chpc/submit_label_chain.sh "$FILL" --stage "$STAGE" --cap "$CAP" \
            --remote-naip --no-build --throttle "$THROTTLE" ${DRY[@]+"${DRY[@]}"}
        echo
        scripts/chpc/submit_label_chain.sh "$QUIET" --stage 1 --render-only \
            --remote-naip --throttle 2 ${DRY[@]+"${DRY[@]}"}
        echo
        echo "When every job has ended: scripts/chpc/wind_fill.sh build"
        ;;
    build)
        sent "$FILL" windows.csv judged.csv answers.jsonl cause_overrides.csv sites.csv stacks
        sent "$QUIET" windows.csv sites.csv stacks
        sent "$PILOT" chips/chips.parquet sites.csv
        python -c "import pandas" 2>/dev/null || {
            echo "ERROR: no Python with pandas. Give activate_csdv first." >&2
            exit 1
        }
        # Every candidate of stage 3 needs a verdict of both models. A build
        # on fewer would leave the others unlabelled without a word.
        python - "$FILL" "$STAGE" <<'PY'
import json
import sys
from pathlib import Path

import pandas as pd

root, stage = Path(sys.argv[1]), int(sys.argv[2])
windows = pd.read_csv(root / "windows.csv", keep_default_na=False)
staged = set(windows.loc[windows["stage"].astype(int) == stage, "window_id"])
judged = pd.read_csv(root / "judged.csv", dtype=str, keep_default_na=False)
asked = judged[judged["window_id"].isin(staged)]
have: dict[tuple[str, str], set[str]] = {}
polygons = 0
for line in (root / "answers.jsonl").read_text().splitlines():
    if not line.strip():
        continue
    rec = json.loads(line)
    if rec.get("error") or rec["window_id"] not in staged:
        continue
    if rec["kind"] == "verdict":
        have.setdefault((rec["window_id"], rec["cand_id"]), set()).add(rec["model"])
    else:
        polygons += 1
both = sum(len(have.get(key, ())) >= 2 for key in zip(asked["window_id"], asked["cand_id"]))
stacks = sum((root / "stacks" / w / "meta.json").exists() for w in staged)
print(f"stage {stage}: {len(staged)} windows, {stacks} rendered, {len(asked)} candidates, "
      f"{both} with both verdicts, {polygons} outlines")
if both < 0.98 * len(asked):
    sys.exit(f"ERROR: {len(asked) - both} candidates lack a verdict. Give "
             "`scripts/chpc/wind_fill.sh label --cap ...` again: it sends only what is missing.")
PY
        if [[ -f "$FILL/ledger.jsonl" ]]; then
            echo "Calls in the ledger: $(wc -l <"$FILL/ledger.jsonl")"
        fi
        # The quiet chips take the labels of wind_fill where a loss of
        # another interval crosses them.
        run cp -p "$FILL/answers.jsonl" "$FILL/cause_overrides.csv" "$FILL/judged.csv" "$QUIET/"
        [[ -d "$QUIET/candidates" ]] || run cp -rp "$FILL/candidates" "$QUIET/"
        BUILD=""
        if [[ -f "$FILL/chips/chips.parquet" ]] && ((!AGAIN)); then
            echo "wind_fill is built (--again builds it anew)."
        else
            BUILD="$(submit "" "${CPU[@]}" --job-name=csdv_label_build_fill \
                --output="$CSDV_LOG_DIR/%x-%j.out" \
                "$SLURM/run_label_build.sbatch" "$FILL" --stage "$BUILD_STAGES")"
            echo "build of wind_fill: job $BUILD"
        fi
        if [[ -f "$QUIET/chips/chips.parquet" ]] && ((!AGAIN)); then
            echo "wind_quiet is built (--again builds it anew)."
        else
            JOB="$(submit "" "${CPU[@]}" --job-name=csdv_label_build_quiet \
                --output="$CSDV_LOG_DIR/%x-%j.out" \
                "$SLURM/run_label_build.sbatch" "$QUIET" --stage 1)"
            echo "build of wind_quiet: job $JOB"
        fi
        # sbatch --wrap runs its line under sh, where the activation of the
        # environment trips over a bash-only completion file (a syntax error
        # in the log that changes nothing). bash -c avoids it.
        CHECK="$(submit "$BUILD" "${CPU[@]}" --job-name=csdv_fill_test_chips --time=00:30:00 \
            --mem=4G --output="$CSDV_LOG_DIR/%x-%j.out" \
            --wrap "bash -c \"source '$CSDV_REPO/scripts/chpc/env.sh' && activate_csdv && python '$CSDV_REPO/scripts/chpc/compare_label_chips.py' --a '$FILL' --b '$PILOT' --role test\"")"
        echo "chips of the reserved boxes against wind_pilot: job $CHECK"
        echo "  tail -n 9 $CSDV_LOG_DIR/csdv_fill_test_chips-$CHECK.out"
        echo
        echo "Then on the laptop, for the tables of the new labels:"
        echo "  scripts/chpc/pull_exports.sh label/wind_fill/labels"
        echo "And here, once the labels have been looked at: scripts/chpc/wind_fill.sh evaluate"
        ;;
    evaluate)
        for name in scale_test round2_wind stable_forest wind_fill wind_quiet \
            merged_wind merged_r2_norej; do
            [[ -f "$LABELS/$name/chips/chips.parquet" ]] || {
                echo "ERROR: no chips/chips.parquet in $LABELS/$name." \
                    "wind_fill and wind_quiet come from: scripts/chpc/wind_fill.sh build" >&2
                exit 1
            }
        done
        sent "$FILL" sites.csv
        sent "$QUIET" sites.csv
        # The merged chip folder. Links only, so a small CPU job.
        MERGE=""
        if [[ -f "$LABELS/merged_fill/chips/chips.parquet" ]]; then
            echo "merged_fill is merged."
        else
            MERGE="$(submit "" "${CPU[@]}" --job-name=csdv_merge_merged_fill --time=01:00:00 \
                --output="$CSDV_LOG_DIR/%x-%j.out" \
                "$SLURM/run_csdv_cpu.sbatch" pair merge-chips \
                --out "$LABELS/merged_fill" --run "scale_test=$LABELS/scale_test" \
                --run "round2=$LABELS/round2_wind" --run "stable_forest=$LABELS/stable_forest" \
                --run "wind_fill=$FILL" --run "wind_quiet=$QUIET")"
            echo "merge of merged_fill: job $MERGE"
        fi
        # One GPU job per row of the run table, after the merge.
        scripts/chpc/submit_pair_defoliation.sh --table "$TABLE" \
            --predict-args "" --no-smoke --time "$TRAIN_TIME" \
            ${MERGE:+--after "$MERGE"} ${DRY[@]+"${DRY[@]}"}
        echo
        echo "When the jobs have ended: scripts/chpc/wind_fill.sh checkpoints"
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
