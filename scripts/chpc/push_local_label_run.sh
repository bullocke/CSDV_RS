#!/usr/bin/env bash
# Send a label run whose units were made on this machine to CHPC, so that its
# windows are rendered, judged and built there. Run locally.
#
# Such units come from the public height models (`csdv grid local-unit`) and
# have no NAIP mosaics on CHPC. Their runs go into the export tree on CHPC,
# laid out as on this machine, and the jobs read them from there
# (scripts/chpc/submit_label_chain.sh --remote-naip, CSDV_LABEL_UNITS=exports).
# For a label run of units that were made on CHPC use push_label_run.sh.
#
# Usage:
#   scripts/chpc/push_local_label_run.sh LABEL_DIR NAME [--units]
#       [--stacks-from DIR] [--dry-run] [--logout]
#
#   LABEL_DIR          Local folder of the label run.
#   NAME               Folder name on CHPC, under $CSDV_EXPORT_DIR/label/.
#   --units            Also send the run and the cell layers of every unit in
#                      LABEL_DIR/units.csv (runs/<tag>/<unit> and
#                      run_layers/<unit>/<tag> of the local export folder,
#                      about 2 MB a unit).
#   --stacks-from DIR  Also send the window stacks of another local label
#                      run (DIR/stacks) into this one on CHPC. For a run that
#                      continues an earlier one: the build covers every
#                      stage, so it needs the stacks of the stages that were
#                      rendered here. About 10 MB a window.
#   --dry-run          List what would be copied.
#   --logout           Close the shared SSH connection and stop.
#
# Sent from LABEL_DIR: windows.csv, units.csv, judged.csv, answers.jsonl,
# locations.csv, sites.csv, config.yaml, cause_overrides.csv,
# track_distance.csv, sample_strata.csv, fire_perimeters.gpkg and
# candidates/. Not sent: requests/ (they are rendered again on CHPC),
# ledger.jsonl and responses/ (the run on CHPC counts its own spending), and
# no API key.
#
# Settings (environment, as for pull_exports.sh):
#   CSDV_CHPC_HOST      ssh target, e.g. u0123456@dtn07.chpc.utah.edu.
#   CSDV_CHPC_EXPORTS   $CSDV_EXPORT_DIR on CHPC.
#   CSDV_LOCAL_UNITS    Local export folder of the units. Default:
#                       <repo>/results/exports.
#   CSDV_LABEL_RUN_TAG  Run tag of the units. Default: default.
#
# One login serves every copy, also those of a later call within eight hours
# (CSDV_SSH_PERSIST). A copy that stops is tried three times and goes on
# where it stopped, as does the same command given again.

set -euo pipefail

DRY=() LOGOUT=0 UNITS=0 STACKS_FROM=""
POS=()
while (($#)); do
    case "$1" in
        --dry-run) DRY=(--dry-run); shift ;;
        --logout) LOGOUT=1; shift ;;
        --units) UNITS=1; shift ;;
        --stacks-from) STACKS_FROM="${2:?--stacks-from needs a label run folder}"; shift 2 ;;
        -h | --help) sed -n '2,/^$/p' "$0" | sed '$d'; exit 0 ;;
        -*) echo "Unknown option: $1" >&2; exit 2 ;;
        *) POS+=("$1"); shift ;;
    esac
done

: "${CSDV_CHPC_HOST:?export CSDV_CHPC_HOST, e.g. u0123456@dtn07.chpc.utah.edu}"
: "${CSDV_CHPC_EXPORTS:?export CSDV_CHPC_EXPORTS, the absolute \$CSDV_EXPORT_DIR on CHPC}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOCAL_UNITS="${CSDV_LOCAL_UNITS:-$REPO/results/exports}"
RUN_TAG="${CSDV_LABEL_RUN_TAG:-default}"

# One SSH connection for every copy. Without it each rsync logs in again.
mkdir -p "$HOME/.ssh"
SSH_OPTS=(-o ControlMaster=auto -o "ControlPath=$HOME/.ssh/csdv-%C"
    -o "ControlPersist=${CSDV_SSH_PERSIST:-8h}"
    -o ServerAliveInterval=30 -o ServerAliveCountMax=6)
if ((LOGOUT)); then
    ssh "${SSH_OPTS[@]}" -O exit "$CSDV_CHPC_HOST" || true
    exit 0
fi

USAGE="usage: $0 LABEL_DIR NAME [--units] [--stacks-from DIR] [--dry-run]"
LABEL_DIR="${POS[0]:?$USAGE}"
NAME="${POS[1]:?$USAGE}"
LABEL_DIR="${LABEL_DIR%/}"
for needed in windows.csv units.csv; do
    [[ -f "$LABEL_DIR/$needed" ]] || { echo "ERROR: $LABEL_DIR has no $needed." >&2; exit 1; }
done
if [[ -n "$STACKS_FROM" && ! -d "${STACKS_FROM%/}/stacks" ]]; then
    echo "ERROR: ${STACKS_FROM%/} has no stacks/." >&2
    exit 1
fi

login() {
    ssh "${SSH_OPTS[@]}" -O check "$CSDV_CHPC_HOST" 2>/dev/null && return 0
    echo "Logging in to $CSDV_CHPC_HOST (once for this run)."
    ssh "${SSH_OPTS[@]}" "$CSDV_CHPC_HOST" true
}
RSYNC=(rsync -ah --partial --mkpath --info=stats1,progress2 -e "ssh ${SSH_OPTS[*]}"
    ${DRY[@]+"${DRY[@]}"})
# A copy, tried three times.
push() {
    local try rc=0
    for try in 1 2 3; do
        rc=0
        "${RSYNC[@]}" "$@" || rc=$?
        ((rc == 0)) && return 0
        echo "rsync stopped (code $rc), attempt $try of 3." >&2
        sleep 15
        login || true
    done
    return "$rc"
}

login
REMOTE="$CSDV_CHPC_HOST:$CSDV_CHPC_EXPORTS"

echo "== small files of $LABEL_DIR -> label/$NAME"
push --include='windows.csv' --include='units.csv' --include='judged.csv' \
    --include='answers.jsonl' --include='locations.csv' --include='sites.csv' \
    --include='config.yaml' --include='cause_overrides.csv' \
    --include='track_distance.csv' --include='sample_strata.csv' \
    --include='fire_perimeters.gpkg' \
    --include='candidates/' --include='candidates/*.gpkg' --exclude='*' \
    "$LABEL_DIR/" "$REMOTE/label/$NAME/"

if ((UNITS)); then
    mapfile -t IDS < <(tail -n +2 "$LABEL_DIR/units.csv" | cut -d, -f1 | tr -d '\r' | grep .)
    RUN_RULES=() LAYER_RULES=()
    for unit in "${IDS[@]}"; do
        for needed in "runs/$RUN_TAG/$unit/run_params.json" "runs/$RUN_TAG/$unit/unit.json" \
            "run_layers/$unit/$RUN_TAG/detection/probability.tif"; do
            [[ -f "$LOCAL_UNITS/$needed" ]] || {
                echo "ERROR: no $LOCAL_UNITS/$needed. Is CSDV_LOCAL_UNITS right?" >&2
                exit 1
            }
        done
        RUN_RULES+=(--include="/$unit/***")
        LAYER_RULES+=(--include="/$unit/" --include="/$unit/$RUN_TAG/***")
    done
    echo "== ${#IDS[@]} units of $LOCAL_UNITS -> runs/$RUN_TAG and run_layers"
    push "${RUN_RULES[@]}" --exclude='*' \
        "$LOCAL_UNITS/runs/$RUN_TAG/" "$REMOTE/runs/$RUN_TAG/"
    push "${LAYER_RULES[@]}" --exclude='*' \
        "$LOCAL_UNITS/run_layers/" "$REMOTE/run_layers/"
fi

if [[ -n "$STACKS_FROM" ]]; then
    echo "== stacks of ${STACKS_FROM%/} -> label/$NAME/stacks ($(du -sh "${STACKS_FROM%/}/stacks" | cut -f1))"
    push "${STACKS_FROM%/}/stacks/" "$REMOTE/label/$NAME/stacks/"
fi
echo "All copies done."
