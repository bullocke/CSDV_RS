#!/usr/bin/env bash
# Bring the small maps of a block of quads from CHPC to this machine. Run
# locally, after scripts/chpc/region.sh status NAME on CHPC shows every quad
# exported.
#
#   scripts/chpc/region_pull.sh [NAME ...] [--variant RUN] [--blocks FOLDER] [--dry-run]
#
# NAME is a batch file of config/grid (default: indiana_block indiana_ring),
# or a block cut into parts: vermont stands for vermont_1, vermont_2, ...
#
# One login serves the whole run and later runs: the script opens one SSH
# connection, every copy goes through it, and it stays open for
# CSDV_SSH_PERSIST (default 8h). So several names, models and folders in
# one command ask for the password and the phone once. A copy that breaks
# is tried again twice, and a second run copies only what is missing.
# scripts/chpc/region_pull.sh --logout closes the connection.
# Per quad it copies the cell layers at 19.2 m (probability of the
# Disturbance Index, forest mask, canopy cover and height), the pair model's
# maps (probability and cause per interval), and the run's summary tables.
# About 25 MB per quad. No vector file, figure or quicklook is copied: with
# those a quad comes to about 300 MB.
#
# --variant RUN also copies the maps that another pair model made of the
# quads (scripts/chpc/region.sh variant ... --checkpoint RUN), about 5 MB
# per quad. They land beside the default map, in
# run_layers/<unit>/default/models/RUN. Give it once per model. Without it
# the maps of other models stay on CHPC.
#
# --blocks FOLDER copies the patch layer of a block (scripts/chpc/region.sh
# patches ... --page FOLDER): a few MB. The layer of another model is the
# folder FOLDER__RUN. With it and no NAME, nothing else is copied.
#
# Settings (environment, as for round2_pull.sh): CSDV_CHPC_HOST,
# CSDV_CHPC_EXPORTS, and optionally CSDV_LOCAL_EXPORTS.

set -euo pipefail

DRY=() NAMES=() BLOCKS=() VARIANTS=() LOGOUT=0 MISSING=()
while (($#)); do
    case "$1" in
        --dry-run) DRY=(--dry-run); shift ;;
        --logout) LOGOUT=1; shift ;;
        --blocks) BLOCKS+=("${2:?--blocks needs a folder name}"); shift 2 ;;
        --variant) VARIANTS+=("${2:?--variant needs the name of a training run}"); shift 2 ;;
        -h | --help) sed -n '2,/^$/p' "$0" | sed '$d'; exit 0 ;;
        -*) echo "Unknown option: $1" >&2; exit 2 ;;
        *) NAMES+=("$1"); shift ;;
    esac
done
((${#NAMES[@]} + ${#BLOCKS[@]})) || NAMES=(indiana_block indiana_ring)

: "${CSDV_CHPC_HOST:?export CSDV_CHPC_HOST, e.g. u0123456@dtn07.chpc.utah.edu}"
: "${CSDV_CHPC_EXPORTS:?export CSDV_CHPC_EXPORTS, the absolute \$CSDV_EXPORT_DIR on CHPC}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOCAL="${CSDV_LOCAL_EXPORTS:-$REPO/results/chpc_exports}"

# One SSH connection for every copy. Without it each rsync logs in again.
mkdir -p "$HOME/.ssh"
SSH_OPTS=(-o ControlMaster=auto -o "ControlPath=$HOME/.ssh/csdv-%C"
    -o "ControlPersist=${CSDV_SSH_PERSIST:-8h}"
    -o ServerAliveInterval=30 -o ServerAliveCountMax=6)
if ((LOGOUT)); then
    ssh "${SSH_OPTS[@]}" -O exit "$CSDV_CHPC_HOST" || true
    exit 0
fi
login() {
    ssh "${SSH_OPTS[@]}" -O check "$CSDV_CHPC_HOST" 2>/dev/null && return 0
    echo "Logging in to $CSDV_CHPC_HOST (once for this run)."
    ssh "${SSH_OPTS[@]}" "$CSDV_CHPC_HOST" true
}
RSYNC=(rsync -avh --partial --prune-empty-dirs --info=stats1 -e "ssh ${SSH_OPTS[*]}"
    ${DRY[@]+"${DRY[@]}"})
# A copy, tried three times. Code 23 (a folder that is not there) is not
# tried again.
pull() {
    local try rc=0
    for try in 1 2 3; do
        rc=0
        "${RSYNC[@]}" "$@" || rc=$?
        ((rc == 0 || rc == 23)) && return "$rc"
        echo "rsync stopped (code $rc), attempt $try of 3." >&2
        sleep 15
        login || true
    done
    return "$rc"
}

# A block cut into parts stands for its parts.
EXPANDED=()
for name in ${NAMES[@]+"${NAMES[@]}"}; do
    if [[ -f "$REPO/config/grid/$name.csv" ]]; then
        EXPANDED+=("$name")
        continue
    fi
    mapfile -t PARTS < <(ls "$REPO/config/grid/$name"_[0-9]*.csv 2>/dev/null | sort -V)
    ((${#PARTS[@]})) || { echo "ERROR: no batch file $REPO/config/grid/$name.csv" >&2; exit 1; }
    for part in "${PARTS[@]}"; do EXPANDED+=("$(basename "$part" .csv)"); done
done
NAMES=(${EXPANDED[@]+"${EXPANDED[@]}"})
login

df -h /mnt/c 2>/dev/null | tail -1 || true
for name in ${NAMES[@]+"${NAMES[@]}"}; do
    batch="$REPO/config/grid/$name.csv"
    [[ -f "$batch" ]] || { echo "ERROR: no batch file $batch" >&2; exit 1; }
    mapfile -t UNITS < <(grep -v '^#' "$batch" | tail -n +2 | cut -d, -f5 | grep .)
    # The maps of other models, only the ones asked for. The rules are read
    # in order, so they stand before the rule that takes a whole quad.
    LAYERS=() RUNS=()
    if ((${#VARIANTS[@]})); then
        LAYERS+=(--include='/*/*/models/')
        for run in "${VARIANTS[@]}"; do LAYERS+=(--include="/*/*/models/$run/***"); done
    fi
    LAYERS+=(--exclude='/*/*/models/***')
    for unit in "${UNITS[@]}"; do
        LAYERS+=(--include="$unit/***")
        RUNS+=(--include="$unit/" --include="$unit/*.json" --include="$unit/objects.csv"
            --include="$unit/report.md")
    done
    echo "== $name: ${#UNITS[@]} quads"
    mkdir -p "$LOCAL/run_layers" "$LOCAL/runs/default" "$LOCAL/checks/$name"
    pull "${LAYERS[@]}" --exclude='*' \
        "$CSDV_CHPC_HOST:$CSDV_CHPC_EXPORTS/run_layers/" "$LOCAL/run_layers/"
    pull "${RUNS[@]}" --exclude='*' \
        "$CSDV_CHPC_HOST:$CSDV_CHPC_EXPORTS/runs/default/" "$LOCAL/runs/default/"
    pull "$CSDV_CHPC_HOST:$CSDV_CHPC_EXPORTS/checks/$name/" "$LOCAL/checks/$name/" ||
        echo "WARNING: no checks folder of $name on CHPC." >&2
done
for folder in ${BLOCKS[@]+"${BLOCKS[@]}"}; do
    echo "== patches of $folder"
    mkdir -p "$LOCAL/blocks/$folder"
    if ! pull "$CSDV_CHPC_HOST:$CSDV_CHPC_EXPORTS/blocks/$folder/" "$LOCAL/blocks/$folder/"; then
        echo "WARNING: blocks/$folder was not copied. Is it on CHPC?" >&2
        rmdir "$LOCAL/blocks/$folder" 2>/dev/null || true
        MISSING+=("$folder")
    fi
done
if ((${#MISSING[@]})); then
    echo "Not copied: ${MISSING[*]}" >&2
    exit 1
fi
echo "All copies done."
