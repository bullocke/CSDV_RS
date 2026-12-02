#!/usr/bin/env bash
# Copy a label run that was built on this machine to CHPC, chips and all, so
# that it can be merged with other runs and trained on. Run locally.
#
# For a label run whose units were made on this machine (csdv grid
# local-unit) and whose labels were built here with the imagery (csdv label
# build): CHPC has no mosaics and no run folders for such units, so the
# finished chips travel.
#
# Sent: chips/ (the four-band chips, the label rasters and chips.parquet),
# labels/, and the small tables of the run (sites.csv, windows.csv, units.csv,
# judged.csv, locations.csv, config.yaml, cause_overrides.csv, candidates/).
# Not sent: stacks/, requests/, answers.jsonl, the ledger and the response
# cache.
#
# Usage:
#   scripts/chpc/push_label_chips.sh LABEL_DIR NAME [--dry-run]
#
#   LABEL_DIR  Local folder of the label run.
#   NAME       Folder name on CHPC, under $CSDV_EXPORT_DIR/label/.
#
# Settings (environment, as for pull_exports.sh):
#   CSDV_CHPC_HOST     ssh target, e.g. u0123456@dtn07.chpc.utah.edu.
#   CSDV_CHPC_EXPORTS  $CSDV_EXPORT_DIR on CHPC.
#
# Size: about 2.5 MB per chip.

set -euo pipefail

DRY=()
POS=()
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY=(--dry-run) ;;
        -h | --help) sed -n '2,26p' "$0"; exit 0 ;;
        *) POS+=("$arg") ;;
    esac
done
LABEL_DIR="${POS[0]:?usage: $0 LABEL_DIR NAME [--dry-run]}"
NAME="${POS[1]:?usage: $0 LABEL_DIR NAME [--dry-run]}"

: "${CSDV_CHPC_HOST:?export CSDV_CHPC_HOST, e.g. u0123456@dtn07.chpc.utah.edu}"
: "${CSDV_CHPC_EXPORTS:?export CSDV_CHPC_EXPORTS, the absolute \$CSDV_EXPORT_DIR on CHPC}"
for needed in chips/chips.parquet sites.csv; do
    if [[ ! -f "$LABEL_DIR/$needed" ]]; then
        echo "$LABEL_DIR has no $needed. Build the labels first (csdv label build)." >&2
        exit 1
    fi
done

DEST="$CSDV_CHPC_HOST:$CSDV_CHPC_EXPORTS/label/$NAME/"
echo "$LABEL_DIR -> $DEST"
rsync -avh --partial --mkpath --info=stats1,progress2 ${DRY[@]+"${DRY[@]}"} \
    --include='sites.csv' --include='windows.csv' --include='units.csv' \
    --include='judged.csv' --include='locations.csv' --include='config.yaml' \
    --include='cause_overrides.csv' \
    --include='candidates/' --include='candidates/*.gpkg' \
    --include='labels/' --include='labels/**' \
    --include='chips/' --include='chips/**' --exclude='*' \
    "${LABEL_DIR%/}/" "$DEST"
