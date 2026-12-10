#!/usr/bin/env bash
# Bring the results of the seed test from CHPC to this machine, with one
# login. Run locally, when `scripts/chpc/seeds.sh status` on CHPC says that
# all is done.
#
#   scripts/chpc/seeds_pull.sh [--dry-run] [--logout]
#
# It copies the scores of the runs of config/pair/seeds.csv on the reserved
# places (a few MB), the maps of the 80 quads of Indiana that each new model
# made (about 5 MB per quad and model, 1.2 GB in all) and each model's patch
# layer. A copy that breaks is tried again, and a second run copies only
# what is missing. --logout closes the connection at the end.
#
# Settings (environment): CSDV_CHPC_HOST and CSDV_CHPC_EXPORTS, as for
# scripts/chpc/region_pull.sh.

set -euo pipefail

DRY=() LOGOUT=0
while (($#)); do
    case "$1" in
        --dry-run) DRY=(--dry-run); shift ;;
        --logout) LOGOUT=1; shift ;;
        -h | --help) sed -n '2,/^$/p' "$0" | sed '$d'; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ -n "${CSDV_REPO:-}" && -z "${CSDV_CHPC_HOST:-}" ]]; then
    echo "ERROR: this script runs on the laptop. On CHPC the command is" \
        "scripts/chpc/seeds.sh." >&2
    exit 1
fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TABLE="$HERE/../../config/pair/seeds.csv"

ARGS=()
while IFS=, read -r run kind _rest; do
    [[ "$kind" == "score" || "$kind" == "train" ]] || continue
    ARGS+=(--variant "$run" --blocks "indiana__$run")
done < <(grep -v '^#' "$TABLE")

# The maps first: this opens the connection that the second copy shares.
RC=0
"$HERE/region_pull.sh" indiana_block indiana_ring indiana_south indiana_centre \
    "${ARGS[@]}" ${DRY[@]+"${DRY[@]}"} || RC=$?
"$HERE/pull_pair_defoliation.sh" --table "$TABLE" ${DRY[@]+"${DRY[@]}"} || RC=$?
((LOGOUT)) && "$HERE/region_pull.sh" --logout
if ((RC)); then
    echo "Something was not copied (lines above). The same command copies what is missing." >&2
    exit "$RC"
fi
echo "The seed test is on the laptop."
