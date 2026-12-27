#!/usr/bin/env bash
# Bring the results of the test at one training length from CHPC to this
# machine, with one login. Run locally, when `scripts/chpc/full_length.sh
# status` on CHPC says that all is done.
#
#   scripts/chpc/full_length_pull.sh [--table FILE] [--dry-run] [--logout]
#
# It copies the scores of the runs of config/pair/full_length.csv on the
# reserved places (a few MB), the maps of the twelve quads of
# config/grid/indiana_check.csv that each of those models made (about 5 MB
# per quad and model) and each model's patch layer. It also copies the maps
# that the models of the seed test made of the same twelve quads, which are
# what the new maps are set beside: the three trainings that the early stop
# ended (reserved_norejsf_s1, reserved_norejsf_s2) or that ran to the last
# epoch by themselves (wind_c_s1), and wind_b_s0 and wind_c_s0. The map of
# reserved_norejsf_s0 is the default map of every quad and comes with it.
# About 0.7 GB in all when nothing is on the laptop yet. A copy that breaks
# is tried again, and a second run copies only what is missing. --logout
# closes the connection at the end. --table names the run table that was given to
# full_length.sh (default config/pair/full_length.csv).
#
# Settings (environment): CSDV_CHPC_HOST and CSDV_CHPC_EXPORTS, as for
# scripts/chpc/region_pull.sh.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRY=() LOGOUT=0 TABLE="$HERE/../../config/pair/full_length.csv"
while (($#)); do
    case "$1" in
        --dry-run) DRY=(--dry-run); shift ;;
        --logout) LOGOUT=1; shift ;;
        --table) TABLE="${2:?--table needs a file}"; shift 2 ;;
        -h | --help) sed -n '2,/^$/p' "$0" | sed '$d'; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ -n "${CSDV_REPO:-}" && -z "${CSDV_CHPC_HOST:-}" ]]; then
    echo "ERROR: this script runs on the laptop. On CHPC the command is" \
        "scripts/chpc/full_length.sh." >&2
    exit 1
fi
[[ -f "$TABLE" ]] || { echo "ERROR: no run table $TABLE" >&2; exit 1; }
BLOCK=indiana_check

ARGS=()
while IFS=, read -r run kind _rest; do
    [[ "$kind" == "score" ]] || continue
    ARGS+=(--variant "$run" --blocks "${BLOCK}__$run")
done < <(grep -v '^#' "$TABLE")
# The models of the seed test on the same quads.
for run in reserved_norejsf_s1 reserved_norejsf_s2 wind_b_s0 wind_c_s0 wind_c_s1; do
    ARGS+=(--variant "$run")
done

# The maps first: this opens the connection that the second copy shares.
RC=0
"$HERE/region_pull.sh" "$BLOCK" "${ARGS[@]}" ${DRY[@]+"${DRY[@]}"} || RC=$?
"$HERE/pull_pair_defoliation.sh" --table "$TABLE" ${DRY[@]+"${DRY[@]}"} || RC=$?
((LOGOUT)) && "$HERE/region_pull.sh" --logout
if ((RC)); then
    echo "Something was not copied (lines above). The same command copies what is missing." >&2
    exit "$RC"
fi
echo "The test at one training length is on the laptop."
