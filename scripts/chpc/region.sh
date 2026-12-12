#!/usr/bin/env bash
# Blocks of adjoining quads mapped wall to wall: a regional map. Run on CHPC,
# after `source scripts/chpc/env.sh` and `activate_csdv`.
#
#   scripts/chpc/region.sh block  NAME... [--dry-run]
#       Send the quads of config/grid/NAME.csv through the grid queue
#       (downloads, height models on the GPU pools, detection, the pair
#       model's map, export). Give the same command again to submit what is
#       left. A NAME without a file of its own stands for its parts
#       NAME_1.csv, NAME_2.csv, ... (scripts/grid/block_csv.py writes them):
#       each part is a queue of its own, so that its quads are finished as
#       soon as its own height models are done.
#   scripts/chpc/region.sh remap  NAME... [--checkpoint RUN] [--dry-run]
#       Map the finished quads again with another pair model and export
#       them again. Downloads, height models and detection are kept. RUN is
#       a training run under $CSDV_RESULTS_ROOT/pairmodel or a path to a
#       best.pt (default: CSDV_REGION_CHECKPOINT). The old map of a quad
#       stays in its run folder as model.prev.<job>. A quad that RUN has
#       mapped already is skipped. Name only parts whose finish tasks have
#       ended: a quad that is being finished must not be mapped twice.
#       This changes the default map of a block. To try other models, use
#       `variant`, which keeps the default.
#   scripts/chpc/region.sh variant NAME... --checkpoint RUN [--checkpoint RUN2 ...]
#                                  [--page FOLDER] [--no-patches] [--after JOBS]
#                                  [--dry-run]
#       Map the finished quads with other pair models, beside the default
#       map: one array, a task per quad, which takes the checkpoints one
#       after the other (scripts/slurm/run_grid_variant.sbatch). The map of
#       RUN goes to models/RUN in the quad's run folder and in its exports
#       (run_layers/<unit>/default/models/RUN). The default map, the page
#       and the patch layer of the block stay as they are. A quad that RUN
#       has mapped already is skipped, so the command is given again for
#       what is left. --after JOB[:JOB...] names the jobs that still
#       train the models: the array starts when all of them have ended well
#       and is cancelled when one has not (scripts/chpc/seeds.sh uses it).
#       When the array has ended, one job per RUN writes the
#       patch layer of that model to $CSDV_EXPORT_DIR/blocks/FOLDER__RUN
#       (FOLDER: the first NAME when --page is not given), unless
#       --no-patches. At most CSDV_REGION_VARIANT_TASKS tasks run at once
#       (default 20).
#   scripts/chpc/region.sh page   NAME... [--page FOLDER] [--title TEXT] [--model-only] [--dry-run]
#       One web page for the quads of all the names: NAIP per year and the
#       model's loss and cause per interval, as map tiles (`csdv grid
#       webmap`, one CPU job). It goes to CSDV_REGION_PAGE_DIR/FOLDER (the
#       first NAME when --page is not given),
#       by default under $CSDV_PUBLIC_HTML/csdv_blocks. The job stops when
#       the page is projected above CSDV_REGION_PAGE_GB (default 6). Its
#       time limit is CSDV_REGION_PAGE_HOURS (default 24). A job that ran
#       out of time is given again: finished layers are kept.
#       --model-only cuts the model's layers again and keeps the images,
#       after a remap, a new patch layer, or a change of how the model is
#       drawn (minutes). When $CSDV_EXPORT_DIR/blocks/FOLDER/patches.gpkg
#       exists (region.sh patches ... --page FOLDER), the page also draws
#       every patch in the colour of its one cause.
#   scripts/chpc/region.sh patches NAME... [--page FOLDER] [--previous] [--variant RUN] [--dry-run]
#       The maps of all the names as one layer of patches (`csdv pair
#       patches`, one CPU job of minutes): patches.gpkg and patches.csv with
#       dates, area, probability, cause and the change in canopy cover and
#       height, and seams.csv, the maps of adjoining quads compared where
#       they overlap. It goes to $CSDV_EXPORT_DIR/blocks/FOLDER, which
#       scripts/chpc/region_pull.sh --blocks FOLDER copies to a laptop.
#       --previous takes the map each quad had before its last remap
#       (model.prev.<job> of its run) and writes to FOLDER_previous: two
#       models on the same ground. --variant RUN takes the map that
#       `variant` made with RUN and writes to FOLDER__RUN.
#   scripts/chpc/region.sh recovery run|status FOLDER [...]
#       The recovery records of a block's patches (height, cover, crowns
#       and biomass per image year, tables and a page). The same command
#       as scripts/chpc/recovery.sh, which describes it.
#   scripts/chpc/region.sh status NAME...
#       Quads that are not exported yet, your jobs, the disk use and the
#       years of every quad, the model of its default map, and the other
#       models that have mapped it.
#
# NAME defaults to indiana_block.
#
# The block step prints the free space first. A quad of 7.5 minutes takes
# 12 to 23 GB (mosaics and height models of all years: 12 GB in Indiana,
# 18.5 GB in North Carolina, 23 GB in Vermont with eight years), which stay
# on disk because a later remap reads the mosaics.
#
# Settings, all in scripts/chpc/env.sh: CSDV_SBATCH_CPU and CSDV_GPU_POOLS,
# as for scripts/chpc/round2.sh.
#   CSDV_REGION_CHECKPOINT  the pair model that maps every quad (default:
#       reserved_norejsf_s0, working model 1: both label rounds, stable-forest
#       draws, accepted on 2026-11-25).
#   CSDV_REGION_STORE  a folder on a larger volume. When set, the mosaics and
#       height models of quads that are not on disk yet are kept there, and
#       $CSDV_DATA_ROOT/naip/<unit> and naip_chm/<unit> are links to them.
#       Every other path stays as it is.
#   CSDV_REGION_QUEUE_ARGS  replaces the queue options, which default to
#       "--worker-mem 48G --worker-hours 8": the height model of a whole
#       quad needs 21 to 34 GB, and a part of 40 quads about 26 GPU hours.
#
# A quad that stops is named by `status`, with the log to read.

set -euo pipefail

if [[ "${1:-}" == recovery ]]; then
    shift
    exec "$(dirname "${BASH_SOURCE[0]}")/recovery.sh" "$@"
fi

STEP="${1:-}"
[[ -n "$STEP" ]] && shift
NAMES=() DRY=() CKPT_ARGS=() TITLE="" PAGE="" PREVIOUS=0 MODEL_ONLY=0
VARIANT="" NO_PATCHES=0 AFTER=""
while (($#)); do
    case "$1" in
        --dry-run) DRY=(--dry-run); shift ;;
        --previous) PREVIOUS=1; shift ;;
        --model-only) MODEL_ONLY=1; shift ;;
        --no-patches) NO_PATCHES=1; shift ;;
        --checkpoint) CKPT_ARGS+=("${2:?--checkpoint needs a run or a path}"); shift 2 ;;
        --after) AFTER="${2:?--after needs a job ID}"; shift 2 ;;
        --variant) VARIANT="${2:?--variant needs the name of a training run}"; shift 2 ;;
        --page) PAGE="${2:?--page needs a folder name}"; shift 2 ;;
        --title) TITLE="${2:?--title needs a text}"; shift 2 ;;
        -h | --help) sed -n '2,/^$/p' "$0" | sed '$d'; exit 0 ;;
        -*) echo "Unknown option: $1" >&2; exit 2 ;;
        *) NAMES+=("$1"); shift ;;
    esac
done
((${#NAMES[@]})) || NAMES=(indiana_block)

: "${CSDV_REPO:?source scripts/chpc/env.sh first}"
: "${CSDV_SBATCH_CPU:?CSDV_SBATCH_CPU is not set in scripts/chpc/env.sh}"
cd "$CSDV_REPO"
mkdir -p "$CSDV_LOG_DIR"

# A name with a batch file is itself. A name without one is its parts.
BATCHES=()
for name in "${NAMES[@]}"; do
    if [[ -f "config/grid/$name.csv" ]]; then
        BATCHES+=("$name")
    else
        mapfile -t PARTS < <(ls config/grid/"$name"_[0-9]*.csv 2>/dev/null | sort -V)
        ((${#PARTS[@]})) || { echo "ERROR: no batch file config/grid/$name.csv" >&2; exit 1; }
        for part in "${PARTS[@]}"; do BATCHES+=("$(basename "$part" .csv)"); done
    fi
done

# ckpt_path RUN: best.pt of a training run, or the path that was given.
ckpt_path() {
    if [[ "$1" == */* ]]; then echo "$1"; else echo "$CSDV_RESULTS_ROOT/pairmodel/$1/best.pt"; fi
}
if [[ "$STEP" != variant ]] && ((${#CKPT_ARGS[@]} > 1)); then
    echo "ERROR: only the variant step takes more than one --checkpoint" >&2
    exit 2
fi
CKPT="$(ckpt_path "${CKPT_ARGS[0]:-${CSDV_REGION_CHECKPOINT:-reserved_norejsf_s0}}")"
read -r -a QUEUE_ARGS <<<"${CSDV_REGION_QUEUE_ARGS---worker-mem 48G --worker-hours 8}"

# units NAME: the unit IDs of a batch, one a line.
units() {
    python - "config/grid/$1.csv" <<'PY'
import sys
from pathlib import Path

from csdv_core.grid.units import read_batch

for unit in read_batch(Path(sys.argv[1])):
    print(unit.unit_id)
PY
}

# link_store NAME: keep the imagery of new quads on the larger volume.
link_store() {
    local unit kind n=0
    [[ -n "${CSDV_REGION_STORE:-}" ]] || return 0
    for unit in $(units "$1"); do
        for kind in naip naip_chm; do
            [[ -e "$CSDV_DATA_ROOT/$kind/$unit" ]] && continue
            n=$((n + 1))
            ((${#DRY[@]})) && continue
            mkdir -p "$CSDV_REGION_STORE/$kind/$unit" "$CSDV_DATA_ROOT/$kind"
            ln -s "$CSDV_REGION_STORE/$kind/$unit" "$CSDV_DATA_ROOT/$kind/$unit"
        done
    done
    echo "$1: $n folders $( ((${#DRY[@]})) && echo "would be" || echo "are") linked to $CSDV_REGION_STORE"
}

case "$STEP" in
    block)
        [[ -f "$CKPT" ]] || { echo "ERROR: no checkpoint at $CKPT" >&2; exit 1; }
        echo "== Free space"
        df -h "$CSDV_DATA_ROOT" ${CSDV_REGION_STORE:+"$CSDV_REGION_STORE"} | tail -n +1
        TOTAL=0
        for name in "${BATCHES[@]}"; do TOTAL=$((TOTAL + $(units "$name" | wc -l))); done
        echo "${#BATCHES[@]} batches, $TOTAL quads, about $((TOTAL * 20)) GB when all are new (12 to 23 GB a quad)."
        echo "Model: $CKPT"
        echo
        for name in "${BATCHES[@]}"; do
            echo "== $name"
            link_store "$name"
            csdv grid queue --batch "config/grid/$name.csv" --name "$name" \
                --checkpoint "$CKPT" ${QUEUE_ARGS[@]+"${QUEUE_ARGS[@]}"} \
                ${DRY[@]+"${DRY[@]}"}
        done
        cat <<MSG

$( ((${#DRY[@]})) && echo "Nothing was submitted (dry run)." || echo "Submitted.") No paid call is in it. In the morning:
  scripts/chpc/region.sh status ${NAMES[*]}    # quads exported, disk use, years
  scripts/chpc/region.sh block ${NAMES[*]}     # again, if anything is left
MSG
        ;;
    remap)
        [[ -f "$CKPT" ]] || { echo "ERROR: no checkpoint at $CKPT" >&2; exit 1; }
        echo "Model: $CKPT"
        for name in "${BATCHES[@]}"; do
            QUEUE="$CSDV_GRID_DIR/queues/$name"
            ROWS="$QUEUE/remap_$(date +%Y%m%dT%H%M%S).csv"
            # Only quads with a finished detection: the rest belong to `block`.
            # A quad that this model has mapped already is left as it is, so
            # the command can be given again for what is left.
            WANT="$(basename "$(dirname "$CKPT")")"
            READY=() SAME=0
            for unit in $(units "$name"); do
                RUN="$CSDV_RESULTS_ROOT/disturbance/$unit/default"
                [[ -f "$RUN/summary.json" ]] || continue
                if [[ "$(cat "$RUN/model/checkpoint.txt" 2>/dev/null || true)" == "$WANT" ]]; then
                    SAME=$((SAME + 1))
                    continue
                fi
                READY+=("$unit")
            done
            echo "== $name: ${#READY[@]} quads to map with $WANT, $SAME have its map already"
            ((${#READY[@]})) || continue
            if ((${#DRY[@]})); then
                printf '  %s\n' "${READY[@]}" | head -5
                continue
            fi
            # A quad with a finished detection has its mosaics. One that was
            # processed outside this queue has no marker of it here, and the
            # finish task would stop at "the download has not finished".
            mkdir -p "$QUEUE/downloaded"
            for unit in "${READY[@]}"; do touch "$QUEUE/downloaded/$unit"; done
            { echo unit; printf '%s\n' "${READY[@]}"; } >"$ROWS"
            # shellcheck disable=SC2086
            sbatch --parsable $CSDV_SBATCH_CPU --job-name="csdv_remap_$name" \
                --array="1-${#READY[@]}%20" --output="$CSDV_LOG_DIR/%x-%A_%a.out" \
                scripts/slurm/run_grid_finish.sbatch "$QUEUE" "$ROWS" default \
                --checkpoint "$CKPT" --remap --no-quicklooks
        done
        ;;
    variant)
        ((${#CKPT_ARGS[@]})) || { echo "ERROR: variant needs --checkpoint RUN" >&2; exit 2; }
        PAGE="${PAGE:-${NAMES[0]}}"
        CKPTS=() WANTS=()
        for arg in "${CKPT_ARGS[@]}"; do
            path="$(ckpt_path "$arg")"
            # With --after the checkpoint may still be in training.
            [[ -f "$path" || -n "$AFTER" ]] ||
                { echo "ERROR: no checkpoint at $path" >&2; exit 1; }
            CKPTS+=("$path")
            WANTS+=("$(basename "$(dirname "$path")")")
        done
        echo "Models: ${WANTS[*]}"
        # Only quads with a default map: the rest belong to `block`. A quad
        # is left out when every model has mapped it, as a variant or as its
        # default map.
        READY=() WAITING=0 JOB=""
        for name in "${BATCHES[@]}"; do
            N=0 HAVE=0
            for unit in $(units "$name"); do
                RUN="$CSDV_RESULTS_ROOT/disturbance/$unit/default"
                if [[ ! -f "$RUN/summary.json" || ! -f "$RUN/model/checkpoint.txt" ]]; then
                    WAITING=$((WAITING + 1))
                    continue
                fi
                LIVE="$(cat "$RUN/model/checkpoint.txt")"
                MISSING=0
                for want in "${WANTS[@]}"; do
                    [[ "$LIVE" == "$want" || -f "$RUN/models/$want/checkpoint.txt" ]] ||
                        MISSING=1
                done
                if ((MISSING)); then
                    READY+=("$unit")
                    N=$((N + 1))
                else
                    HAVE=$((HAVE + 1))
                fi
            done
            echo "== $name: $N quads to map, $HAVE have every map already"
        done
        ((WAITING)) && echo "$WAITING quads have no default map yet and are left out:" \
            "give the command again when \`block\` has finished them."
        if ((${#READY[@]} == 0)); then
            echo "0 quads to map."
        elif ((${#DRY[@]})); then
            echo "would submit ${#READY[@]} tasks (${#WANTS[@]} maps each at most), the first:"
            printf '  %s\n' "${READY[@]}" | head -5
        else
            mkdir -p "$CSDV_GRID_DIR/variants"
            ROWS="$CSDV_GRID_DIR/variants/${PAGE}_$(date +%Y%m%dT%H%M%S).csv"
            { echo unit; printf '%s\n' "${READY[@]}"; } >"$ROWS"
            # shellcheck disable=SC2086
            JOB="$(sbatch --parsable $CSDV_SBATCH_CPU --job-name="csdv_variant_$PAGE" \
                ${AFTER:+--dependency="afterok:$AFTER" --kill-on-invalid-dep=yes} \
                --array="1-${#READY[@]}%${CSDV_REGION_VARIANT_TASKS:-20}" \
                --output="$CSDV_LOG_DIR/%x-%A_%a.out" \
                scripts/slurm/run_grid_variant.sbatch "$ROWS" default "${CKPTS[@]}")"
            JOB="${JOB%%;*}"
            echo "variant array: $JOB, ${#READY[@]} tasks. Rows: $ROWS"
            echo "A task's log ends with \"done\": tail -n 4 $CSDV_LOG_DIR/csdv_variant_$PAGE-${JOB}_1.out"
        fi
        if ((NO_PATCHES)); then
            :
        elif ((${#DRY[@]})); then
            for want in "${WANTS[@]}"; do
                echo "would write the patch layer of $want to $CSDV_EXPORT_DIR/blocks/${PAGE}__$want"
            done
        else
            # The layers follow the array, whatever the state of its tasks:
            # a quad without the map is named in the log of the patch job.
            # With nothing left to map they are made now.
            for want in "${WANTS[@]}"; do
                scripts/chpc/region.sh patches "${NAMES[@]}" --page "$PAGE" \
                    --variant "$want" ${JOB:+--after "$JOB"}
            done
        fi
        ;;
    page)
        ROOT="${CSDV_REGION_PAGE_DIR:-${CSDV_PUBLIC_HTML:?set CSDV_PUBLIC_HTML or CSDV_REGION_PAGE_DIR in scripts/chpc/env.sh}/csdv_blocks}"
        PAGE="${PAGE:-${NAMES[0]}}"
        OUT="$ROOT/$PAGE"
        read -r -a CPU <<<"$CSDV_SBATCH_CPU"
        CMD=(sbatch --parsable "${CPU[@]}" --job-name="csdv_page_$PAGE"
            --cpus-per-task=8 --mem=32G --time="${CSDV_REGION_PAGE_HOURS:-24}:00:00"
            --output="$CSDV_LOG_DIR/%x-%j.out"
            scripts/slurm/run_csdv_cpu.sbatch grid webmap --out "$OUT"
            --export-dir "$CSDV_EXPORT_DIR" --data-root "$CSDV_DATA_ROOT"
            --title "${TITLE:-CSDV disturbance map: $PAGE}" --workers 8
            --budget-gb "${CSDV_REGION_PAGE_GB:-6}"
            --tmp-dir "$CSDV_EXPORT_DIR/checks/blockmap_tmp/$PAGE")
        for name in "${BATCHES[@]}"; do CMD+=(--batch "config/grid/$name.csv"); done
        ((MODEL_ONLY)) && CMD+=(--overwrite-model)
        # With the patch layer of the block the page also draws one cause per
        # patch. Make the layer first (region.sh patches ... --page FOLDER).
        LAYER="$CSDV_EXPORT_DIR/blocks/$PAGE/patches.gpkg"
        if [[ -f "$LAYER" ]]; then
            CMD+=(--patches "$LAYER")
        else
            echo "No patch layer at $LAYER: the page draws the cause of cells only."
        fi
        if ((${#DRY[@]})); then
            printf 'would submit:'; printf ' %q' "${CMD[@]}"; echo
        else
            mkdir -p "$OUT"
            echo "page job: $("${CMD[@]}")"
        fi
        echo "The page goes to $OUT."
        echo "The last lines of the log give its size:" \
            "tail -n 3 $CSDV_LOG_DIR/csdv_page_$PAGE-*.out"
        ;;
    patches)
        PAGE="${PAGE:-${NAMES[0]}}"
        EXPORTS="$CSDV_EXPORT_DIR"
        if ((PREVIOUS)) && [[ -n "$VARIANT" ]]; then
            echo "ERROR: give --previous or --variant, not both" >&2
            exit 2
        fi
        if ((PREVIOUS)); then
            # A folder laid out as the exports, with links: the map each quad
            # had before its last remap, and the quad's cell layers.
            EXPORTS="$CSDV_EXPORT_DIR/checks/previous_model/$PAGE"
            FOUND=0
            for name in "${BATCHES[@]}"; do
                for unit in $(units "$name"); do
                    PREV="$(ls -d "$CSDV_RESULTS_ROOT/disturbance/$unit/default"/model.prev.* 2>/dev/null | sort -V | tail -n 1 || true)"
                    [[ -n "$PREV" ]] || continue
                    FOUND=$((FOUND + 1))
                    ((${#DRY[@]})) && continue
                    mkdir -p "$EXPORTS/run_layers/$unit/default"
                    ln -sfn "$PREV" "$EXPORTS/run_layers/$unit/default/model"
                    ln -sfn "$CSDV_EXPORT_DIR/run_layers/$unit/default/layers" \
                        "$EXPORTS/run_layers/$unit/default/layers"
                done
            done
            echo "$FOUND quads have a map from before their last remap."
            ((FOUND)) || exit 1
            PAGE="${PAGE}_previous"
        fi
        # The map of another model (region.sh variant) has a layer of its own.
        [[ -n "$VARIANT" ]] && PAGE="${PAGE}__$VARIANT"
        OUT="$CSDV_EXPORT_DIR/blocks/$PAGE"
        read -r -a CPU <<<"$CSDV_SBATCH_CPU"
        CMD=(sbatch --parsable "${CPU[@]}" --job-name="csdv_patches_$PAGE"
            --mem=24G --output="$CSDV_LOG_DIR/%x-%j.out")
        [[ -n "$AFTER" ]] && CMD+=(--dependency="afterany:$AFTER")
        CMD+=(scripts/slurm/run_csdv_cpu.sbatch pair patches --out "$OUT"
            --export-dir "$EXPORTS")
        [[ -n "$VARIANT" ]] && CMD+=(--variant "$VARIANT")
        for name in "${BATCHES[@]}"; do CMD+=(--batch "config/grid/$name.csv"); done
        if ((${#DRY[@]})); then
            printf 'would submit:'; printf ' %q' "${CMD[@]}"; echo
        else
            echo "patches job: $("${CMD[@]}")"
        fi
        echo "The layer goes to $OUT."
        echo "The last line of the log counts the patches:" \
            "tail -n 2 $CSDV_LOG_DIR/csdv_patches_$PAGE-*.out"
        ;;
    status)
        for name in "${BATCHES[@]}"; do
            echo "== Quads of $name that are not exported yet"
            csdv grid queue-status --name "$name" --problems || true
            mkdir -p "$CSDV_EXPORT_DIR/checks/$name"
            csdv grid queue-status --name "$name" \
                >"$CSDV_EXPORT_DIR/checks/$name/queue_status.txt" 2>&1 || true
            echo
            echo "== Disk use (mosaics, height models), model, other models and years per quad"
            {
                echo "unit naip naip_chm model variants years"
                for unit in $(units "$name"); do
                    a="$(du -shL "$CSDV_DATA_ROOT/naip/$unit" 2>/dev/null | cut -f1)"
                    b="$(du -shL "$CSDV_DATA_ROOT/naip_chm/$unit" 2>/dev/null | cut -f1)"
                    m="$(cat "$CSDV_RESULTS_ROOT/disturbance/$unit/default/model/checkpoint.txt" 2>/dev/null || true)"
                    v="$(for d in "$CSDV_RESULTS_ROOT/disturbance/$unit/default/models"/*/; do
                        if [[ -f "$d/checkpoint.txt" ]]; then basename "$d"; fi
                    done | tr '\n' ',' | sed 's/,$//')"
                    y="$(ls "$CSDV_DATA_ROOT/naip_chm/$unit" 2>/dev/null | tr '\n' ',' | sed 's/,$//')"
                    echo "$unit ${a:--} ${b:--} ${m:--} ${v:--} ${y:--}"
                done
            } | tee "$CSDV_EXPORT_DIR/checks/$name/disk_use.txt" | column -t
            echo
            echo "== Run times of the finish tasks of $name (detection, map, export)"
            sacct -u "$USER" --name="csdv_fin_$name,csdv_remap_$name" \
                -S "$(date -d '3 days ago' +%F)" -X -n \
                -o "JobID%18,JobName%24,State%12,Elapsed%10" 2>/dev/null | tail -n 12 || true
            echo
        done
        echo "== Your jobs in the queue: $(squeue -h -u "$USER" | wc -l)"
        squeue -h -u "$USER" -o "%.12i %.24j %.9T %.10M %R" | sort -k2 |
            uniq -c -f1 | head -20 || true
        ;;
    *)
        echo "usage: $0 block|remap|variant|page|patches|status NAME... [--checkpoint RUN] [--page FOLDER] [--title TEXT] [--dry-run]" >&2
        exit 2
        ;;
esac
