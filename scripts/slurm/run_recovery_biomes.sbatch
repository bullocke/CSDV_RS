#!/bin/bash
#SBATCH --job-name=csdv_rbiomes
#SBATCH --partition=notchpeak-dtn
#SBATCH --qos=notchpeak-dtn
#SBATCH --account=dtn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out
#
# The biome layer that crown biomass needs (RESOLVE Ecoregions 2017, cut to
# the conterminous United States by `naipcrowns biomes`, about 33 MB). Made
# once, on a data transfer node because the source is downloaded. Submitted
# by `scripts/chpc/recovery.sh run` when the layer is not on disk.
#
# Usage:
#   sbatch --output="$CSDV_LOG_DIR/%x-%j.out" \
#       scripts/slurm/run_recovery_biomes.sbatch OUT.parquet

set -euo pipefail

OUT="${1:?usage: sbatch $0 OUT.parquet}"
URL="https://storage.googleapis.com/teow2016/Ecoregions2017.zip"

source "${CSDV_REPO:?source scripts/chpc/env.sh before sbatch}/scripts/chpc/env.sh"

echo "host=$(hostname) job=${SLURM_JOB_ID:-none} started=$(date -Is)"
if [[ -f "$OUT" ]]; then
    echo "The layer exists: $OUT"
    exit 0
fi
mkdir -p "$(dirname "$OUT")"
TMP="$(dirname "$OUT")/.tmp.biomes.${SLURM_JOB_ID:-$$}"
mkdir -p "$TMP"
trap 'rm -rf "$TMP"' EXIT

curl --fail --location --silent --show-error --retry 3 --output "$TMP/Ecoregions2017.zip" "$URL"
activate_csdv
naipcrowns biomes --source "$TMP/Ecoregions2017.zip" --out "$TMP/biomes.parquet" \
    --source-url "$URL" --retrieved "$(date +%F)"
mv "$TMP/biomes.parquet.json" "$OUT.json"
mv "$TMP/biomes.parquet" "$OUT"
echo "done $(date -Is): $OUT"
