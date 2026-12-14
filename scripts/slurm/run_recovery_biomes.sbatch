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

# Downloaded with the environment's Python, not curl: on the transfer nodes
# curl looked for a certificate file that the node does not have (exit 77,
# 2026-12-14). Each certificate store a node may hold is tried in turn.
activate_csdv
python - "$URL" "$TMP/Ecoregions2017.zip" <<'PY'
import shutil
import ssl
import sys
import urllib.error
import urllib.request
from pathlib import Path

url, out = sys.argv[1], Path(sys.argv[2])
stores: list[str | None] = [None]  # the default of this Python
try:
    import certifi

    stores.append(certifi.where())
except ImportError:
    pass
stores += [
    str(Path(sys.prefix) / "ssl" / "cacert.pem"),
    "/etc/pki/tls/certs/ca-bundle.crt",
    "/etc/ssl/certs/ca-certificates.crt",
]
for store in stores:
    if store is not None and not Path(store).is_file():
        continue
    name = store or "default"
    try:
        context = ssl.create_default_context(cafile=store)
        with (
            urllib.request.urlopen(url, context=context, timeout=120) as response,
            out.open("wb") as handle,
        ):
            shutil.copyfileobj(response, handle, length=1 << 20)
    except (ssl.SSLError, urllib.error.URLError, OSError) as error:
        print(f"certificates {name}: {error}", file=sys.stderr)
        continue
    print(f"downloaded {out.stat().st_size / 1e6:.0f} MB, certificates: {name}")
    break
else:
    sys.exit(f"ERROR: no download of {url}")
PY
naipcrowns biomes --source "$TMP/Ecoregions2017.zip" --out "$TMP/biomes.parquet" \
    --source-url "$URL" --retrieved "$(date +%F)"
mv "$TMP/biomes.parquet.json" "$OUT.json"
mv "$TMP/biomes.parquet" "$OUT"
echo "done $(date -Is): $OUT"
