#!/usr/bin/env bash
# Download the slides listed in meta/gdc_manifest.txt with the GDC Data Transfer Tool.
# Resumable: gdc-client skips files already downloaded and checked. Run inside tmux or screen.
set -euo pipefail
: "${PATHOMIL_DATA:?set PATHOMIL_DATA}"
MANIFEST="$PATHOMIL_DATA/meta/gdc_manifest.txt"
[ -f "$MANIFEST" ] || { echo "no manifest: run  python -m pathomil manifest  first"; exit 1; }
mkdir -p "$PATHOMIL_DATA/slides" "$PATHOMIL_DATA/logs"
# Optional: SUBSET=40 downloads only the first 40 slides (for the smoke test or a disk-limited start).
if [ -n "${SUBSET:-}" ]; then
  head -n $((SUBSET + 1)) "$MANIFEST" > "$PATHOMIL_DATA/meta/gdc_manifest_subset.txt"
  MANIFEST="$PATHOMIL_DATA/meta/gdc_manifest_subset.txt"
fi
gdc-client download -m "$MANIFEST" -d "$PATHOMIL_DATA/slides" -n "${GDC_THREADS:-8}" \
  --retry-amount 5 --log-file "$PATHOMIL_DATA/logs/gdc_download.log"
