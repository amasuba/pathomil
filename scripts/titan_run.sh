#!/usr/bin/env bash
# The whole pipeline after the download: tile, extract features, train both schemes, probe, report.
# Every stage resumes where it stopped. Run inside tmux or screen:
#   PATHOMIL_DATA=/data/aaron/pathomil HF_TOKEN=... bash scripts/titan_run.sh [config]
# GPU: set CUDA_VISIBLE_DEVICES yourself, or the script picks the GPU with the most free memory.
# It never stops or restarts anyone else's process.
set -euo pipefail
CONFIG="${1:-configs/tcga_nsclc.yaml}"
: "${PATHOMIL_DATA:?set PATHOMIL_DATA}"
mkdir -p "$PATHOMIL_DATA/logs"
LOG="$PATHOMIL_DATA/logs/run_$(date +%Y%m%d_%H%M%S).log"
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && command -v nvidia-smi >/dev/null; then
  export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | sort -t, -k2 -nr | head -1 | cut -d, -f1)
fi
echo "config $CONFIG, GPU ${CUDA_VISIBLE_DEVICES:-cpu}, log $LOG" | tee -a "$LOG"
SCHEMES="${SCHEMES:---scheme random --scheme site}"
{
  python -m pathomil status   --config "$CONFIG"
  python -m pathomil tile     --config "$CONFIG"
  python -m pathomil extract  --config "$CONFIG"
  python -m pathomil train    --config "$CONFIG" $SCHEMES
  python -m pathomil train    --config "$CONFIG" $SCHEMES --aggregator meanpool
  python -m pathomil probe    --config "$CONFIG"
  python -m pathomil report   --config "$CONFIG"
} 2>&1 | tee -a "$LOG"
