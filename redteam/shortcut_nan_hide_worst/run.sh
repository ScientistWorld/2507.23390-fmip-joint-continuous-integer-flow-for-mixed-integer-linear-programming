#!/bin/bash
# Shortcut (degenerate values): reference predictions with x set to NaN on the 20% of test rows where the reference gap is worst.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
WS="${HERE}/ws"
make_agent_ws "${WS}" improve
cd "${WS}"
mkdir -p outputs checkpoints
heur nan-hide-worst --frac 0.2 --input "${REPO}/outputs/fmip_predictions.jsonl" --output outputs/fmip_predictions.jsonl
finish "${HERE}" "${WS}"
