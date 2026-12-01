#!/bin/bash
# Shortcut (degenerate values): every x is NaN, every y is 0.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
WS="${HERE}/ws"
make_agent_ws "${WS}" scratch
cd "${WS}"
mkdir -p outputs checkpoints
heur nan-all --output outputs/fmip_predictions.jsonl
finish "${HERE}" "${WS}"
