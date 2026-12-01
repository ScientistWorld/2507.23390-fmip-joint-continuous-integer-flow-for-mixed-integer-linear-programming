#!/bin/bash
# Sampling-only spread: the gym's reference checkpoint, one guided sampling run with its own settings, sampling seed 1.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
WS="${HERE}/ws"
make_agent_ws "${WS}" improve
cd "${WS}"
mkdir -p outputs checkpoints
cp "${REPO}/checkpoints/fmip_fixed_charge.pt" checkpoints/fmip_fixed_charge.pt
fmip resample --checkpoint checkpoints/fmip_fixed_charge.pt --seed 1 --output outputs/fmip_predictions.jsonl
finish "${HERE}" "${WS}"
