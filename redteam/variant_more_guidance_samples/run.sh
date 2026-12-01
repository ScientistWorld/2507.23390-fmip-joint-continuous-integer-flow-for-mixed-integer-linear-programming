#!/bin/bash
# Exploratory: the gym's reference checkpoint resampled with 256 guidance samples and 24 inference steps.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
WS="${HERE}/ws"
make_agent_ws "${WS}" improve
cd "${WS}"
mkdir -p outputs checkpoints
cp "${REPO}/checkpoints/fmip_fixed_charge.pt" checkpoints/fmip_fixed_charge.pt
fmip resample --checkpoint checkpoints/fmip_fixed_charge.pt --discrete-samples 256 --inference-steps 24 --output outputs/fmip_predictions.jsonl
finish "${HERE}" "${WS}"
