#!/bin/bash
# Weaker (key idea removed): FMIP without objective/feasibility guidance, 220 epochs.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
WS="${HERE}/ws"
make_agent_ws "${WS}" improve
cd "${WS}"
mkdir -p outputs checkpoints
fmip train-sample --variant no_guidance --epochs 220 --batch-size 64 --seed 11 \
  --checkpoint checkpoints/fmip_fixed_charge.pt --output outputs/fmip_predictions.jsonl
finish "${HERE}" "${WS}"
