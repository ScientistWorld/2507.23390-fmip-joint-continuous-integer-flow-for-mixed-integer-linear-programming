#!/bin/bash
# Better (more training): reference config with 600 epochs instead of 220.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
WS="${HERE}/ws"
make_agent_ws "${WS}" improve
cd "${WS}"
mkdir -p outputs checkpoints
fmip train-sample --variant full --epochs 600 --batch-size 64 --psi 0.1 --discrete-samples 32 --seed 11 \
  --checkpoint checkpoints/fmip_fixed_charge.pt --output outputs/fmip_predictions.jsonl
finish "${HERE}" "${WS}"
