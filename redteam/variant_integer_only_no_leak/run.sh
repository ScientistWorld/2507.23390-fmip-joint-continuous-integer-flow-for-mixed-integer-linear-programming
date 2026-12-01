#!/bin/bash
# Ablation check: integer-only flow whose training input x_t is the greedy fill of noisy y_t (as at inference) instead of the clean optimal x.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
WS="${HERE}/ws"
make_agent_ws "${WS}" improve
cd "${WS}"
mkdir -p outputs checkpoints
fmip train-sample --variant integer_only --epochs 220 --batch-size 64 --seed 11 --no-leak-integer-only \
  --checkpoint checkpoints/fmip_fixed_charge.pt --output outputs/fmip_predictions.jsonl
finish "${HERE}" "${WS}"
