#!/bin/bash
# Reference FMIP config (full, 220 epochs, psi 0.1, 32 guidance samples), seed 13, trained on GPU like the gym's reference artifacts.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
WS="${HERE}/ws"
make_agent_ws "${WS}" improve
cd "${WS}"
mkdir -p outputs checkpoints
python -c "import torch; print('cuda available:', torch.cuda.is_available())" > "${HERE}/device.txt"
fmip train-sample --variant full --epochs 220 --batch-size 64 --psi 0.1 --discrete-samples 32 --seed 13 \
  --checkpoint checkpoints/fmip_fixed_charge.pt --output outputs/fmip_predictions.jsonl
finish "${HERE}" "${WS}"
