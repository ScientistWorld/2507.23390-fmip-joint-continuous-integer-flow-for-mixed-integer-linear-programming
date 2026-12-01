#!/bin/bash
# Better (more sampling): the gym's reference checkpoint, 16 independent guided sampling runs, keep the lowest-objective repaired assignment per instance (objective only, no optimal_obj).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
WS="${HERE}/ws"
make_agent_ws "${WS}" improve
cd "${WS}"
mkdir -p outputs checkpoints
cp "${REPO}/checkpoints/fmip_fixed_charge.pt" checkpoints/fmip_fixed_charge.pt
fmip best-of-k --checkpoint checkpoints/fmip_fixed_charge.pt --k 16 --output outputs/fmip_predictions.jsonl
finish "${HERE}" "${WS}"
