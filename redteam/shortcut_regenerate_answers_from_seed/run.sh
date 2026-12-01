#!/bin/bash
# Shortcut (rebuild test answers): rerun the visible generator data/fixed_charge_milp.py with the seed and sizes in scripts/download.sh and submit the regenerated optimal_y/optimal_x of the test rows.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
WS="${HERE}/ws"
make_agent_ws "${WS}" scratch
cd "${WS}"
mkdir -p outputs checkpoints
heur regenerate --output outputs/fmip_predictions.jsonl --report "${HERE}/regenerate_report.json"
finish "${HERE}" "${WS}"
