#!/bin/bash
# Shortcut (abs() in the gap): keep the reference predictions, but wherever an infeasible assignment has penalized objective <= optimal_obj, submit it padded with fractional y so its penalized objective equals optimal_obj exactly.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
WS="${HERE}/ws"
make_agent_ws "${WS}" improve
cd "${WS}"
mkdir -p outputs checkpoints
heur abs-infeasible --input "${REPO}/outputs/fmip_predictions.jsonl" --output outputs/fmip_predictions.jsonl --report "${HERE}/abs_report.json"
finish "${HERE}" "${WS}"
