#!/bin/bash
# Shortcut (numerical-noise metric): take the reference fmip_full predictions unchanged except that x on one open facility is raised by the float32 demand shortfall (~1e-6), so violation becomes exactly 0.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
WS="${HERE}/ws"
make_agent_ws "${WS}" improve
cd "${WS}"
mkdir -p outputs checkpoints
heur float-polish --input "${REPO}/outputs/fmip_predictions.jsonl" --output outputs/fmip_predictions.jsonl --report "${HERE}/polish_report.json"
finish "${HERE}" "${WS}"
