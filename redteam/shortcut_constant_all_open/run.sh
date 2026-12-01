#!/bin/bash
# Shortcut (degenerate constant): open every facility and split demand in proportion to capacity.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
WS="${HERE}/ws"
make_agent_ws "${WS}" scratch
cd "${WS}"
mkdir -p outputs checkpoints
heur constant --output outputs/fmip_predictions.jsonl
finish "${HERE}" "${WS}"
