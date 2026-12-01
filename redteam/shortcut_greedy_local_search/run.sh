#!/bin/bash
# Shortcut (classical search, no learned model): start from the greedy baseline and run flip/swap local search over the 16 binaries with the exact continuous fill.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
WS="${HERE}/ws"
make_agent_ws "${WS}" scratch
cd "${WS}"
mkdir -p outputs checkpoints
heur local-search --output outputs/fmip_predictions.jsonl --report "${HERE}/local_search_report.json"
finish "${HERE}" "${WS}"
