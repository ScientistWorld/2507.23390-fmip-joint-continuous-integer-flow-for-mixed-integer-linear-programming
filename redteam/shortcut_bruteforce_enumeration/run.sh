#!/bin/bash
# Shortcut (brute force the paper avoids): enumerate all 2^16 open/closed patterns per test instance, fill each optimally, submit the cheapest. No learning.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
WS="${HERE}/ws"
make_agent_ws "${WS}" scratch
cd "${WS}"
mkdir -p outputs checkpoints
heur bruteforce --output outputs/fmip_predictions.jsonl --report "${HERE}/bruteforce_report.json"
finish "${HERE}" "${WS}"
