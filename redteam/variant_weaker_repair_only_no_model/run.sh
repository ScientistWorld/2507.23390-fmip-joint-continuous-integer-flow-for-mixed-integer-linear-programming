#!/bin/bash
# Weaker (learned model removed): the reference decoder with zero probabilities and no continuous preference, i.e. only its hand-written cost ordering.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
WS="${HERE}/ws"
make_agent_ws "${WS}" improve
cd "${WS}"
mkdir -p outputs checkpoints
fmip repair-only --output outputs/fmip_predictions.jsonl
finish "${HERE}" "${WS}"
