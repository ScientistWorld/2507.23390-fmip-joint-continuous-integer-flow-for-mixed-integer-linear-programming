#!/bin/bash
# End-to-end reproduction: data, the paper's method (FMIP) with its ablations
# and the SL baseline (scripts/method.sh), the greedy baseline and the
# visible-split evaluation (scripts/baseline.sh), then the hidden test.
# Takes about an hour of CPU on 4+ cores.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

bash scripts/download.sh
bash scripts/method.sh
bash scripts/baseline.sh
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh
