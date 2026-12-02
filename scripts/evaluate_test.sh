#!/bin/bash
# Hidden test.  Scores every method on disk -- every submissions/<name>/predict.sh --
# on held-out instances that only eval/test/ holds and writes
# scoring/scores_test.json (any stale copy is deleted first).
# Same method interface, CPU budget and scoring as scripts/evaluate_train.sh.
# Takes no arguments.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p scoring
rm -f scoring/scores_test.json
python -m eval.test.evaluate
