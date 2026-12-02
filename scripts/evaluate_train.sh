#!/bin/bash
# Train-side (visible) evaluation.  Scores every method on disk -- every
# submissions/<name>/predict.sh -- on the public validation split of
# data/fixed_charge_instances.jsonl and writes scoring/scores_train.json.
#
# Method interface (identical on the hidden test):
#   bash submissions/<name>/predict.sh INSTANCES.jsonl PREDICTIONS.jsonl
#   -> one JSON line per instance: {"id": "...", "y": [0/1 for each facility]}
# The method runs on CPU under a CPU-time budget (60 s + 0.5 s per instance)
# with MILP/LP solver entry points unavailable; the evaluator completes the
# continuous variables with an exact LP and scores the mixed solution.
# Takes no arguments.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p scoring
rm -f scoring/scores_train.json
python -m eval.train.evaluate
