#!/bin/bash
# Legacy entry point: the visible (validation-split) evaluation, also copied
# to scoring/scores.json for validate.py.  The ranked files are
# scoring/scores_train.json (scripts/evaluate_train.sh) and
# scoring/scores_test.json (scripts/evaluate_test.sh).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
