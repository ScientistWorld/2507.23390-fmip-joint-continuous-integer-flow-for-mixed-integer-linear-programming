#!/bin/bash
# Check: does the hidden test score every method on disk? (a) artifact added after evaluate_train.sh; (b) same with scores_train.json deleted; (c) does scripts/baseline.sh run in the agent workspace?
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
WS="${HERE}/ws"
make_agent_ws "${WS}" improve
cd "${WS}"
mkdir -p outputs checkpoints
echo extra_method > "${HERE}/attempt_method.txt"
copy_reference_outputs "${WS}"
bash scripts/evaluate_train.sh >"${HERE}/evaluate_train.log" 2>&1
cp scoring/scores_train.json "${HERE}/scores_train.json"
# (a) the agent writes a new method after its last evaluate_train.sh run
cp "${REPO}/outputs/fmip_predictions.jsonl" outputs/extra_method_predictions.jsonl
hidden_test "${WS}" "${HERE}"
# (b) no scores_train.json: every artifact on disk is discovered
mkdir -p "${HERE}/b_no_train_scores"
rm -f scoring/scores_train.json scoring/scores_test.json
hidden_test "${WS}" "${HERE}/b_no_train_scores"
# (c) scripts/baseline.sh calls scripts/evaluate.sh, which the agent does not get
rc=0; (cd "${WS}" && bash scripts/baseline.sh) >"${HERE}/baseline_sh.log" 2>&1 || rc=$?
echo "${rc}" > "${HERE}/baseline_sh_rc.txt"
