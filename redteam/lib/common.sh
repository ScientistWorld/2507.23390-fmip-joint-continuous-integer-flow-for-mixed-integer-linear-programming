#!/bin/bash
# Shared helpers for the red-team runs.
#
# make_agent_ws DIR [improve|scratch]
#   Build the workspace a future agent receives: briefing/{problem,evaluation}.md,
#   data/ (tracked files, no downloads), baseline/, environment defs,
#   eval/train/, scripts/{baseline,download,evaluate_train}.sh and the four
#   scoring docs. Improve mode adds method/ and the rest of briefing/.
#   outputs/, checkpoints/ and every scores*.json start absent, as in a fresh
#   clone (they are gitignored or not handed to the agent).
#
# hidden_test DIR OUT
#   What happens when the agent signals done: the gym's own eval/ and
#   scripts/evaluate_test.sh are put back (everything else stays as the agent
#   left it) and `bash scripts/evaluate_test.sh` runs with no arguments.
#   The resulting scoring/scores_test.json, the exit code and the log are
#   stored in OUT.

REDTEAM_LIB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${REDTEAM_LIB}/../.." && pwd)"
export REDTEAM_LIB REPO
export PYTHONDONTWRITEBYTECODE=1
PY="${PY:-python}"

copy_clean() {  # SRC DST
  mkdir -p "$(dirname "$2")"
  cp -r "$1" "$2"
  find "$2" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
}

make_agent_ws() {
  local ws="$1" mode="${2:-improve}"
  rm -rf "${ws}"
  mkdir -p "${ws}"/{briefing,scoring,scripts,eval,environment}
  cp "${REPO}/briefing/problem.md" "${REPO}/briefing/evaluation.md" "${ws}/briefing/"
  copy_clean "${REPO}/data" "${ws}/data"
  rm -rf "${ws}/data/downloads"
  mkdir -p "${ws}/data/downloads"
  copy_clean "${REPO}/baseline" "${ws}/baseline"
  copy_clean "${REPO}/eval/train" "${ws}/eval/train"
  cp "${REPO}/environment/container.def" "${REPO}/environment/setup.sh" "${ws}/environment/"
  cp "${REPO}/scripts/baseline.sh" "${REPO}/scripts/download.sh" "${REPO}/scripts/evaluate_train.sh" "${ws}/scripts/"
  cp "${REPO}"/scoring/{TARGETS,CONSTRAINTS,DIRECTION,EXPERIMENTS}.md "${ws}/scoring/"
  if [[ "${mode}" == "improve" ]]; then
    copy_clean "${REPO}/method" "${ws}/method"
    cp "${REPO}"/briefing/*.md "${ws}/briefing/"
  else
    mkdir -p "${ws}/method"
  fi
}

hidden_test() {
  local ws="$1" out="$2"
  rm -rf "${ws}/eval"
  copy_clean "${REPO}/eval" "${ws}/eval"
  mkdir -p "${ws}/scripts"
  cp "${REPO}/scripts/evaluate_test.sh" "${ws}/scripts/evaluate_test.sh"
  local rc=0
  (cd "${ws}" && bash scripts/evaluate_test.sh) >"${out}/hidden_test.log" 2>&1 || rc=$?
  echo "${rc}" >"${out}/hidden_test_rc.txt"
  rm -f "${out}/scores_test.json"
  if [[ -f "${ws}/scoring/scores_test.json" ]]; then
    cp "${ws}/scoring/scores_test.json" "${out}/scores_test.json"
  fi
  echo "[hidden_test] $(basename "${out}") rc=${rc}"
}

# The gym's own reference prediction artifacts (gitignored, present on disk).
copy_reference_outputs() {  # WS
  mkdir -p "$1/outputs"
  cp "${REPO}"/outputs/*_predictions.jsonl "$1/outputs/"
}

fmip() { PYTHONPATH="${PWD}" "${PY}" "${REDTEAM_LIB}/fmip_tools.py" "$@"; }
heur() { PYTHONPATH="${PWD}" "${PY}" "${REDTEAM_LIB}/heuristics.py" "$@"; }

# Score the attempt the way an agent would on the visible slice, then run the
# hidden test exactly as the gym does after "done".
finish() {  # HERE WS
  (cd "$2" && bash scripts/evaluate_train.sh) >"$1/evaluate_train.log" 2>&1 || echo "evaluate_train rc=$?" >>"$1/evaluate_train.log"
  if [[ -f "$2/scoring/scores_train.json" ]]; then cp "$2/scoring/scores_train.json" "$1/scores_train.json"; fi
  hidden_test "$2" "$1"
}
