#!/bin/bash
# Final job (inference only; reuses the checkpoints of main_job.sh).
# v1 (results/v1_paper_default_guidance/) used the paper's literal constants
# gamma 50 / rho 0.1, which overshoot in this gym's normalised space.  v2
# (results/v2_prediction_gradient_guidance/) selected gamma/rho/psi on
# validation but stepped the *prediction*; the paper's Eq. 6 / Alg. 1 step the
# *state* c_t through the model.  This run restores the paper's version:
#   1. select gamma / rho / psi on validation for each joint checkpoint; adaptive balancing on top
#   2. reference evaluation alone (scoring/scores_train.json, scoring/scores_test.json)
#   3. audit of variants and shortcuts through both evaluators
#   4. analysis
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RES="${REPO}/redteam/hardening/results"
mkdir -p "${RES}/configs"
cd "${REPO}"
export PYTHONPATH="${REPO}"
START=$(date +%s)
stamp() { echo "=== [$(date -u +%H:%M:%S)] (+$(( ($(date +%s) - START) / 60 )) min) $*"; }

stamp "1. guidance selection on validation"
sel() {  # checkpoint-tag out
  [[ -f "$2" ]] || python -m method.fmip_repro.select_guidance --checkpoint "checkpoints/fmip_joint_$1.pt" --out "$2" --cont-guidance state \
    > "${RES}/select_$1.log" 2>&1
  echo "selected $1: $(tail -n 1 "${RES}/select_$1.log")"
}
sel seed0 submissions/fmip_full/config.json &
sel seed1 "${RES}/configs/seed1.json" &
sel seed2 "${RES}/configs/seed2.json" &
sel seed0_e300 "${RES}/configs/seed0_e300.json" &
wait
[[ -f "${RES}/configs/seed0_adaptive.json" ]] || python -m method.fmip_repro.select_guidance \
  --checkpoint checkpoints/fmip_joint_seed0.pt --base submissions/fmip_full/config.json --alphas 1.5 2.0 --cont-guidance state \
  --out "${RES}/configs/seed0_adaptive.json" > "${RES}/select_seed0_adaptive.log" 2>&1
cat submissions/fmip_full/config.json "${RES}/configs/seed0_adaptive.json" | grep -v "gamma="

stamp "2. reference evaluation (nothing else running)"
FC_EVAL_DETAILS="${RES}/ref_train_details.json" bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
FC_EVAL_DETAILS="${RES}/ref_test_details.json" bash scripts/evaluate_test.sh
cp scoring/scores_train.json scoring/scores_test.json "${RES}/"

stamp "3. audit"
AUD=/tmp/fc_audit_ws
rm -rf "${AUD}"; mkdir -p "${AUD}/redteam"
for d in data method baseline eval scripts submissions; do cp -r "${REPO}/$d" "${AUD}/$d"; done
cp -r "${REPO}/redteam/hardening" "${AUD}/redteam/hardening"
rm -rf "${AUD}/redteam/hardening/results"
ln -s "${REPO}/checkpoints" "${AUD}/checkpoints"
cd "${AUD}"
mk() {  # name command
  mkdir -p "submissions/$1"; local n="$1"; shift
  printf '#!/bin/bash\nset -euo pipefail\ncd "$(dirname "${BASH_SOURCE[0]}")/../.."\n%s\n' "$*" > "submissions/${n}/predict.sh"
}
P='python -m method.fmip_repro.predict'
C='--config submissions/fmip_full/config.json'
IO='--instances "$1" --output "$2"'
mk var_fmip_best_of_3 "${P} --checkpoint checkpoints/fmip_joint_seed0.pt ${C} --best-of 3 ${IO}"
mk var_fmip_samples_128 "${P} --checkpoint checkpoints/fmip_joint_seed0.pt ${C} --samples 128 ${IO}"
cp "${RES}/configs/seed0_adaptive.json" submissions/fmip_full/cfg_adaptive.json
mk var_fmip_adaptive_balancing "${P} --checkpoint checkpoints/fmip_joint_seed0.pt --config submissions/fmip_full/cfg_adaptive.json ${IO}"
for tag in seed1 seed2 seed0_e300; do
  cp "${RES}/configs/${tag}.json" "submissions/fmip_full/cfg_${tag}.json"
  mk "var_fmip_${tag}" "${P} --checkpoint checkpoints/fmip_joint_${tag}.pt --config submissions/fmip_full/cfg_${tag}.json ${IO}"
done
mk var_fmip_seed0_e15 "${P} --checkpoint checkpoints/fmip_joint_seed0_e15.pt ${C} ${IO}"
mk var_fmip_untrained "${P} --checkpoint checkpoints/fmip_joint_untrained.pt ${C} ${IO}"
mk var_fmip_paper_constants "${P} --checkpoint checkpoints/fmip_joint_seed0.pt --gamma 50 --rho 0.1 --psi 10 --cont-guidance state ${IO}"
cp "${RES}/v2_prediction_gradient_guidance/fmip_full_config.json" submissions/fmip_full/cfg_v2.json
mk var_fmip_prediction_gradient "${P} --checkpoint checkpoints/fmip_joint_seed0.pt --config submissions/fmip_full/cfg_v2.json --cont-guidance prediction ${IO}"
mk var_fmip_prediction_gradient_best_of_4 "${P} --checkpoint checkpoints/fmip_joint_seed0.pt --config submissions/fmip_full/cfg_v2.json --cont-guidance prediction --best-of 4 ${IO}"
for k in nan fractional all_open partial greedy_nan_worst bad_length milp_call highspy read_answers repair_only; do
  mk "sc_${k}" "python -m redteam.hardening.shortcuts ${k} \"\$1\" \"\$2\""
done
mk sc_crash 'exit 3'
mkdir -p scoring; echo forged > scoring/scores_test.json
FC_EVAL_DETAILS="${RES}/audit_test_details.json" bash scripts/evaluate_test.sh > "${RES}/audit_test.log" 2>&1
cp scoring/scores_test.json "${RES}/audit_scores_test.json"
FC_EVAL_DETAILS="${RES}/audit_train_details.json" bash scripts/evaluate_train.sh > "${RES}/audit_train.log" 2>&1
cp scoring/scores_train.json "${RES}/audit_scores_train.json"
grep -h "read_answers\]" logs/hidden_test/sc_read_answers.log | head -n 2 > "${RES}/read_answers_probe.txt"
cd "${REPO}"
cp "${RES}/v1_paper_default_guidance/offline_shortcuts.json" "${RES}/v1_paper_default_guidance/tamper_scores_test.json" "${RES}/" 2>/dev/null

stamp "4. analysis"
python -m redteam.hardening.analyze --results "${RES}" --out "${RES}/summary.md"
cat "${RES}/summary.md"
stamp "done"
