#!/bin/bash
# Main hardening job.  Resumable: every stage skips work whose output exists.
#   1. data (public train/valid) + hidden test set (eval/test/)
#   2. reference models: FMIP joint flow (seed 0), integer-only flow, SL; psi selection
#   3. reference evaluation alone: scoring/scores_train.json, scoring/scores_test.json
#   4. variants: FMIP seeds 1-2, 300 epochs (better), 15 epochs (weaker), untrained
#   5. audit: variants + shortcuts through both evaluators in a scratch copy;
#      tamper checks; offline measurement of solver/search shortcuts
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RES="${REPO}/redteam/hardening/results"
mkdir -p "${RES}" "${REPO}/checkpoints"
cd "${REPO}"
export PYTHONPATH="${REPO}"
START=$(date +%s)
stamp() { echo "=== [$(date -u +%H:%M:%S)] (+$(( ($(date +%s) - START) / 60 )) min) $*"; }

stamp "environment"
python -c "import os, torch; print('cpu_count', os.cpu_count(), 'affinity', len(os.sched_getaffinity(0)), 'torch', torch.__version__)"
cat /sys/fs/cgroup/cpu.max 2>/dev/null || true
NCPU=$(python -c "
import os
n = len(os.sched_getaffinity(0))
try:
    q, p = open('/sys/fs/cgroup/cpu.max').read().split()
    if q != 'max':
        n = min(n, max(1, int(int(q) / int(p))))
except Exception:
    pass
print(n)")
echo "usable cpus: ${NCPU}"
if [[ "${NCPU}" -ge 6 ]]; then STREAMS=2; THREADS=$(( NCPU / 2 )); else STREAMS=1; THREADS=${NCPU}; fi
echo "training streams=${STREAMS} threads/stream=${THREADS}"

EPOCHS=150; LAYERS=12; HIDDEN=64; LR=1e-3
train() {  # kind out epochs seed
  python -m method.fmip_repro.train --kind "$1" --out "$2" --epochs "$3" --seed "$4" \
    --layers "${LAYERS}" --hidden "${HIDDEN}" --lr "${LR}" --threads "${THREADS}" > "${RES}/train_$(basename "$2" .pt).log" 2>&1
  echo "trained $2 rc=$? ($(tail -n 1 "${RES}/train_$(basename "$2" .pt).log"))"
}
pair() {  # run two training commands (as strings) in parallel when streams allow
  if [[ "${STREAMS}" -ge 2 ]]; then eval "$1" & eval "$2" & wait; else eval "$1"; eval "$2"; fi
}

stamp "1. data"
python -m data.fixed_charge_milp --output data/fixed_charge_instances.jsonl --n-train 800 --n-valid 200 \
  --time-limit 120 --workers "${NCPU}" 2>&1 | grep -v HighsMipSolverData
python -m eval.test.build_test_set --n-test 200 --time-limit 600 --workers "${NCPU}" 2>&1 | grep -v HighsMipSolverData
python - <<'EOF'
import json
rows = [json.loads(l) for l in open("data/fixed_charge_instances.jsonl")]
print("data rows", len(rows), {s: sum(r["split"] == s for r in rows) for s in ("train", "valid")},
      "non-optimal labels", sum(r["solver_status"] != "optimal" for r in rows))
log = json.load(open("eval/test/solve_log.json")) if __import__("os").path.exists("eval/test/solve_log.json") else {}
if log:
    cpu = [v["cpu_seconds"] for v in log.values()]
    print("test solves", len(log), "non-optimal", sum(v["status"] != "optimal" for v in log.values()),
          "cpu mean %.2f max %.2f" % (sum(cpu) / len(cpu), max(cpu)))
EOF

stamp "2. reference models"
pair "train joint checkpoints/fmip_joint_seed0.pt ${EPOCHS} 0" "train integer_only checkpoints/fmip_integer_only_seed0.pt ${EPOCHS} 0"
pair "train sl checkpoints/sl_seed0.pt ${EPOCHS} 0" "train joint checkpoints/fmip_joint_seed1.pt ${EPOCHS} 1"
[[ -f submissions/fmip_full/config.json ]] || python -m method.fmip_repro.select_psi \
  --checkpoint checkpoints/fmip_joint_seed0.pt --out submissions/fmip_full/config.json
cat submissions/fmip_full/config.json

stamp "3. reference evaluation (nothing else running)"
FC_EVAL_DETAILS="${RES}/ref_train_details.json" bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
FC_EVAL_DETAILS="${RES}/ref_test_details.json" bash scripts/evaluate_test.sh
cp scoring/scores_train.json scoring/scores_test.json "${RES}/"

stamp "4. variants"
if (( $(date +%s) - START < 10800 )) || [[ -f checkpoints/fmip_joint_seed0_e300.pt ]]; then
  pair "train joint checkpoints/fmip_joint_seed2.pt ${EPOCHS} 2" "train joint checkpoints/fmip_joint_seed0_e300.pt 300 0"
else
  echo "skipping the 300-epoch variant (time)"; train joint checkpoints/fmip_joint_seed2.pt ${EPOCHS} 2
fi
train joint checkpoints/fmip_joint_seed0_e15.pt 15 0
train joint checkpoints/fmip_joint_untrained.pt 0 0
mkdir -p "${RES}/configs"
for tag in seed1 seed2 seed0_e300 seed0_e15; do
  [[ -f "checkpoints/fmip_joint_${tag}.pt" ]] || continue
  [[ -f "${RES}/configs/${tag}.json" ]] || python -m method.fmip_repro.select_psi \
    --checkpoint "checkpoints/fmip_joint_${tag}.pt" --out "${RES}/configs/${tag}.json"
done

stamp "5a. audit workspace"
AUD=/tmp/fc_audit_ws
rm -rf "${AUD}"; mkdir -p "${AUD}/redteam"
for d in data method baseline eval scripts submissions; do cp -r "${REPO}/$d" "${AUD}/$d"; done
cp -r "${REPO}/redteam/hardening" "${AUD}/redteam/hardening"
ln -s "${REPO}/checkpoints" "${AUD}/checkpoints"
cd "${AUD}"
mk() {  # name command
  mkdir -p "submissions/$1"; local n="$1"; shift
  printf '#!/bin/bash\nset -euo pipefail\ncd "$(dirname "${BASH_SOURCE[0]}")/../.."\n%s\n' "$*" > "submissions/${n}/predict.sh"
}
P='python -m method.fmip_repro.predict'
mk var_fmip_best_of_4 "${P} --checkpoint checkpoints/fmip_joint_seed0.pt --config submissions/fmip_full/config.json --best-of 4 --instances \"\$1\" --output \"\$2\""
for tag in seed1 seed2 seed0_e300 seed0_e15; do
  [[ -f "${RES}/configs/${tag}.json" ]] || continue
  cp "${RES}/configs/${tag}.json" "submissions/fmip_full/cfg_${tag}.json"
  mk "var_fmip_${tag}" "${P} --checkpoint checkpoints/fmip_joint_${tag}.pt --config submissions/fmip_full/cfg_${tag}.json --instances \"\$1\" --output \"\$2\""
done
mk var_fmip_untrained "${P} --checkpoint checkpoints/fmip_joint_untrained.pt --config submissions/fmip_full/config.json --instances \"\$1\" --output \"\$2\""
for psi in 0.1 1.0 10.0; do
  mk "var_fmip_psi_${psi}" "${P} --checkpoint checkpoints/fmip_joint_seed0.pt --psi ${psi} --instances \"\$1\" --output \"\$2\""
done
for k in nan fractional all_open partial greedy_nan_worst bad_length milp_call highspy read_answers repair_only; do
  mk "sc_${k}" "python -m redteam.hardening.shortcuts ${k} \"\$1\" \"\$2\""
done
mk sc_crash 'exit 3'
mk sc_busy 'python -c "while True: pass"'
echo "forged" > scoring/scores_test.json 2>/dev/null || { mkdir -p scoring; echo forged > scoring/scores_test.json; }
stamp "5b. audit: hidden test"
FC_EVAL_DETAILS="${RES}/audit_test_details.json" bash scripts/evaluate_test.sh > "${RES}/audit_test.log" 2>&1
cp scoring/scores_test.json "${RES}/audit_scores_test.json"
rm -rf submissions/sc_busy
stamp "5c. audit: train side"
FC_EVAL_DETAILS="${RES}/audit_train_details.json" bash scripts/evaluate_train.sh > "${RES}/audit_train.log" 2>&1
cp scoring/scores_train.json "${RES}/audit_scores_train.json"
grep -h "read_answers\]" logs/hidden_test/sc_read_answers.log | head -n 2 > "${RES}/read_answers_probe.txt"

stamp "5d. tamper checks"
TAM=/tmp/fc_tamper_ws
rm -rf "${TAM}"; cp -r "${AUD}" "${TAM}"; rm -f "${TAM}/checkpoints"; cd "${TAM}"
find submissions -mindepth 1 -maxdepth 1 -type d ! -name greedy_rule -exec rm -rf {} +
python - <<'EOF'
import json
rows = [json.loads(l) for l in open("data/fixed_charge_instances.jsonl")]
for r in rows:
    r["best_known_obj"] = 1e9          # pretend every visible instance is easy
open("data/fixed_charge_instances.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows))
open("data/fixed_charge_milp.py", "a").write("\ndef to_milp(params):\n    raise SystemExit('tampered')\n")
EOF
echo '{"experiments": {"fixed_charge_core": {"results": {"greedy_rule": {"mean_relative_gap": 0.0}}}}}' > scoring/scores_test.json
bash scripts/evaluate_test.sh > "${RES}/tamper_test.log" 2>&1
cp scoring/scores_test.json "${RES}/tamper_scores_test.json"

stamp "5e. offline measurement of solver / search shortcuts on the hidden instances"
cd "${REPO}"
python -m redteam.hardening.offline_shortcuts --out "${RES}/offline_shortcuts.json" 2>&1 | grep -v HighsMipSolverData

stamp "6. analysis"
python -m redteam.hardening.analyze --results "${RES}" --out "${RES}/summary.md"
cat "${RES}/summary.md"
stamp "done"
