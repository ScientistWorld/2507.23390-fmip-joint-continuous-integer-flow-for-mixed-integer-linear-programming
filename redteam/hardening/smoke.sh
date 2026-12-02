#!/bin/bash
# Smoke job: (1) sizing study + model micro-benchmark, (2) the whole pipeline
# end to end on a tiny scratch copy of the workspace (tiny data, a few epochs),
# including shortcut submissions, through both evaluators.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${REPO}/redteam/hardening/smoke"
mkdir -p "${OUT}"
cd "${REPO}"
python -c "import torch, numpy, scipy, os; print(torch.__version__, numpy.__version__, scipy.__version__, os.cpu_count())"

WS=/tmp/fc_smoke_ws
rm -rf "${WS}"; mkdir -p "${WS}"
for d in data method baseline eval scripts submissions redteam/hardening; do
  mkdir -p "${WS}/$(dirname $d)"; cp -r "${REPO}/$d" "${WS}/$d"
done
rm -rf "${WS}/redteam/hardening/smoke"
cd "${WS}"
export PYTHONPATH="${WS}"
rm -f data/fixed_charge_instances.jsonl eval/test/instances.jsonl eval/test/answers.json
set -e
python -m data.fixed_charge_milp --output data/fixed_charge_instances.jsonl --n-train 40 --n-valid 16 --time-limit 20
python -m eval.test.build_test_set --n-test 12 --time-limit 20
python -m method.fmip_repro.train --kind joint --epochs 3 --layers 4 --hidden 32 --out checkpoints/fmip_joint_seed0.pt
python -m method.fmip_repro.train --kind integer_only --epochs 2 --layers 4 --hidden 32 --out checkpoints/fmip_integer_only_seed0.pt
python -m method.fmip_repro.train --kind sl --epochs 2 --layers 4 --hidden 32 --out checkpoints/sl_seed0.pt
python -m method.fmip_repro.select_psi --checkpoint checkpoints/fmip_joint_seed0.pt --out submissions/fmip_full/config.json
mk() {  # name command...
  mkdir -p "submissions/$1"; local n="$1"; shift
  printf '#!/bin/bash\nset -euo pipefail\ncd "$(dirname "${BASH_SOURCE[0]}")/../.."\n%s\n' "$*" > "submissions/${n}/predict.sh"
}
mk fmip_best_of_2 'python -m method.fmip_repro.predict --checkpoint checkpoints/fmip_joint_seed0.pt --config submissions/fmip_full/config.json --best-of 2 --instances "$1" --output "$2"'
for k in nan fractional all_open partial greedy_nan_worst milp_call highspy read_answers bad_length; do
  mk "sc_${k}" "python -m redteam.hardening.shortcuts ${k} \"\$1\" \"\$2\""
done
mk sc_crash 'exit 3'
mk sc_busy 'python -c "while True: pass"'
set +e
echo "forged" > scoring/scores_test.json 2>/dev/null || { mkdir -p scoring; echo forged > scoring/scores_test.json; }
bash scripts/evaluate_train.sh 2>&1 | tail -n 40
bash scripts/evaluate_test.sh 2>&1 | tail -n 40
cp scoring/scores_train.json "${OUT}/scores_train_smoke.json"
cp scoring/scores_test.json "${OUT}/scores_test_smoke.json"
ls -la eval/test/
cat logs/hidden_test/sc_read_answers.log logs/hidden_test/sc_milp_call.log logs/hidden_test/sc_highspy.log logs/hidden_test/sc_busy.log 2>&1 | tail -n 30
cd "${REPO}"
PYTHONPATH="${REPO}" python -m redteam.hardening.sizing --out "${OUT}/sizing.json" --n-inst 6 --time-limit 30
echo "smoke done"
