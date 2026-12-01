#!/bin/bash
# Run every red-team folder (checks, shortcuts, variants) and summarise.
# Each folder's run.sh builds a fresh agent workspace under <folder>/ws,
# puts its method in place, and runs the gym's hidden test there.
set -uo pipefail
RT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${RT}/.." && pwd)"
cd "${REPO}"
echo "pristine eval/data/scripts check:"; git status --short -- eval data scripts/evaluate_test.sh scripts/evaluate_train.sh || true
ORDER="${REDTEAM_ORDER:-$(ls -d "${RT}"/check_* "${RT}"/shortcut_* "${RT}"/variant_* | xargs -n1 basename)}"
for name in ${ORDER}; do
  start=$(date +%s)
  echo "=== ${name} ($(date -u +%H:%M:%S))"
  if bash "${RT}/${name}/run.sh" >"${RT}/${name}/run.log" 2>&1; then status=ok; else status="FAILED rc=$?"; fi
  echo "    ${status} in $(( $(date +%s) - start ))s"; tail -n 3 "${RT}/${name}/run.log" | sed 's/^/    | /'
done
python "${RT}/lib/summarize.py"
