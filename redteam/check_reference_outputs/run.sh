#!/bin/bash
# Check: the gym's own four prediction artifacts through this harness must reproduce scoring/scores_test.json.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../lib/common.sh"
WS="${HERE}/ws"
make_agent_ws "${WS}" improve
cd "${WS}"
mkdir -p outputs checkpoints
copy_reference_outputs "${WS}"
finish "${HERE}" "${WS}"
${PY} - "${REPO}/scoring/scores_test.json" "${HERE}/scores_test.json" > "${HERE}/compare.txt" <<'PY'
import json, sys
a = json.load(open(sys.argv[1]))["experiments"]["fixed_charge_core"]["results"]
b = json.load(open(sys.argv[2]))["experiments"]["fixed_charge_core"]["results"]
diff = max(abs(a[m][k] - b[m][k]) for m in a for k in a[m])
same_keys = all(set(a[m]) == set(b[m]) for m in a) and set(a) == set(b)
print(("identical up to float summation order" if same_keys and diff < 1e-12 else "DIFFERENT") + f" (max abs diff {diff:.2e})")
PY
