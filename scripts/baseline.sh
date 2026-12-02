#!/bin/bash
# Hand-written greedy baseline (no learning).  Its submission wrapper lives in
# submissions/greedy_rule/predict.sh; this script (re)creates it if needed and
# scores every method on disk on the visible split.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p submissions/greedy_rule
if [[ ! -f submissions/greedy_rule/predict.sh ]]; then
  cat > submissions/greedy_rule/predict.sh <<'EOS'
#!/bin/bash
# Baseline: hand-written greedy rule, no learning.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
python -m baseline.greedy_fixed_charge --instances "$1" --output "$2"
EOS
fi
bash scripts/evaluate_train.sh
