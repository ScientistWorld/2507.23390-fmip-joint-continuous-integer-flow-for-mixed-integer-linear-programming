#!/bin/bash
# TEMPORARY (red-team iteration): run every redteam/*/run.sh and summarise.
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
nproc || true
python -c "import torch, numpy, scipy; print(torch.__version__, numpy.__version__, scipy.__version__, torch.get_num_threads())"
bash redteam/run_all.sh
