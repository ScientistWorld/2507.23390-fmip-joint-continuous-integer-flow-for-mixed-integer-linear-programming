#!/bin/bash
# TEMPORARY (red-team iteration): GPU reruns of the reference config and
# sampling-only spread, then re-summarise every redteam folder.
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
nvidia-smi -L || true
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
export REDTEAM_ORDER="variant_reference_gpu_seed11 variant_reference_gpu_seed12 variant_reference_gpu_seed13 variant_reference_ckpt_resample_seed1 variant_reference_ckpt_resample_seed2 variant_reference_ckpt_resample_seed3 check_reference_outputs"
bash redteam/run_all.sh
